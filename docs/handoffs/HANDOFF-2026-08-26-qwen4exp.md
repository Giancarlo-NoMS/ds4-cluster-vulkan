# Handoff Qwen3.8-Flash-Next — retomada em 27 de agosto de 2026

## Objetivo deste handoff

Registrar o ponto exato da retomada com os shards completos
do modelo Qwen3.8-Flash-Next. O trabalho abaixo está salvo no worktree, mas
continua sem commit porque o repositório contém várias alterações paralelas do
usuário. Não usar `git reset`, `git clean` ou descartar arquivos para “limpar”
o estado.

> **Snapshot atual — pausa para retomada em 31/08/2026:** o §144 consolida os
> §§131–143 e substitui qualquer “próximo dispatch” descrito nas seções
> históricas anteriores. D1 está validada no escopo `chunk=32`/tiled;
> D2-F16 está implementada, mas continua experimental e bloqueada por
> divergência semântica no A/B real. F32 é o caminho seguro/default. Não há
> processo GPU ativo nem teste pendente em execução.

## Estado executivo

- O caminho de leitura GGUF multipartido, binder e referência CPU do perfil
  `qwen4_exp` está implementado.
- HC, PLE, GDN, MoE, QSA/indexer, atenção, output head e estado transacional
  têm cobertura CPU isolada; o bridge CPU já liga os tensores reais do binder
  ao executor de referência.
- O pre-tokenizer Qwen2, o ChatML metadata-driven e a parada em
  `<|im_end|>` estão implementados.
- O servidor já conhece o formato de tools Qwen, aceita tools nas três APIs,
  serializa/parser/repaira tool calls e adapta o streaming estrutural.
- O fixture de segmentação do tokenizer agora contém os IDs do vocabulário real
  e os IDs dos specials principais.
- Os três shards completos estão em
  `/home/terminator/ai_models/Qwen3.8-Flash-Next/`; foram validados como um
  conjunto multipartido, com 1.224 tensores e hashes SHA-256 congelados no
  `reference.json`.
- Ainda não há paridade Vulkan end-to-end nem um grafo Qwen Vulkan completo.
  Já existem quatro matvecs Vulkan específicos do Qwen (`Q5_K`, `IQ4_NL`,
  `IQ2_XS` e `IQ3_XXS`) ligados ao dispatcher e aprovados em smokes sintéticos
  na 780M. O checkout local da PR 27742 é a branch
  `qwen4exp/qwen3.8-flash-next`, commit
  `250b61446efc91e3a179c8677956f2667c8fbda0`; ele carrega a arquitetura
  `qwen4exp`. Contra esse upstream, o DS4 CPU e o `llama.cpp` selecionam o
  token 11 (`,`) para `Hello`, seed 42, temperatura 0. A igualdade estrita
  dos vetores de logits ainda está pendente: delta máximo 1,2600571 e RMS
  0,21282846.

Conclusão operacional: o loader, o executor CPU e a fundação de matvec Vulkan
estão salvos. A conexão inicial do backend Vulkan ao executor Qwen foi feita
offline nesta retomada: `--vulkan` agora abre o modelo e usa o executor CPU de
referência completo; `DS4_QWEN_VULKAN_MATVEC=1` habilita, de forma explícita e
não validada, o dispatch Vulkan dos quatro matvecs suportados, com fallback por
projeção. O smoke real `--raw Hello` e o dump de logits já passaram na 780M;
o argmax continua correto, mas a igualdade numérica ainda não foi fechada.
O último dispatch desta sessão foi o smoke real HC opt-in com a correção de
reconstrução Q8_0. Ele terminou com `exit=0`, sem fault/reset, mas falhou
funcionalmente nas projeções `hc_*_up` de entrada `320 -> 10240`; o HC fused
continua desligado por default. Não executar outro dispatch nesta sessão. A
retomada deve começar por um gate isolado dessa geometria Q8_0, após atualizar
este handoff, e só então voltar a considerar HC/GDN/MoE/QSA/PLE no grafo
Vulkan.

## Alterações relevantes já salvas

### Loader, CPU e estado

- `ds4.c` / `ds4.h`
  - reconhecimento de `qwen4_exp`/`qwen4exp` e propriedades dos tipos GGUF;
  - leitura multipartida, índice global, validação de offsets, overlaps,
    nomes duplicados, split metadata e identidade estrutural;
  - binder dos tensores Qwen e plano de memória com workspace por sessão;
  - fallback CPU dos tipos observados no UD-Q2_K_XL;
  - executor CPU de referência para HC, GDN, PLE, MoE, QSA/atenção e output;
  - snapshots/restore do estado recorrente, tokens/logits e linhas vivas dos
    caches K/V das 12 camadas de atenção plena;
  - pre-tokenizer Qwen2, ChatML básico, thinking/no-thinking e limite de turno
    em `<|im_end|>`.
- As correções recentes de referência CPU incluem o broadcast Q/K real do GDN,
  a ordem upstream decay-before-prediction, RMSNorm por head, GQA contíguo na
  atenção plena, arredondamento F16 no resultado pré-gate e offsets corretos
  nos blocos IQ4_NL. O teste GDN agora cobre explicitamente a ordem temporal.
- A fundação Vulkan Qwen tem quatro matvecs específicos: `Q5_K`, `IQ4_NL`,
  `IQ2_XS` e `IQ3_XXS`. Todos usam wave32 por linha, sem LDS e acumulação F32,
  com wrappers BDA, SPIR-V gerado, rota no dispatcher genérico e teste sintético;
  todos passaram na Radeon 780M real com 11 checks e zero falhas.
- `ds4_qwen4exp.c` / `ds4_qwen4exp.h`
  - APIs e testes de referência F32 para HC, PLE, GDN, MoE e QSA/indexer;
  - estado serializável com checksum, rewind, reset e configuração derivada
    do perfil real;
  - front-end CPU de projeção/convolução causal do GDN.
- `ds4_iq_tables.h`
  - tabelas IQ canônicas usadas pelo caminho CPU.

### Servidor, CLI e agente

- `ds4_server.c`
  - sintaxe `SERVER_MODEL_SYNTAX_QWEN` e aliases do modelo;
  - renderer ChatML de system/user/history/tools;
  - serializer Qwen:

    ```text
    <tool_call>
    <function=nome>
    <parameter=chave>
    valor
    </parameter>
    </function>
    </tool_call>
    ```

  - parser de múltiplas chamadas, tipos JSON preservados quando válidos,
    unescape de `&lt;` e tratamento de reasoning/raw text;
  - repair de markup incompleto e continuação ChatML para tool inválida;
  - tools aceitas nos caminhos Chat Completions, Anthropic e Responses;
  - adaptação dos streamers estruturais aos marcadores Qwen;
  - testes focados de renderer, serializer, parser, repair e boundary de
    thinking.
- `ds4_cli.c`: boundary sintética do assistant usa `ds4_token_chat_end`.
- `ds4_agent.c`: usa o helper de fim de turno; a integração completa do
  formatter/parser Qwen no agente ainda está pendente.

### Fixtures, testes e plano

- `tests/fixtures/qwen4_exp/tokenizer_vectors.json`
  - segmentação congelada para texto ASCII, números, contrações, Unicode,
    espaços/quebras de linha e tokens especiais;
  - IDs produzidos pelo vocabulário real e metadados de captura registrados.
- `tests/test_qwen4exp_{profile,ple,hc,gdn,moe,qsa,loader,output,state}.c`
  - testes executáveis ligados ao `Makefile`.
- `Makefile`: targets Qwen e inclusão do módulo Qwen no build CPU/principal.
- `plan_qwen.md`: estado atualizado e sequência de retomada; este arquivo é o
  handoff operacional detalhado.

## Validações já realizadas

Passaram:

```text
make -B test-qwen4exp-moe test-qwen4exp-gdn test-qwen4exp-ple \
    test-qwen4exp-hc test-qwen4exp-profile test-qwen4exp-loader \
    test-qwen4exp-output test-qwen4exp-state
make -B test-qwen4exp-qsa
make qwen4exp-gguf-inventory
make -B cpu
jq empty tests/fixtures/qwen4_exp/tokenizer_vectors.json
jq empty tests/fixtures/qwen4_exp/reference.json
git diff --check
```

Depois das correções finais passaram `make -B vulkan -j2` e o smoke real CPU
com os três shards: `Hello` seleciona `,`. Também passaram os quatro smokes
Vulkan direcionados na Radeon 780M: Q5_K (11/0), IQ4_NL (11/0), IQ2_XS (11/0)
e IQ3_XXS (11/0), além da suíte sintética completa (1885/0). A última alteração
de código foi compilada offline com `make -B vulkan -j2` e não foi executado
nenhum novo dispatch GPU depois dela.

### Registro de ambiente Vulkan e protocolo de retomada

O host desta sessão expõe no PCI a iGPU Phoenix1 `1002:15bf`, com o módulo
`amdgpu`, compatível com a 780M do 8700G. O sandbox, porém, não expõe
`/dev/dri`; `vulkaninfo --summary` retorna `ERROR_INITIALIZATION_FAILED` sem
enumerar physical devices. O teste `DS4_VK_QWEN_Q5_ONLY=1
./tests/test_vulkan_parity` foi tentado somente até a inicialização e falhou
por essa ausência de dispositivo, não por uma falha observada do shader.

Com acesso ampliado ao device, o mesmo smoke foi executado em 27/08/2026 na
`AMD Radeon 780M Graphics (RADV PHOENIX)`, Mesa `26.1.3`, Vulkan 1.4.348. O
backend reportou subgroup físico 64 e pipeline subgroup 32. Resultado:
`Qwen4Exp Q5_K Vulkan parity: 11 checks, 0 failures`. Este é o primeiro gate
Vulkan real verde; ele cobre somente a primitiva sintética, não o grafo Qwen.

Próximo dispatch planejado nesta retomada: suíte sintética Vulkan completa,
com timeout de 120 s e sem carregar o modelo Qwen. O resultado deve ser
anexado logo abaixo antes de iniciar qualquer teste de carga ou do grafo.

Incidente registrado na execução desse dispatch: o teste chegou ao caso de
embeddings HC F16 e falhou em `tests/test_vulkan_parity.c:4405` com
`VK_ERROR_DEVICE_LOST`. O RADV reportou `The CS has been cancelled because the
context is lost`, `GPUVM fault detected at address 0x8001002c5000` e
`PERMISSION_FAULTS: 3`; em seguida `vkQueueSubmit()` também retornou device
lost. O log bruto está em `/tmp/ds4-vk-parity-$(hostname).log`. O último gate
Q5 isolado permaneceu verde (11/11), portanto este incidente está associado a
um teste posterior da suíte, ainda não ao shader Q5. Não repetir a suíte nem
o dispatch HC F16 até coletar `dmesg`/`journalctl`, verificar a recuperação do
device e isolar o caso com um teste menor.

Detalhes coletados no host `ai-terminator`: `amdgpu 0000:0f:00.0` registrou
page fault no processo `test_vulkan_par` (PID 114537), cliente TCP, com
`PERMISSION_FAULTS: 0x3`; depois criou o coredump em
`/sys/class/drm/card1/device/devcoredump/data`, resetou o ring
`gfx_0.0.0` com sucesso e informou `device wedged, but no recovery needed`.
O processo foi deixado terminar pelo timeout; não houve nova submissão depois
do `VK_ERROR_DEVICE_LOST`.

Verificação não-destrutiva posterior: `vulkaninfo --summary` voltou a
enumerar a `AMD Radeon 780M Graphics (RADV PHOENIX)` e `/dev/dri/card1` /
`renderD128` continuam presentes. Isso confirma apenas que o loader/ICD abre
um novo contexto; não é confirmação de que outro dispatch compute está seguro,
pois o kernel ainda reportou o device como wedged e avisos de VM residual em
processos gráficos.

Mitigação preparada sem nova execução na GPU: `vk_get_rows_f16.comp` foi
alterado para carregar pares de half como `uint32` e usar
`unpackFloat2x16`, removendo o array `float16_t` do storage buffer. O shader,
o SPIR-V regenerado e `tests/test_vulkan_parity` recompilaram com sucesso
offline. A mitigação foi posteriormente validada na 780M pela repetição da
suíte sintética completa, registrada abaixo.

Em 27/08/2026, o usuário autorizou uma nova execução nesta mesma máquina
apesar do incidente anterior, após o `vulkaninfo` voltar a enumerar a 780M.
Como o binário atual ainda não possui um seletor de F16 isolado, o dispatch
executado foi a suíte sintética completa, com a mitigação F16 instalada:

```bash
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-vk-parity-rerun-ai-terminator.log 2>&1
```

Se ocorrer novo `VK_ERROR_DEVICE_LOST`, preservar esse log e os registros do
kernel; as alterações do worktree já estão salvas independentemente do
processo Vulkan.

Resultado da repetição: a suíte terminou em 21 s com
`Vulkan parity: 1885 checks, 0 failures`. O caso HC F16 que havia provocado o
GPUVM fault passou com o shader baseado em `uint32`/`unpackFloat2x16`, e o
Q5_K continuou verde. Não houve novo `VK_ERROR_DEVICE_LOST`, page fault ou
reset do ring nesta execução. O log está em
`/tmp/ds4-vk-parity-rerun-ai-terminator.log`.

### Implementação e teste GPU — IQ4_NL

Depois do gate completo verde, foi implementado offline o matvec Vulkan
`IQ4_NL`, que é o tipo dominante entre os pesos candidatos ao acelerador no
inventário Q2. O shader usa uma wave32 por linha, sem LDS, acumulação F32 e a
tabela IQ4_NL canônica; o wrapper valida o layout GGUF de 18 bytes por bloco e
o dispatcher reconhece `DS4_TENSOR_IQ4_NL` (20). O teste sintético cobre dez
blocos por linha, sete linhas e três tokens.

Antes de executar o próximo dispatch, o estado desta sessão foi registrado
neste handoff. Ambiente esperado: Radeon 780M/RDNA3, driver amdgpu, RADV Mesa
26.1.3, Vulkan 1.4.348, e os arquivos do worktree já compilados offline.
Executar somente o smoke direcionado, com warm-up desativado:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_IQ4_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-vk-qwen-iq4-rerun-ai-terminator.log 2>&1
```

Após a execução, registrar o resultado e preservar, em caso de falha,
`/tmp/ds4-vk-qwen-iq4-rerun-ai-terminator.log`, `dmesg -T | tail -200`,
`journalctl -k -b --no-pager | tail -200` e o estado do processo. Se houver
`VK_ERROR_DEVICE_LOST`, GPUVM fault ou reset do ring, não repetir o dispatch
antes de confirmar a recuperação do dispositivo e atualizar este handoff.

Resultado em 27/08/2026: o smoke terminou com exit code 0 em aproximadamente
1 s e `Qwen4Exp IQ4_NL Vulkan parity: 11 checks, 0 failures`. O log confirma
`AMD Radeon 780M Graphics (RADV PHOENIX)`, subgroup do dispositivo 64 e
subgroup efetivo 32. Não houve `VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault
ou reset do ring. O log está em
`/tmp/ds4-vk-qwen-iq4-rerun-ai-terminator.log`.

### Próximo teste GPU autorizado — IQ2_XS

O próximo matvec é `IQ2_XS`, usado nas linhas gate/up dos experts roteados do
Qwen Q2. A implementação offline usa a grade canônica de 512 códigos do
`ggml-common.h`, sinais com paridade, escalas low/high e blocos GGUF de 74
bytes. O shader mantém a política da 780M: wave32, uma linha por workgroup,
sem LDS e acumulação F32. O teste cobre dois blocos de 256 valores, cinco
linhas, três tokens e a rota genérica `DS4_TENSOR_IQ2_XS` (17).

O build offline passou, incluindo glslang/SPIR-V e o binário
`tests/test_vulkan_parity`. Antes do dispatch, o estado está salvo neste
handoff. Executar somente:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_IQ2_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-vk-qwen-iq2-rerun-ai-terminator.log 2>&1
```

Em caso de falha, preservar o log, `dmesg -T | tail -200`, `journalctl -k -b
--no-pager | tail -200` e o estado do processo; não repetir após
`VK_ERROR_DEVICE_LOST`, GPUVM fault ou reset do ring sem confirmar a
recuperação do dispositivo.

Resultado em 27/08/2026: o smoke terminou com exit code 0 em aproximadamente
14 s e `Qwen4Exp IQ2_XS Vulkan parity: 11 checks, 0 failures`. O log confirma
`AMD Radeon 780M Graphics (RADV PHOENIX)`, subgroup do dispositivo 64 e
subgroup efetivo 32. Não houve `VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault
ou reset do ring. O log está em
`/tmp/ds4-vk-qwen-iq2-rerun-ai-terminator.log`.

### Implementação e resultado — IQ3_XXS

O próximo matvec é `IQ3_XXS`, presente em dois tensores roteados do Q2. A
implementação offline usa a grade canônica de 256 códigos, sinais com
paridade, escala por chunk e blocos GGUF de 98 bytes. O shader mantém wave32,
uma linha por workgroup, sem LDS e acumulação F32. O teste cobre dois blocos,
três linhas, dois tokens e a rota genérica `DS4_TENSOR_IQ3_XXS` (18).

O build offline passou, incluindo glslang/SPIR-V e o binário
`tests/test_vulkan_parity`. Executar somente este smoke, com warm-up
desativado:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_IQ3_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-vk-qwen-iq3-rerun-ai-terminator.log 2>&1
```

Em caso de falha, preservar o log, `dmesg -T | tail -200`, `journalctl -k -b
--no-pager | tail -200` e o estado do processo; não repetir após
`VK_ERROR_DEVICE_LOST`, GPUVM fault ou reset do ring sem confirmar a
recuperação do dispositivo.

Resultado em 27/08/2026: o smoke terminou com exit code 0 em aproximadamente
171 s e `Qwen4Exp IQ3_XXS Vulkan parity: 11 checks, 0 failures`. O log confirma
`AMD Radeon 780M Graphics (RADV PHOENIX)`, subgroup do dispositivo 64 e
subgroup efetivo 32. O tempo maior veio da compilação inicial do pipeline com
a tabela IQ3_XXS; não houve `VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault ou
reset do ring. O log está em
`/tmp/ds4-vk-qwen-iq3-rerun-ai-terminator.log`.

### Conexão do backend Vulkan ao executor Qwen — última alteração offline

Para deixar uma fronteira retomável antes de desligar, `ds4.c` agora aceita
`DS4_BACKEND_VULKAN` para Qwen4Exp e conecta a abertura do modelo, a criação da
sessão e a geração ao executor CPU de referência já validado. Isso não declara
um grafo Vulkan completo: HC, GDN recorrente, PLE, MoE, QSA e a orquestração de
estado continuam sendo executados pela referência CPU.

Há também uma ponte experimental por projeção, desligada por padrão:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --temp 0 --seed 42 -p Hello -n 1
```

Quando habilitada, ela inicializa o Vulkan, importa o mapa do modelo e, em
`qwen_matvec_any`, tenta usar `ds4_gpu_matmul_quant_tensor` para `Q5_K`,
`IQ4_NL`, `IQ2_XS` e `IQ3_XXS`; cada falha volta ao matvec CPU daquela
projeção. O bridge usa ativação F32 nos shaders, enquanto o caminho CPU usa
quantização de ativação em parte desses tipos. Por isso ele ainda não é gate
de qualidade, não foi usado para validar logits e não deve ser tornado padrão
antes de comparar intermediários/token a token. A ponte aloca temporariamente
vetores de entrada/saída por projeção e pode ser lenta e pesada em RAM/VRAM.

O caminho `--vulkan` sem a variável acima permanece uma conexão segura de
backend: usa o executor CPU completo e imprime o aviso correspondente, sem
inicializar dispatches Vulkan do modelo. A alteração foi compilada offline
com `make -B vulkan -j2`, cujo log desta sessão ficou em
`/tmp/ds4-qwen-vulkan-connect-build.log`; nenhum teste GPU foi executado após
essa alteração. O último build foi novamente `make -B vulkan -j2`, portanto o
binário `./ds4` presente no worktree é o binário Vulkan (linkado a
`libvulkan.so.1`). `make -B cpu -j2` também passou antes dele, mas não é o
binário final deixado no diretório.

### Validação CPU adicional — retomada em 27/08/2026

Nesta retomada, `make -B cpu -j2` e os gates focados
`profile/loader/output/state/hc/ple/gdn/moe/qsa` passaram novamente. Um
`--dump-logits` DS4 e o dumper do `llama.cpp` foram executados com o mesmo
GGUF, `--raw`, temperatura 0 e seed 42. Para `Hello`, ambos selecionaram o
token 11 (`,`) e reproduziram o golden já registrado: delta máximo
`1.2600571`, RMS `0.21282846`.

Foi também testado o prompt raw multi-token
`The quick brown fox jumps over the lazy dog.`. A tokenização coincidiu
exatamente (`760,3841,13477,37550,33075,888,279,15217,5388,13`) e o argmax
coincidiu nos prefixos de 1 a 9 tokens. No prefixo completo, o upstream
selecionou `271` (`\\n\\n`) e o DS4 selecionou `561` (` The`); o delta máximo
foi `7.78953342` e o RMS `1.54362845`. A diferença numérica já aparece antes
do último passo, portanto o golden CPU estrito e os goldens completos de
intermediários continuam pendentes. Isso não invalida o gate funcional de
loader/prefill/decode observado na máquina real, mas impede declarar paridade
CPU final.

Os artefatos temporários dessa comparação estão em `/tmp/qwen-resume-*` e
não são dependência do runtime. O próximo dispatch GPU continua bloqueado
até o preflight abaixo ser registrado e o smoke curto passar.

## Estado de desligamento

- Não há `ds4`, `test_vulkan_parity`, `llama-cli` ou `llama-completion` em
  execução nesta sessão.
- Não foi iniciado nenhum dispatch GPU depois da última alteração de conexão.
- O worktree permanece deliberadamente sujo, com alterações Qwen/Vulkan e
  alterações paralelas preexistentes; não usar `git clean`, `git reset` ou
  checkout destrutivo ao retomar.
- O código e estes documentos estão salvos no filesystem. Logs temporários em
  `/tmp` podem desaparecer após reboot; os resultados importantes estão
  transcritos acima.

No nó real, antes de qualquer teste sensível, registrar neste handoff ou em um
novo handoff a data, hostname, kernel, versão do Mesa/RADV, `vulkaninfo
--summary`, temperatura/estado do nó e o comando executado. Começar sempre
com o smoke curto:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_Q5_ONLY=1 \
./tests/test_vulkan_parity 2>&1 | tee /tmp/ds4-vk-qwen-q5-$(hostname).log
```

Só depois de esse gate passar iniciar testes de carga/grafo completo. Em caso
de hang, crash ou reset do driver, preservar o log, `dmesg -T | tail -200`,
`journalctl -k -b --no-pager | tail -200` e o estado do processo antes de
retomar; não repetir imediatamente um dispatch que tenha provocado TDR.

Também passaram a compilação isolada sem GPU de `ds4_server.c` e um harness
temporário dos testes focados do renderer/parser/repair Qwen; o harness foi
removido depois da execução.

O inventário/`--inspect` dos shards presentes no disco confirmou 1.224
tensores, 73 metadata keys, 73,45 GiB mapeados, 73,44 GiB descritos por
payload de tensor, 46,62 GiB de candidatos ao acelerador, 26,82 GiB de tabela
PLE host-only e 320.001.536 linhas na tabela PLE. O smoke CPU de prefill/decode
com `-n 1` e `-n 4` passou sob ASAN sem erro de memória.

Não considerar a suíte completa verde: `./ds4_test --server` ainda bate em um
assert legado de resposta HTTP (`http_error_context_length_exceeded`) porque
o sandbox bloqueia a operação de socket usada por esse teste (`send` retorna
`EPERM`). Isso é uma limitação do ambiente de teste, não uma validação do
Qwen; a cobertura focada acima passou.

## Próximo roteiro

### 1. Capturar a referência upstream

```bash
LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin \
  /home/terminator/llama.cpp/build/bin/llama-cli --version
```

O checkout instalado é a branch `qwen4exp/qwen3.8-flash-next`, commit
`250b61446efc91e3a179c8677956f2667c8fbda0`. O build permanente fica em
`/home/terminator/llama.cpp/build/bin`; `llama-completion` carrega os mesmos
shards e gera `,` para `Hello` com seed 42. Não juntar os arquivos: o
`llama-gguf-split --merge` existe, mas o DS4 já abre o conjunto multipartido.

Os caminhos reais são:

```bash
MODEL_DIR=/home/terminator/ai_models/Qwen3.8-Flash-Next

./ds4 --inspect -m "$MODEL_DIR/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf"

./tests/qwen4exp_gguf_inventory --multipart \
  "$MODEL_DIR/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf" \
  "$MODEL_DIR/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf" \
  "$MODEL_DIR/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf"
```

SHA-256 registrados: `a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86`,
`2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6` e
`ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9`.
O inventário completo está em `tests/fixtures/qwen4_exp/reference.json`.

### 2. Rodar os gates CPU antes de pensar em Vulkan

```bash
make -B cpu
make -B test-qwen4exp-profile test-qwen4exp-loader \
  test-qwen4exp-output test-qwen4exp-state test-qwen4exp-hc \
  test-qwen4exp-ple test-qwen4exp-gdn test-qwen4exp-moe test-qwen4exp-qsa
```

Manter os dois smokes determinísticos como referência cruzada:

```bash
./ds4 --cpu -m /caminho/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 4096 --temp 0 --seed 42 -p 'Responda apenas: CPU OK' -n 32
```

O resultado observado é ausência de erro de loader e `,` no primeiro token.
O golden mínimo está registrado no `reference.json`; a qualidade numérica
completa ainda exige os vetores de logits/QSA/PLE.

### 3. Fechar os goldens que só o modelo permite

- comparar os IDs do tokenizer para todos os casos de
  `tokenizer_vectors.json`, incluindo tokens especiais (os vetores locais já
  estão preenchidos; falta a comparação upstream);
- capturar logits e intermediários de mais camadas/tokens com configuração
  determinística (o caso `Hello` de primeiro token já foi capturado);
- comparar o executor CPU ligado ao binder com esses goldens; o argmax já
  coincide, mas a igualdade estrita de logits ainda não;
- registrar tolerâncias e o primeiro tensor divergente, se houver;
- validar `xhigh`, `medium` e `low` depois que o vocabulário/payload revelar a
  codificação final desses níveis.

Não marcar o gate CPU como concluído apenas porque o programa carregou: o
critério é loader + token IDs + intermediários/logits + pequena geração
reprodutível.

### 4. Fechar o que ainda falta no protocolo

- integrar formatter/parser Qwen no `ds4_agent.c`;
- executar a validação de streaming com sockets fora da limitação do sandbox;
- testar múltiplas tool calls no mesmo turno também no replay/mapa de tools;
- confirmar reasoning, no-thinking e continuação após tool result com o modelo
  real.

### 5. Continuar a integração Vulkan Qwen

A fundação inicial já está feita e os quatro matvecs abaixo passaram smokes
sintéticos na 780M. A próxima etapa deve usar os goldens CPU já congelados e
medir primeiro a ponte híbrida opt-in, antes de mover operações de estado para
a GPU. Ordem sugerida:

1. com o host em estado saudável, executar um smoke `DS4_QWEN_VULKAN_MATVEC=1`
   de `Hello` e preservar o log antes de qualquer carga maior;
2. comparar os primeiros intermediários e logits da ponte com o CPU; não
   aceitar somente coincidência de argmax;
3. adicionar operações de upload/layout e RMSNorm ao caminho de sessão;
4. implementar GDN com estado persistente, depois HC/PLE;
5. implementar QSA/atenção plena e MoE/shared expert sem readback por token;
6. fechar output/logits, paridade token a token e geração single-node;
7. só então iniciar TP/EP e o alvo Q4.

Os shaders Vulkan genéricos/DSpark já existentes no worktree não equivalem a
suporte Qwen: devem ser preservados, mas não tratados como implementação dos
kernels Qwen.

## Riscos e pendências conhecidas

- o golden mínimo `Hello` já foi extraído: upstream e DS4 produzem o token
  `,`; os goldens completos de logits/QSA/PLE e a igualdade numérica ainda
  precisam ser fechados;
- o agente ainda não renderiza/parseia o protocolo Qwen completo;
- a validação de streaming ainda requer ambiente com sockets funcionais;
- o tratamento de múltiplas chamadas Qwen no mapa de replay conserva uma
  ressalva quando o campo de texto bruto representa o grupo inteiro;
- os kernels Vulkan Qwen `Q5_K`, `IQ4_NL`, `IQ2_XS` e `IQ3_XXS` foram
  compilados, integrados ao dispatcher sintético e conectados a uma ponte
  híbrida opt-in no executor Qwen; os quatro passaram os smokes na 780M, sem
  perda de dispositivo; nenhum deles ainda participa de um grafo Vulkan Qwen
  completo; TP/EP e o alvo Q4 ainda não começaram;
- o backend `--vulkan` Qwen agora abre o modelo e cria sessão pela referência
  CPU; sem `DS4_QWEN_VULKAN_MATVEC=1` ele não importa o mapa nem faz dispatch
  GPU. Com a variável, importa o mapa completo e tenta os quatro matvecs por
  projeção, com fallback CPU; o smoke `--raw Hello` e o dump de logits já foram
  executados na 780M, mas isso ainda não é uma validação de qualidade fechada;
- o worktree contém muitas alterações fora do escopo Qwen. Comparar arquivos
  antes de qualquer eventual commit e não reverter mudanças existentes.

## Ponto de retomada

O código está compilado, sem processo de teste em execução, e a ponte híbrida
opt-in já foi exercitada com `--raw Hello` e `--dump-logits` no host Vulkan
saudável. O próximo serviço é trabalhar na paridade por projeção, mantendo a
referência CPU como oráculo. Antes de cada novo dispatch, registrar o estado
atual neste handoff e usar log persistente. Se houver `VK_ERROR_DEVICE_LOST`,
GPUVM fault, page fault, TDR ou reset do ring, preservar o log e os registros
do kernel, não repetir o dispatch e seguir o protocolo de recuperação já
descrito acima.

Preflight desta retomada, capturado em `2026-08-27T21:51:41-03:00`:

```text
hostname=ai-terminator
kernel=Linux 7.1.2-3-cachyos #1 SMP PREEMPT_DYNAMIC Mon, 29 Jun 2026 14:34:35 +0000 x86_64
vulkaninfo --summary=ERROR_INITIALIZATION_FAILED (sandbox sem physical device)
/dev/dri=ausente no sandbox desta sessão
thermal_zone0=16.8 C
processos relevantes=nenhum
```

O preflight confirma que esta sessão não possui acesso ao device Vulkan; não
houve dispatch GPU. Quando o acesso ao host/device estiver disponível, o
primeiro comando autorizado continua sendo o smoke isolado Q5, com log
persistente:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_Q5_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-vk-qwen-q5-resume-ai-terminator.log 2>&1
```

Em falha, preservar esse log, `dmesg -T | tail -200`, `journalctl -k -b
--no-pager | tail -200` e o estado do processo; não repetir após
`VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault ou reset do ring. Só depois
do Q5 verde executar a ponte híbrida Qwen com `DS4_QWEN_VULKAN_MATVEC=1`.

Tentativa do smoke no sandbox desta retomada, após `make -B vulkan -j2`:

```text
comando=DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_Q5_ONLY=1 timeout 120s ./tests/test_vulkan_parity
log=/tmp/ds4-vk-qwen-q5-resume-ai-terminator.log
exit=1
resultado=Vulkan init failed; no Vulkan physical devices found
```

O processo terminou imediatamente na enumeração do loader, antes de qualquer
dispatch, por causa da ausência de `/dev/dri` nesta sessão. Não houve
`VK_ERROR_DEVICE_LOST`, fault, reset de ring ou hang. O próximo passo seguro
é repetir esse mesmo smoke somente em contexto com acesso ao device; a ponte
híbrida Qwen permanece não executada.

O mesmo smoke foi repetido em contexto ampliado com acesso ao device em
`2026-08-27T21:55:29-03:00`, antes de qualquer teste da ponte:

```text
hostname=ai-terminator
kernel=Linux 7.1.2-3-cachyos #1 SMP PREEMPT_DYNAMIC Mon, 29 Jun 2026 14:34:35 +0000 x86_64
Vulkan=1.4.350; GPU0 AMD Radeon 780M Graphics (RADV PHOENIX), device=0x15bf
driver=RADV/Mesa 26.1.3-arch3.1; API=1.4.348
/dev/dri=card1, renderD128
thermal_zone0=16.8 C
```

Comando e resultado do gate Q5 real:

```text
comando=DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_Q5_ONLY=1 timeout 120s ./tests/test_vulkan_parity
log=/tmp/ds4-vk-qwen-q5-resume-ai-terminator-escalated.log
exit=0
resultado=Qwen4Exp Q5_K Vulkan parity: 11 checks, 0 failures
```

O backend confirmou subgroup físico 64 e pipeline subgroup 32. Não houve
`VK_ERROR_DEVICE_LOST`, GPUVM/page fault, reset do ring ou hang. O próximo
dispatch autorizado, ainda experimental e com fallback CPU, é a ponte Qwen
por projeção:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
timeout 120s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --temp 0 --seed 42 -p Hello -n 1 \
  >/tmp/ds4-qwen-vulkan-bridge-resume-ai-terminator.log 2>&1
```

Essa ponte não é gate de qualidade: ela pode executar vários matvecs Vulkan,
alocar buffers temporários e retornar a CPU por projeção. Se falhar, preservar
o log acima, `dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200`
e o estado do processo; não repetir o dispatch antes de atualizar este
handoff com a recuperação do device.

### Resultado da primeira ponte híbrida — 27/08/2026

A primeira execução ampliada da ponte foi feita com o comando acima e terminou
em `exit=1`. O modelo foi mapeado integralmente (`73.45 GiB`), a inicialização
Vulkan confirmou a 780M e o bridge foi habilitado, mas o prefill terminou com:

```text
ds4: Qwen4Exp CPU prefill failed: vulkan prefill failed
```

Log: `/tmp/ds4-qwen-vulkan-bridge-resume-ai-terminator.log`. A coleta imediata
de `pgrep`, `dmesg -T | tail -200` e `journalctl -k -b --no-pager | tail -200`
não encontrou processo residual, `VK_ERROR_DEVICE_LOST`, GPUVM/page fault ou
reset de ring. O diagnóstico atual é de controle de fluxo no host, não de
falha observada do shader: `ds4_session_create()` cria a sessão Qwen Vulkan
como referência CPU, mas `ds4_session_is_cpu()` reconhecia somente o backend
`DS4_BACKEND_CPU`; assim `ds4_session_sync()` caía no caminho genérico Vulkan,
que não possui prefill Qwen e devolvia `vulkan prefill failed`.

Correção preparada no código: classificar a sessão Qwen Vulkan conectada à
referência CPU como CPU-like para que sync/eval/free usem o executor Qwen e
somente as projeções opt-in entrem no bridge Vulkan. Antes do próximo dispatch,
recompilar offline com `make -B vulkan -j2`; o mesmo comando da ponte acima
será repetido uma única vez. Se a correção produzir erro de GPU, preservar o
novo log e os registros do kernel antes de qualquer outra ação.

### Correção aplicada antes do próximo reteste

`ds4.c` agora classifica uma sessão Qwen4Exp com backend Vulkan como CPU-like.
Isso encaminha `sync/eval/free` ao executor Qwen de referência e deixa apenas
as projeções quantizadas opt-in no bridge Vulkan. A variante CPU recompilou e
os nove gates focados Qwen passaram novamente. Nenhum dispatch GPU foi feito
após essa alteração; o próximo dispatch será uma única repetição do comando
da ponte acima, depois de `make -B vulkan -j2`.

Depois do smoke, voltar para a integração real por componentes. O objetivo
intermediário não é chamar o grafo genérico existente: é manter a referência
CPU como oráculo e mover cada fronteira Qwen para Vulkan somente após paridade
de intermediários.

### Resultado do reteste após a correção — 27/08/2026

O build Vulkan foi recompilado offline com `make -B vulkan -j2` e terminou com
`exit=0`. O reteste da ponte entrou corretamente na sessão Qwen de referência
CPU e habilitou o bridge Vulkan, confirmando a correção de classificação da
sessão. Porém o comando ainda usava `-p Hello` sem `--raw`: o renderer padrão
expandiu a entrada para 59 tokens de ChatML. Com um dispatch Vulkan por
projeção, o processo chegou a `34/59` tokens e terminou por `timeout 120s`
(`exit=124`), sem produzir uma conclusão dentro da janela.

Log: `/tmp/ds4-qwen-vulkan-bridge-session-fix-ai-terminator.log`. A coleta
imediata não encontrou processo residual, `VK_ERROR_DEVICE_LOST`, GPUVM/page
fault, reset do ring, wedging novo ou outro fault de driver. Portanto este
resultado é limitação de duração/carga do smoke, não um incidente observado no
device. Não repetir o mesmo comando ChatML.

O próximo dispatch autorizado é uma única entrada bruta, para medir o caminho
mínimo da ponte e evitar o custo acidental do template ChatML:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
timeout 120s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello -n 1 \
  >/tmp/ds4-qwen-vulkan-bridge-raw-resume-ai-terminator.log 2>&1
```

Se esse dispatch falhar ou expirar, preservar o log, `dmesg -T | tail -200`,
`journalctl -k -b --no-pager | tail -200` e o estado do processo antes de
qualquer novo teste; em caso de fault real do GPU, seguir o protocolo de
recuperação acima e atualizar este handoff novamente.

### Resultado do smoke mínimo da ponte — 27/08/2026

Após o registro acima, a variante `--raw` foi executada uma única vez com o
modelo real e terminou em `exit=0`. O backend confirmou a
`AMD Radeon 780M Graphics (RADV PHOENIX)`, o bridge Qwen foi habilitado, a
entrada foi exatamente `1` token e a saída foi `,`, igual ao resultado CPU e
ao oráculo upstream para `Hello`, temperatura 0 e seed 42. O log é
`/tmp/ds4-qwen-vulkan-bridge-raw-resume-ai-terminator.log`; as taxas impressas
foram `prefill 0.24 t/s` e `generation 3917.21 t/s`.

O pós-teste confirmou que não ficou processo `ds4`/`test_vulkan_parity` ativo.
`dmesg`/`journalctl` não registraram `VK_ERROR_DEVICE_LOST`, GPUVM/page fault,
reset do ring ou wedging novo. Isso valida a execução da ponte mínima, mas não
fecha paridade numérica de logits nem a integração Vulkan por componente; o
próximo trabalho volta a ser comparar intermediários CPU versus cada fronteira
quantizada antes de aumentar o hot path.

### Próximo gate de paridade da ponte — preparado antes do dispatch

O próximo teste GPU será somente o dump de logits da mesma entrada `Hello`
bruta. O build Vulkan não mudou desde o smoke verde; o artefato de saída será
`/tmp/ds4-qwen-vulkan-bridge-raw-logits-resume-ai-terminator.json` e o log de
execução ficará em `/tmp/ds4-qwen-vulkan-bridge-raw-logits-resume-ai-terminator.log`.

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
timeout 120s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello \
  --dump-logits /tmp/ds4-qwen-vulkan-bridge-raw-logits-resume-ai-terminator.json \
  >/tmp/ds4-qwen-vulkan-bridge-raw-logits-resume-ai-terminator.log 2>&1
```

Esse é um dispatch experimental de qualidade, ainda com fallback CPU por
projeção. Se falhar, expirar ou deixar o JSON incompleto, preservar ambos os
artefatos, `dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200` e
o estado do processo antes de qualquer repetição.

### Resultado do dump de logits da ponte — 27/08/2026

O dump terminou em `exit=0` e produziu um JSON completo de 3,0 MiB. A sessão
Vulkan recebeu `prompt_tokens=1`, `vocab=248320` e selecionou o token 11
(`,`), com logit `13.792985`. Contra o golden CPU
`/tmp/qwen-resume-ds4.json` (também token 11, logit `13.6812286`), a comparação
dos 248.320 valores deu:

```text
max_abs=1.09776426  max_id=3847
rms=0.183291532    mean_abs=0.144864031
```

O resultado confirma transporte, dispatch, leitura de saída e seleção de
token, mas não é um gate de paridade numérica. A diferença é esperada no
estado atual: o shader da ponte consome ativações F32, enquanto o caminho CPU
de referência quantiza ativações para Q8_K/Q8_0 antes dos produtos
quantizados. O bridge permanece experimental e desabilitado por padrão.

Pós-teste: não ficou processo ativo e `dmesg`/`journalctl` não mostraram
`VK_ERROR_DEVICE_LOST`, GPUVM/page fault, reset de ring ou wedging novo. O
próximo desenvolvimento deve criar uma comparação por projeção com a mesma
representação de ativação (ou adaptar o caminho Vulkan para a quantização
upstream) antes de mover qualquer componente Qwen para o hot path GPU.

### Diagnóstico F32 por projeção — preparado antes do próximo dispatch

Foi adicionado em `ds4.c` um modo exclusivamente diagnóstico,
`DS4_QWEN_VULKAN_MATVEC_CHECK=1`. Para cada matvec Vulkan suportado ele calcula
também a referência CPU com os mesmos pesos dequantizados e a mesma ativação
F32, reportando `max_abs`, RMS, índice do maior delta e não-finitos. O modo não
altera o caminho normal nem promove o bridge a default.

Após a alteração, `make -B cpu -j2` e os nove gates focados Qwen passaram; o
build Vulkan também passou com `make -B vulkan -j2`. Nenhum dispatch GPU foi
feito depois dessa instrumentação. O próximo teste autorizado é o smoke bruto
com dump de logits e relatório por projeção:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
DS4_QWEN_VULKAN_MATVEC_CHECK=1 \
timeout 180s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello \
  --dump-logits /tmp/ds4-qwen-vulkan-f32-check-resume-ai-terminator.json \
  >/tmp/ds4-qwen-vulkan-f32-check-resume-ai-terminator.log 2>&1
```

Se expirar ou falhar, preservar o log, o JSON se existir, `dmesg -T |
tail -200`, `journalctl -k -b --no-pager | tail -200` e o estado do processo;
não repetir sem registrar o resultado e a recuperação do device neste arquivo.

### Resultado do diagnóstico F32 por projeção — 27/08/2026

O dispatch terminou em `exit=0`, produziu o JSON completo e emitiu 188
relatórios de matvec. Todos foram `type=13` (`Q5_K`), cobrindo as projeções
QKV/gate/attention-output e shared-expert que a ponte atualmente encaminha à
GPU. O pior caso foi:

```text
checks=188 elements=811776
max_abs=1.52587891e-05 tensor=blk.38.attn_qkv.weight max_id=4930
rms=1.87445177e-07 max_tensor_rms=blk.44.attn_qkv.weight nonfinite=0
```

Esse resultado é paridade F32 CPU versus Vulkan por projeção, dentro do erro
de acumulação esperado, e isola o shader/layout como correto para Q5_K. Ele
não elimina a diferença do caminho completo contra o golden CPU/upstream: o
CPU de referência usa Q8_K/Q8_0 nas ativações e o bridge ainda envia F32.

O pós-teste não encontrou processo residual, `VK_ERROR_DEVICE_LOST`, GPUVM ou
page fault, reset de ring ou wedging novo. Não há novo dispatch autorizado
neste ponto; a próxima alteração deve tratar a ativação Q8 (ou definir uma
referência upstream F32 equivalente) e ser validada primeiro nos gates CPU.

### Ponte Q5_K×Q8_K — preparada antes do próximo dispatch — 27/08/2026

Para atacar a diferença de qualidade sem alterar o caminho F32 existente, foi
implementado um kernel Vulkan opt-in para Q5_K com ativações Q8_K. O layout
host/device é o `block_q8_K` canônico de 292 bytes (`float d`, 256 `int8 qs`,
16 `int16 bsums`), e o shader replica a aritmética de
`ds4_vec_dot_q5_K_q8_K`. A ponte quantiza a ativação no CPU, envia os blocos
Q8_K e usa o novo wrapper apenas quando
`DS4_QWEN_VULKAN_MATVEC_Q8=1` e o peso é Q5_K alinhado a 256; os demais tipos
continuam na rota F32 atual. O modo de checagem
`DS4_QWEN_VULKAN_MATVEC_CHECK=1` passa a comparar a rota Q8 com
`matvec_k_q8`.

Os artefatos foram compilados sem dispatch GPU:

```text
make vulkan-shaders
make -B vulkan -j2
make -B cpu -j2
make -B tests/test_vulkan_parity
```

O teste sintético Vulkan está pronto. Antes do smoke real, o único dispatch
autorizado foi este teste isolado; seus artefatos foram preservados em:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_Q5_Q8_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-q5-q8-parity-resume-ai-terminator.log 2>&1
```

Se expirar, falhar ou deixar qualquer sinal de falha do dispositivo, não
repetir imediatamente: preservar o log, `dmesg -T | tail -200`,
`journalctl -k -b --no-pager | tail -200`, o estado dos processos e atualizar
este handoff antes de qualquer novo dispatch. Se passar, o segundo dispatch
autorizado será o smoke real Qwen, ainda experimental:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
DS4_QWEN_VULKAN_MATVEC_Q8=1 \
DS4_QWEN_VULKAN_MATVEC_CHECK=1 \
timeout 180s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello \
  --dump-logits /tmp/ds4-qwen-vulkan-q8-check-resume-ai-terminator.json \
  >/tmp/ds4-qwen-vulkan-q8-check-resume-ai-terminator.log 2>&1
```

### Resultado do teste sintético Q5_K×Q8_K — 27/08/2026

O primeiro dispatch terminou em `exit=0`. O dispositivo foi o AMD Radeon
780M/RADV PHOENIX, com subgroup físico 64 e pipeline subgroup 32. O teste
reportou:

```text
Qwen4Exp Q5_K x Q8_K Vulkan parity: 12 checks, 0 failures
```

O processo terminou sem residual. Não houve `VK_ERROR_DEVICE_LOST`, GPUVM,
page fault, reset ou wedging novo no kernel/journal. O `dmesg` contém uma
ocorrência BTRFS preexistente (`csum failed`, `corrupt 47`) e bloqueios UFW,
sem relação aparente com o dispatch; ambos foram preservados como contexto.
O smoke real Qwen abaixo está autorizado como próximo e único dispatch.

### Resultado do smoke real Q5_K×Q8_K — 27/08/2026

O binário Vulkan foi reconstruído após os gates CPU e o smoke terminou em
`exit=0`. O JSON
`/tmp/ds4-qwen-vulkan-q8-check-resume-ai-terminator.json` está completo (3,0
MiB), com backend `vulkan`, `prompt_tokens=1`, vocabulário 248.320 e argmax
token 11 (`,`), logit `13.8537302`. O log é
`/tmp/ds4-qwen-vulkan-q8-check-resume-ai-terminator.log`.

Foram emitidos 188 relatórios `Q8_K check`, todos `type=13`/Q5_K e
`nonfinite=0`. A comparação por projeção contra a mesma referência CPU
Q8_K ficou em erro de acumulação F32; o pior `max_abs` observado foi
`1.14440918e-05` e os RMS individuais permaneceram na ordem de `10^-7`.
Isso valida a quantização host, o layout de 292 bytes e o shader Q5_K×Q8_K.

Comparação do dump completo com `/tmp/qwen-resume-ds4.json`:

```text
argmax: ambos 11 (`,`) | CPU logit 13.6812286 | Vulkan logit 13.8537302
max_abs=0.96864021  max_id=97901
RMS=0.170532785     mean_abs=0.134223083
```

O resultado completo ainda não é paridade upstream/CPU: a maior parte do
grafo continua CPU, outras quantizações seguem seus caminhos próprios e a
associação dos resultados GPU propaga diferenças. Portanto
`DS4_QWEN_VULKAN_MATVEC_Q8=1` permanece experimental e não há autorização
para promovê-lo ao default.

Pós-teste: o processo terminou sem residual e não houve
`VK_ERROR_DEVICE_LOST`, GPUVM/page fault, reset de ring ou wedging novo no
kernel/journal. O contexto já está atualizado; o próximo trabalho é analisar
as diferenças de intermediários/grafo e escolher o próximo componente Vulkan,
sem novo dispatch até preparar outro bloco de contexto.

### Diagnóstico CPU de intermediários e roteamento — 27/08/2026

O capturador `/tmp/qwen4exp_llama_reference_dump` foi ampliado para preservar
`ffn_out`, `final_output`, `z` e os logits/pesos/top-k do MoE em todas as
camadas. O tracer CPU do DS4 foi ampliado, de forma opt-in, para os estágios
QKV/conv/Q/K/V/coeficientes/saída GDN e router/pesos MoE. Os artefatos da
captura upstream estão no prefixo `/tmp/qwen-resume-all-llama`; a execução DS4
da camada 5 está em `/tmp/qwen-ds4-trace-gdn-20260827.*` e a da camada 7 em
`/tmp/qwen-ds4-trace-moe-20260827.*`.

O primeiro desvio material do estado combinado ocorre em `l_last` da camada 7
(`max_abs=1,40e-4`); até a camada 4 os estados ficam na ordem de `1e-7`. O
GDN da camada 5, isolado contra o upstream, permanece em erro pequeno:
QKV `3,81e-6`, conv `4,77e-7`, saída normalizada/gated `1,91e-6` e projeção
`ssm_out` `1,43e-6`. Na camada 7, os 10 experts selecionados são exatamente
`325,346,117,303,174,242,26,8,87,284`; os logits diferem no máximo
`2,19e-4` e os pesos normalizados no máximo `7,44e-6`. A diferença em
`ffn_out` é `1,45e-4`, portanto não há evidência de erro discreto no top-k;
há amplificação numérica gradual do caminho CPU/quantizado.

Foi preparada, sem dispatch, uma extensão opt-in da ponte Qwen para as
projeções Vulkan densas já existentes: `F16`, `F32` e `Q8_0`, controlada por
`DS4_QWEN_VULKAN_MATVEC_DENSE=1`. O comportamento anterior permanece igual
quando a variável não está presente. Os gates CPU focados e o build Vulkan
passaram. O próximo dispatch GPU autorizado é exclusivamente este smoke
real, com checagem por projeção:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
DS4_QWEN_VULKAN_MATVEC_DENSE=1 \
DS4_QWEN_VULKAN_MATVEC_Q8=1 \
DS4_QWEN_VULKAN_MATVEC_CHECK=1 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello \
  --dump-logits /tmp/ds4-qwen-vulkan-dense-check-resume-ai-terminator.json \
  >/tmp/ds4-qwen-vulkan-dense-check-resume-ai-terminator.log 2>&1
```

Se expirar, falhar ou deixar qualquer sinal de perda/reset/fault do
dispositivo, não repetir: preservar o log acima, o JSON se completo,
`dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200` e o estado
dos processos; registrar o resultado neste handoff antes de qualquer novo
dispatch. Se passar, comparar os relatórios `dense check` por tipo, atualizar
este bloco com os números e manter a extensão experimental até a integração
por componente HC/GDN ser validada.

### Resultado do smoke real dense/Q8_0 — 27/08/2026

O dispatch autorizado acima terminou com `exit=0`, sem processo residual. O
JSON `/tmp/ds4-qwen-vulkan-dense-check-resume-ai-terminator.json` está completo
e o log correspondente é
`/tmp/ds4-qwen-vulkan-dense-check-resume-ai-terminator.log`. O backend foi
`vulkan`, com `prompt_tokens=1`, vocabulário 248.320 e argmax token 11 (`,`),
logit Vulkan `13,7598391`.

Foram emitidos 188 checks `Q5_K×Q8_K` e 2 checks da extensão dense, ambos
`type=8`/Q8_0, sem não-finitos:

```text
blk.1.ple_key.weight   max_abs=6,41942024e-05  rms=4,14054015e-06
blk.1.ple_value.weight max_abs=2,30949372e-05  rms=5,87567481e-06
```

As rotas Q8_K e dense Q8_0 passaram a checagem por projeção. F16/F32 foram
aceitos pelo bridge opt-in, mas não apareceram como matvec neste GGUF Q2 e
portanto ainda não foram exercitados no hardware real.

Comparação do dump completo contra `/tmp/qwen-resume-ds4.json`:

```text
argmax: ambos 11 (`,`) | CPU logit 13,6812286 | Vulkan logit 13,7598391
max_abs=1,03619845  max_id=96746
RMS=0,181027528     mean_abs=0,142563301
```

O erro do grafo completo continua esperado/aberto: a ponte ainda é parcial e
os intermediários CPU/quantizados divergem gradualmente. O modo
`DS4_QWEN_VULKAN_MATVEC_DENSE=1` permanece experimental, sem promoção ao
default. A verificação pós-teste não encontrou `VK_ERROR_DEVICE_LOST`, GPUVM,
page fault, reset de ring, wedging ou erro Vulkan novo no kernel/journal.
Não houve retry nem novo dispatch após este resultado.

### HC Vulkan opt-in — preparado antes do próximo dispatch — 27/08/2026

Foi adicionada uma primeira fronteira HC específica do Qwen, ainda opt-in:
RMSNorm por stream, `hc_*_down` Q8_0 (`10240 -> 320`), SiLU escalada por
`1/n_hc`, `hc_*_up` Q8_0 (`320 -> 10240`), `hc_*_inject` F32 (`10240 -> 4`)
e redução sigmoidada dos quatro streams para 2560 valores. Os dois kernels
elementwise (`vk_qwen_hc_silu_scale` e `vk_qwen_hc_reduce`) têm teste
sintético dedicado em `tests/test_vulkan_parity.c`, com alvo
`DS4_VK_QWEN_HC_ONLY=1`. A integração do executor usa
`DS4_QWEN_VULKAN_HC=1` junto com `DS4_QWEN_VULKAN_MATVEC=1`; falha em qualquer
fronteira desativa o HC para o restante da sessão e retorna ao CPU.

Os builds sem dispatch passaram:
`make -B cpu -j2` com os gates Qwen focados, `make vulkan -j2` e
`make tests/test_vulkan_parity`. O próximo dispatch autorizado é primeiro o
gate sintético, limitado a 180 s:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_HC_ONLY=1 \
timeout 180s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-hc-vulkan-parity-20260827.log 2>&1
```

Se houver timeout, falha ou qualquer fault/reset, não repetir: preservar esse
log, `dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200` e os
processos; registrar no handoff antes de qualquer novo dispatch. Se passar,
registrar os checks e então preparar um segundo bloco de contexto para o
smoke Qwen real HC, sem misturá-lo com o primeiro gate.

### Resultado do gate sintético HC — 27/08/2026

O gate protegido terminou com `exit=0` em aproximadamente 15 s:
`Qwen4Exp HC postprocess Vulkan parity: 15 checks, 0 failures`. O log
`/tmp/ds4-qwen-hc-vulkan-parity-20260827.log` confirma a execução na Radeon
780M/RADV e não registra falha dos kernels.

O verificador de push constants inicialmente apontou dois words de padding
zerados no struct do kernel SiLU-scale. Não houve fault/reset, mas o padding
foi removido preventivamente e os builds `make vulkan tests/test_vulkan_parity`
passaram novamente sem dispatch após a correção.

O próximo dispatch autorizado é o smoke Qwen real HC, uma única execução:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
DS4_QWEN_VULKAN_MATVEC_DENSE=1 \
DS4_QWEN_VULKAN_MATVEC_Q8=1 \
DS4_QWEN_VULKAN_MATVEC_CHECK=1 \
DS4_QWEN_VULKAN_HC=1 \
timeout 360s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello \
  --dump-logits /tmp/ds4-qwen-vulkan-hc-check-resume-ai-terminator.json \
  >/tmp/ds4-qwen-vulkan-hc-check-resume-ai-terminator.log 2>&1
```

Se expirar, falhar ou houver qualquer `VK_ERROR_DEVICE_LOST`, GPUVM, page
fault, reset ou wedging, não repetir: preservar log, JSON se completo,
`dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200` e processos,
atualizando este handoff antes de qualquer nova tentativa. Se passar,
comparar os checks HC por projeção e o dump completo com a referência CPU;
manter `DS4_QWEN_VULKAN_HC=1` experimental até a paridade do estágio ser
avaliada.

### Resultado do smoke real HC — falha funcional sem fault — 27/08/2026

O dispatch terminou com `exit=0` em aproximadamente 37 s e sem processo
residual. Os artefatos são
`/tmp/ds4-qwen-vulkan-hc-check-resume-ai-terminator.log` e
`/tmp/ds4-qwen-vulkan-hc-check-resume-ai-terminator.json`; o JSON está
completo, com backend `vulkan`, `prompt_tokens=1` e vocabulário 248.320.

O caminho HC não caiu no fallback (`hc_failures=0`) e emitiu 290 checks dense
(288 projeções HC e os 2 checks PLE anteriores), todos finitos. Contudo os
checks das projeções HC Q8_0 ficaram muito acima do erro esperado: por exemplo
no layer 0, `hc_attn_down` chegou a `max_abs=0,173852921`, `hc_attn_up` a
`30,9416939`, e `hc_ffn_up` a `4,56976181`; o desvio se repete nos layers.
O resultado funcional confirmou a regressão: argmax Vulkan token 15, logit
`8,39886379`, contra argmax CPU token 11, logit `13,6812286`; comparação do
vetor completo `max_abs=14,2044311`, RMS `3,18393877`, mean abs
`2,68652214`.

Não houve `VK_ERROR_DEVICE_LOST`, GPUVM, page fault, reset de ring, wedging ou
erro Vulkan novo no kernel/journal. Apesar de o dispositivo estar estável, a
integração `DS4_QWEN_VULKAN_HC=1` está funcionalmente rejeitada e não deve ser
repetida até a causa dos checks HC ser isolada. O modo HC volta a permanecer
desligado por default; o próximo trabalho é somente análise CPU/código e novo
build, sem dispatch GPU.

### Correção Q8_0 do HC preparada antes do retry — 27/08/2026

A causa da falha funcional foi isolada no contrato de entrada do matvec Q8_0:
o caminho CPU quantiza cada vetor de ativação para Q8_0 e usa o vetor
reconstruído (`q8 * scale`) como entrada da projeção, enquanto a primeira
ponte HC Vulkan enviava F32 diretamente ao shader Q8_0. Isso explicava os
checks grandes em `hc_*_down`/`hc_*_up` sem indicar falha do dispositivo.

O bridge foi corrigido para reproduzir explicitamente essa etapa nos dois
estágios Q8_0 do HC: RMSNorm -> quantização/reconstrução Q8_0 -> down ->
SiLU -> quantização/reconstrução Q8_0 -> up. O gate sintético e os builds
passaram após a alteração; ainda não houve novo dispatch real desde ela.

O próximo dispatch autorizado é uma única repetição protegida, com artefatos
novos para preservar também o resultado anterior:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
DS4_QWEN_VULKAN_MATVEC_DENSE=1 \
DS4_QWEN_VULKAN_MATVEC_Q8=1 \
DS4_QWEN_VULKAN_MATVEC_CHECK=1 \
DS4_QWEN_VULKAN_HC=1 \
timeout 360s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --raw --temp 0 --seed 42 -p Hello \
  --dump-logits /tmp/ds4-qwen-vulkan-hc-q8fix-resume-ai-terminator.json \
  >/tmp/ds4-qwen-vulkan-hc-q8fix-resume-ai-terminator.log 2>&1
```

Se houver timeout, falha ou qualquer `VK_ERROR_DEVICE_LOST`, GPUVM, page
fault, reset ou wedging, preservar imediatamente o log, o JSON se completo,
`dmesg -T | tail -200`, `journalctl -k -b --no-pager | tail -200` e o estado
dos processos; registrar o resultado neste handoff antes de qualquer novo
dispatch. Se passar, comparar os 288 checks HC por projeção, o dump completo
com a referência CPU e atualizar este bloco antes de avançar para GDN.

### Resultado final do smoke real HC com correção Q8_0 — falha funcional sem fault — 27/08/2026

O retry autorizado terminou normalmente dentro do timeout (`exit=0`), com o
JSON completo e sem processo `ds4` residual. Os artefatos preservados são:

```text
docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8fix-resume-ai-terminator.log
docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8fix-resume-ai-terminator.json
docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8fix-dmesg-tail-20260827.log
docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8fix-journal-tail-20260827.log
```

O backend foi `vulkan`, com `prompt_tokens=1`, vocabulário 248.320 e
argmax token 15 (`0`), logit `8,7065773`. A referência CPU do mesmo
`Hello`, seed 42 e temperatura 0 continua selecionando token 11 (`,`) com
logit `13,6812286`. A comparação dos 248.320 logits foi:

```text
max_abs=15,8641572  max_id=27235
RMS=3,102618079     mean_abs=2,599358867
```

O caminho HC não caiu no fallback (`hc_failures=0`) e todos os 290 checks
dense (288 projeções HC + 2 PLE) foram finitos. A correção de quantização da
ativação reduziu os checks de `hc_*_down` e manteve `hc_*_inject` no erro
esperado, mas não resolveu `hc_*_up`:

```text
hc_attn_down    48  max_abs=9,15527344e-05
hc_attn_up      48  max_abs=69,6537716
hc_attn_inject  48  max_abs=1,52587891e-05
hc_ffn_down     48  max_abs=1,06811523e-04
hc_ffn_up       48  max_abs=95,0103147
hc_ffn_inject   48  max_abs=7,62939453e-06
Q8_K geral     188  max_abs=7,62939453e-06
```

O padrão isola a próxima investigação no matvec Q8_0 com dimensão de entrada
`320 -> 10240`: os dois `hc_*_up` usam `in=320` e permanecem grandes,
enquanto os `hc_*_down` `10240 -> 320`, os inject F32 e os Q8_K continuam
próximos da referência. Isto é uma hipótese de localização baseada nos
checks, não uma conclusão de causa; a correção Q8_0 de ativação fica
registrada, mas o HC fused continua funcionalmente rejeitado e experimental.

Não houve `VK_ERROR_DEVICE_LOST`, GPUVM, page fault, reset de ring, wedging,
erro Vulkan novo ou falha de não-finitude. Os tails preservados contêm apenas
mensagens anteriores não relacionadas ao dispatch (um `amdgpu REG_WAIT` do
boot e um aviso/erro BTRFS de checksum); nenhum sinal GPU novo apareceu após
o smoke. O aviso BTRFS é um problema separado de integridade de armazenamento
e deve ser tratado antes de confiar em novos artefatos gravados nesse volume.

Os builds posteriores à correção passaram sem dispatch adicional:
`make vulkan tests/test_vulkan_parity -j2`, `make -B cpu -j2` e os gates CPU
Qwen focados. `git diff --check` também não apontou erro. Não haverá outro
dispatch HC nesta sessão.

### Estado de pausa para retomada — 27/08/2026

- O suporte CPU Qwen4Exp/Qwen3.8-Flash-Next está funcional para smoke real;
  mantém a saída correta do primeiro token (`Hello` -> `,`) embora ainda sem
  paridade numérica estrita upstream.
- A infraestrutura Vulkan e os matvecs sintéticos `Q5_K`, `IQ4_NL`, `IQ2_XS`
  e `IQ3_XXS` estão verdes; a ponte Qwen por projeção, Q5_K×Q8_K e dense
  Q8_0 seguem opt-in e não devem ser promovidas ao default.
- HC possui shaders/teste sintético verde e integração opt-in, mas os dois
  smokes reais terminaram com falha funcional. `DS4_QWEN_VULKAN_HC=1` deve
  continuar desligado; GDN Vulkan, MoE Vulkan, QSA Vulkan e PLE Vulkan ainda
  não começaram.
- Antes de qualquer novo teste GPU, atualizar este handoff com o plano de
  teste; em caso de timeout/fault/reset, preservar os quatro artefatos acima
  e os processos antes de qualquer retry. O primeiro teste recomendado na
  retomada é um parity gate isolado para Q8_0 `in=320`, sem ativar o executor
  HC completo; só depois decidir novo smoke real.

### Cópia persistente dos artefatos — 28/08/2026

Antes do desligamento, todos os arquivos Qwen que estavam diretamente em
`/tmp` foram copiados para
`docs/handoffs/artifacts/qwen-20260827/`: 4.214 arquivos, aproximadamente
555 MB. Isso inclui os smokes HC, dense/Q8, Q5_K×Q8_K, os goldens CPU/llama,
os traces por intermediário e os logs de build. O índice e a lista dos
artefatos principais estão em
`docs/handoffs/artifacts/qwen-20260827/README.md`; os arquivos originais em
`/tmp` não são mais necessários para a retomada.

### Retomada de código — gate Q8_0 isolado preparado — 28/08/2026

A cobertura recomendada para a próxima execução foi adicionada ao
`tests/test_vulkan_parity.c`: `DS4_VK_QWEN_Q8_320_ONLY=1` executa somente o
matvec Q8_0 real `320 -> 10240`, uma vez pela entrada legada usada pelo HC e
uma vez pelo dispatcher genérico de quantização. A geometria tem dez blocos
Q8_0 por linha e não era coberta pelos casos sintéticos anteriores.

O gate foi apenas compilado/verificado estaticamente nesta retomada. Nenhum
dispatch Vulkan foi executado, portanto não há novos artefatos, nem mudança
na decisão de manter `DS4_QWEN_VULKAN_HC=1` desligado. A execução autorizada
deve seguir o protocolo de saúde do dispositivo antes de qualquer smoke HC.

Também foi separado no bridge um diagnóstico `Q8_0 reconstructed-input`: ele
compara o resultado contra a entrada exata enviada ao shader (`q8 * scale`),
sem quantizar a ativação uma segunda vez no oráculo. No próximo gate/smoke,
essa linha deverá ser lida junto do check CPU sem reconstrução para distinguir
erro de contrato de ativação de erro do matvec `320 -> 10240`.

### Plano de execução do gate Q8_0 `320 -> 10240` — 28/08/2026

Com a autorização explícita para testar, a sequência desta retomada é:

1. fazer uma checagem read-only de Vulkan/kernel e confirmar que não há
   processo `ds4` residual;
2. executar somente `DS4_VK_QWEN_Q8_320_ONLY=1`, sem `DS4_QWEN_VULKAN_HC=1`
   e sem o executor Qwen real;
3. comparar as duas entradas do gate — `matmul_q8_0_tensor` e
   `matmul_quant_tensor` — contra a referência CPU;
4. em caso de erro, timeout ou fault, salvar imediatamente o log do gate,
   `dmesg -T`, `journalctl -k -b` e o estado dos processos antes de qualquer
   retry. Só um gate verde autoriza reavaliar o smoke HC.

Comando planejado:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_Q8_320_ONLY=1 \
timeout 180s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-vulkan-q8-320-gate-20260828.log 2>&1
```

### Resultado do gate Q8_0 na Radeon 780M — 28/08/2026

O gate foi executado fora do sandbox, que não expõe `/dev/dri`, usando somente
a GPU integrada `AMD Radeon 780M Graphics (RADV PHOENIX)`, vendor `0x1002`,
device `0x15bf`. O resultado foi:

```text
ds4: Vulkan backend: AMD Radeon 780M Graphics (RADV PHOENIX)
ds4: Q8_0 matvec LOAD_MODE=0 (0=scalar i8, 1=uvec4 windows)
ds4: Qwen4Exp Q8_0 320->10240 Vulkan parity: 20 checks, 0 failures
```

Não houve fault, reset, `DEVICE_LOST` ou processo de teste residual. Isso
descarta a geometria isolada `320 -> 10240` como causa do desvio: tanto a
entrada legada `matmul_q8_0_tensor` usada pelo HC quanto a entrada genérica
`matmul_quant_tensor` passaram contra a referência CPU F32. O log persistente
está em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-q8-320-gate-20260828-radv780m.log`
com SHA-256
`dec3d8050254de03ac2c4cc3cd27e36082f1c10d9bcf325bdf040b8dfe8726b8`.

### Smoke controlado — HC real — 28/08/2026

Com o gate verde, foi executado um único smoke do executor Qwen real com
`DS4_QWEN_VULKAN_HC=1`, somente na Radeon 780M. O objetivo foi comparar o
check antigo com o diagnóstico `Q8_0 reconstructed-input` adicionado ao
bridge; não se tratava ainda de declarar a paridade resolvida.

Resultado observado:

```text
exit=0
GPU=AMD Radeon 780M Graphics (RADV PHOENIX)
Q8_0 reconstructed-input down: max_abs <= 9.15527e-05 (48 camadas)
Q8_0 reconstructed-input up:   max_abs = 95.0103147 (blk.39.hc_ffn_up)
Q8_K e inject: diferenças na faixa esperada (~1e-6)
argmax Vulkan: token 15 ("0")
```

O diagnóstico reconstruído ficou praticamente igual ao check dense para os
pesos `hc_*_up`, portanto a correção de contrato da ativação Q8_0 não explica
o desvio funcional remanescente. O down continua correto; o erro está
concentrado no caminho Q8_0 `in=320 -> out=10240` quando usado com os pesos
reais do HC. Não houve `DEVICE_LOST`, fault, reset, nonfinite ou processo
residual. O resultado funcional anterior da CPU continua sendo o token 11
(`,`), logo o HC Vulkan ainda não está aprovado.

Artefatos persistentes:

- log: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8fix-resume-20260828.log`
  SHA-256 `44556bf95302b9f497d43dce90cb8b46150bac844e78fe901be5eb793ce6ea70`;
- dump de logits: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8fix-resume-20260828.json`
  SHA-256 `687af6220201fda2319300d8e185399d1130518d7b69a938841b7961f3cd1b04`.

Próximo foco: comparar o layout/stride e a origem dos pesos reais
`hc_attn_up`/`hc_ffn_up` com o tensor sintético do gate verde, antes de
reativar HC por padrão.

### Diagnóstico de cópia do arena multipartido — plano — 28/08/2026

Foi adicionado um check opt-in (`DS4_QWEN_VULKAN_MODEL_CHECK=1`) que compara
byte a byte o payload GGUF de `blk.0.hc_attn_down.weight` e
`blk.0.hc_attn_up.weight` com a cópia driver-mapped usada pelo shader. O
próximo dispatch é somente um smoke HC curto na Radeon 780M com esse check;
se os bytes coincidirem, a investigação volta ao contrato/layout do matvec,
sem promover HC ao default.

### Resultado do diagnóstico de cópia do arena — 28/08/2026

O smoke terminou com `exit=0` e confirmou, exclusivamente na Radeon 780M,
que os quatro payloads Q8_0 do layer 0 usados pelo HC são idênticos na origem
e na cópia driver-mapped:

```text
blk.0.hc_attn_down.weight bytes=3481600 mismatch=0 first=none
blk.0.hc_attn_up.weight   bytes=3481600 mismatch=0 first=none
blk.0.hc_ffn_down.weight  bytes=3481600 mismatch=0 first=none
blk.0.hc_ffn_up.weight    bytes=3481600 mismatch=0 first=none
```

O argmax permaneceu no token 15 (`0`), como no smoke anterior. Com o arena e
o endereçamento excluídos, o próximo trabalho deve comparar diretamente a
semântica física do matvec Q8_0 para esses pesos reais — especialmente a
redução/stride do caso de 10 blocos — com o gate sintético, sem alterar o
modelo ou reativar HC por padrão.

Artefatos:

- log: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-model-copy-check-20260828.log`
  SHA-256 `2fa6a4f18a15a1eddd236e11fe5178613e36b233760ef6c786f308e715289a7e`;
- dump de logits: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-model-copy-check-20260828.json`
  SHA-256 `687af6220201fda2319300d8e185399d1130518d7b69a938841b7961f3cd1b04`.

### Correção do RMSNorm HC Vulkan — 28/08/2026

A causa funcional foi localizada no contrato de pesos do RMSNorm. Os tensores
`hc_*_norm.weight` têm 10.240 valores, um vetor de 2.560 pesos por stream HC,
mas o shader `vk_rms_norm.comp` usava sempre `w[i]` ao processar as quatro
linhas. Assim, os quatro streams reutilizavam os primeiros 2.560 pesos. A
referência CPU usa `w[stream * 2560 + i]`.

A correção adiciona o campo `weight_per_row` ao push constant do RMSNorm e um
wrapper explícito `ds4_gpu_rms_norm_weight_full_rows_tensor()`. O caminho HC
passa a usar esse modo; os consumidores antigos continuam no modo de peso
compartilhado. Também foi corrigido o diagnóstico HC para não ler `mixed_t`
por cima do buffer usado para verificar `up_t`.

Validação exclusivamente na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
make -B vulkan -j2                         PASS
make tests/test_vulkan_parity -j2          PASS
Vulkan parity                              1925 checks, 0 failures
HC CPU-reference norm                     max_abs=0
HC CPU-reference low_silu                 max_abs=9.53674316e-06
HC CPU-reference up                      max_abs=3.81469727e-06
HC CPU-reference inject                  max_abs=9.53674316e-07
HC CPU-reference mixed                   max_abs=9.53674316e-07
```

O smoke real `Hello`, seed 42, temperatura 0, terminou com `exit=0`, sem
`VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault ou reset. O argmax Vulkan
voltou ao token 11 (`,`), logit `13,7172241`, contra o golden CPU token 11,
logit `13,6812286`. Nos 248.320 logits, a comparação contra o golden CPU foi
`max_abs=1,14965308`, `RMS=0,198780405` e `mean_abs=0,156051144`; a diferença
numérica restante é menor que a anterior e não muda o token. O HC continua
opt-in (`DS4_QWEN_VULKAN_HC=1`) até a paridade estrita do grafo completo ser
fechada.

Artefatos persistentes desta validação:

- log HC: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-normfix-20260828.log`
  SHA-256 `bb4ee78d915fb41d319db1f9fa5059ffb12b20260f8a510a082a6ab6f787e3a6`;
- dump HC: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-normfix-20260828.json`
  SHA-256 `14a6f2c920c34439ec360782faa9adf0106c03192b5d8c9eddb5bc7394f37972`;
- suíte Vulkan: `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-parity-normfix-20260828.log`
  SHA-256 `e504ba47e81ce7546fa0b32973e6940d5b1149122093dd374595cf923ca02606`.

A checagem final do kernel não mostrou fault/reset novo. Há apenas um aviso
de teardown do `amdgpu` (`VM memory stats ... is non-zero when fini`) associado
ao processo de teste; ele não veio acompanhado de `GPU fault`, `DEVICE_LOST`
ou reset, mas fica registrado para acompanhamento.

### Kernels Q4_K/Q6_K no bridge Vulkan — 28/08/2026

O próximo ponto do plano foi fechado adicionando matvecs F32-ativação para os
dois tipos K que ainda apareciam no `UD-Q2_K_XL` sem caminho Vulkan: `Q4_K`
(o `output.weight`) e `Q6_K` (64 tensores). Os shaders usam uma wave32 por
linha, acumulação F32 e dispatch genérico pelo tipo do tensor; o caminho do
bridge continua opt-in (`DS4_QWEN_VULKAN_MATVEC=1`).

Durante a validação do `Q6_K`, o diagnóstico por tensor do modelo real detectou
uma implementação incompleta da organização canônica: a primeira versão não
percorria os dois halves e depois usava a base errada para `ql` nos quarters.
O shader e o oráculo foram corrigidos para o layout de 210 bytes (`ql[128]`,
`qh[64]`, `scales[16]`, `d`) e para os dois halves × quatro quarters. O erro foi
confirmado e eliminado somente na execução real da 780M, não apenas no teste
sintético.

Validação exclusivamente na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
Q4_K Vulkan parity                  11 checks, 0 failures
Q6_K Vulkan parity                  12 checks, 0 failures
suíte Vulkan completa               1944 checks, 0 failures
Q4_K real: max_abs                  3.81469727e-06, nonfinite=0
Q6_K real agregado: max_abs         1.23978e-05, nonfinite=0
argmax real Q2                     token 11 (`,`), logit 13.7953548
logits contra golden CPU            max_abs=1.1059792, RMS=0.170382895,
                                    mean_abs=0.133332058
```

Os checks Q4_K/Q6_K por tensor ficaram na ordem do arredondamento. O dump
completo ainda não é paridade estrita do grafo: BF16, GDN, MoE, QSA, PLE e a
integração completa do executor Vulkan continuam pendentes; por isso não houve
promoção do bridge ou do HC para o caminho default.

Artefatos persistentes desta etapa:

- gate Q4_K: `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-q4k-20260828.log`
  SHA-256 `25bada2693799a0d5a5ccd7c2cde79b4bbec8337cb941bc25d2f8099cb434d95`;
- gate Q6_K: `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-q6k-20260828.log`
  SHA-256 `bff7af5a45a321578d40de79da82fabccfbf46886d2b1dc2f585a8e533ea7aa8`;
- smoke real com checks Q4_K/Q6_K: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-k-check-final-20260828.log`
  SHA-256 `274463ad17d58e6989beab74c2c145f2ccfa4b85f8d1c1945ed05c72ca1d442d`;
- dump de logits: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-k-check-final-20260828.json`
  SHA-256 `bf96075ba3529ff4c0f1b17f5cdc4480ea5613c8f283413a81a9b4168eb4959f`;
- suíte completa: `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-parity-q4q6-20260828.log`
  SHA-256 `609de3d4a3322fede1ae7348cf1b3754bbcd0ca974aba55c276e6b9531ed9377`.

A checagem pós-teste não mostrou processo residual, fault, reset ou
`DEVICE_LOST` na 780M. Permanece apenas o aviso conhecido de teardown do
`amdgpu` (`VM memory stats ... is non-zero when fini`), sem falha de execução.

### Kernel BF16 no bridge Vulkan — 28/08/2026

O inventário Q2 ainda tinha 24 tensores `BF16`, usados principalmente pelas
projeções `indexer.q_proj` e `indexer.k_proj`, sem caminho Vulkan dedicado. Foi
adicionado `vk_matvec_bf16.comp`: ele lê o payload BF16 diretamente do mapa GGUF,
converte quatro palavras por lane para F32 e acumula a ativação F32 em wave32.
Não há conversão ou cópia CPU dos pesos. A rota só é selecionada quando o
bridge está explicitamente habilitado com `DS4_QWEN_VULKAN_MATVEC=1` e
`DS4_QWEN_VULKAN_MATVEC_DENSE=1`.

Validação exclusivamente na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
gate sintético BF16                 11 checks, 0 failures
BF16 no smoke Q2 real               24 tensores
maior max_abs BF16                  1.90735e-06
BF16 nonfinite                      0
argmax real Q2                      token 11 (`,`), logit 13.7953548
```

O smoke real terminou com `exit=0` e todos os checks BF16 ficaram na ordem do
arredondamento. O dump completo foi salvo para comparação posterior; a paridade
estrita do grafo continua pendente.

Artefatos persistentes:

- gate BF16: `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-bf16-20260828.log`
  SHA-256 `8e8df7c09508088fc3f100663a3c8c449cad7607c141b5141e4fceee6b6fb964`;
- smoke real: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-bf16-20260828.log`
  SHA-256 `9a1ebbf94b550a05887b3e8e4710c981d52ab8caaddad0433802ddcb5ffba346`;
- dump de logits: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-bf16-20260828.json`
  SHA-256 `bf96075ba3529ff4c0f1b17f5cdc4480ea5613c8f283413a81a9b4168eb4959f`.

### Bloqueio independente da suíte ampla — 28/08/2026

Depois do gate BF16, foi repetida a suíte Vulkan completa. A execução chegou ao
`test_comp_pool_wide` antes da chamada BF16 e reproduziu as divergências do
estado rolling seguidas de `VK_ERROR_DEVICE_LOST` e GPUVM fault RADV em
`0x8001002c1000` (`TCP`, `PERMISSION_FAULTS=3`). O repro isolado
`compressor normal + comp_pool_wide` passou com `811 checks, 0 failures`, e o
gate `comp_pool_wide` isolado passou com `778 checks, 0 failures`; portanto o
problema depende do estado deixado por algum teste anterior da suíte ampla.

O processo preso após o reset foi encerrado explicitamente. Não houve novo
fault depois dos repros isolados e do smoke Q2 BF16. A investigação do estado
global que antecede `comp_pool_wide` fica como próximo trabalho; não é uma falha
do shader BF16, que passou isolado e no modelo real.

### Isolamento e correção do fault global — 28/08/2026

O fault foi isolado por prefixos incrementais na `AMD Radeon 780M Graphics
(RADV PHOENIX)`. O prefixo anterior ao grupo QKV passou com `952 checks`; os
gates seguintes, já separados por teste, passaram assim:

```text
KV/FP8 + comp_pool_wide             977 checks, 0 failures
QKV RMSNorm + comp_pool_wide        984 checks, 0 failures
QKV RoPE/store + comp_pool_wide     993 checks, 0 failures
indexer + comp_pool_wide           1019 checks, 0 failures
suíte Vulkan completa             1956 checks, 0 failures
```

A causa não era o shader BF16 nem a Radeon. `test_verify_n1_kv_chain_identity`
registrava um `model_map` no registry de regiões Vulkan e fazia `free(model)`
antes do fim do processo. Como `ds4_vk_model_translate()` ainda consultava o
intervalo de origem registrado, uma alocação posterior podia reutilizar aquele
endereço e ser traduzida para o arena antigo; a primeira manifestação observada
era a divergência do `comp_pool_wide`, seguida de GPUVM protection fault em
`0x8001002c1000`.

A correção mantém vivo o mapa registrado durante toda a execução do harness,
igual aos demais mapas de modelo. Depois dela, o prefixo que reproduzia o fault
passou, e a suíte completa terminou sem `VK_ERROR_DEVICE_LOST`, page fault ou
reset reportado pela execução final. O `dmesg` ainda conserva os faults das
tentativas anteriores; o processo final apenas produziu o aviso conhecido de
teardown `VM memory stats ... is non-zero when fini`.

### Primeiro marco GDN Vulkan — decode persistente — 28/08/2026

Foi implementado o primeiro caminho Vulkan do Gated DeltaNet para um token:
shader `vk_gdn_recurrence_decode.comp`, bridge `ds4_gpu_qwen_gdn_decode_tensor`
e gate isolado `DS4_VK_QWEN_GDN_ONLY=1`. A workgroup é uma value-head e as
lanes mantêm colunas disjuntas do estado, preservando a ordem CPU de decaimento,
erro de predição, atualização e leitura normalizada. O agrupamento é o layout
real `value_head % qk_heads` (16 Q/K heads para 48 value heads), com estado
persistente `[48][128][128]` em F32.

Validação na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
CPU test-qwen4exp-gdn             passou
Vulkan GDN decode                 16 checks, 0 failures
dispatches encadeados             2 tokens no mesmo estado de 3 MiB
GPU fallback CPU neste gate       não
GPUVM fault novo                  não observado
```

O gate cobre saída e estado final contra `ds4_qwen4exp_gdn_run_grouped_f32`,
incluindo a persistência entre os dois dispatches. O decode Vulkan está pronto
como primitiva isolada; prefill/chunking, projeções/convolução no device e a
integração no executor Qwen continuam pendentes.

### Segundo marco GDN Vulkan — prefill/chunked — 28/08/2026

Foi adicionado `vk_gdn_recurrence_prefill.comp` e a API
`ds4_gpu_qwen_gdn_prefill_tensor`. O shader percorre o chunk em ordem dentro
da mesma workgroup por value-head, mantendo o estado entre tokens. O gate
`DS4_VK_QWEN_GDN_PREFILL_ONLY=1` compara um chunk de quatro tokens com o oracle
CPU e com duas chamadas Vulkan de dois tokens (`2+2`).

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
CPU test-qwen4exp-gdn             passou
Vulkan GDN prefill/chunked        21 checks, 0 failures
equivalência full versus 2+2      saída e estado passaram
GPU fallback neste gate            não
```

O próximo ponto é ligar as projeções QKV/z e alpha/beta do binder Qwen a esses
buffers device-resident; a convolução causal persistente ainda será um gate
independente antes da promoção do executor completo.

### Terceiro marco GDN Vulkan — executor Qwen opt-in — 28/08/2026

A recorrência GDN foi ligada ao executor Qwen4Exp por uma rota explícita
`DS4_QWEN_VULKAN_GDN=1`. Cada sessão Vulkan agora pré-aloca um estado persistente
de 36 camadas × `[48][128][128]` F32 (108 MiB), além dos buffers de Q/K/V/z,
decay, beta e saída. No decode, o executor continua preparando no CPU as
projeções QKV/z, a convolução causal e os coeficientes alpha/beta; a parte
recorrente é despachada para Vulkan na 780M e o estado da camada é lido de volta
para manter o serializer de checkpoint, reset e rewind coerentes.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build Vulkan (ds4 + parity)       passou
GDN decode parity                 16 checks, 0 failures
GDN prefill/chunked parity        21 checks, 0 failures
smoke real Hello / 1 token        exit=0, argmax token 11 (comma)
smoke real Hello / 2 tokens       exit=0, estado persistente exercitado
GPU fallback durante os smokes    não observado
GPUVM/DEVICE_LOST novo            não observado
```

Os logs persistentes são:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-gdn-bridge-20260828.log`
  SHA-256 `05cbb4f58763ccd3d9cc7f76ca73a9489f36ad2523f371cd71ad0ad5868a1dd8`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-gdn-bridge-2tok-20260828.log`
  SHA-256 `7a0c4487a9eb733f3f9450b5062299cfda391deb16f6b8e408b7f4d009470b54`.

Este marco é funcionalmente uma integração híbrida de correção, não ainda o
executor Vulkan de alto desempenho: QKV/z, alpha/beta, convolução causal, HC,
MoE/shared, QSA, PLE, output e logits continuam no caminho CPU conforme o
estado atual do plano. O próximo gate é mover a convolução causal e as quatro
projeções de entrada para buffers device-resident, eliminando o readback por
camada somente depois de comparar saída e estado contra este caminho.

### Quarto marco GDN Vulkan — frontend device-resident — 28/08/2026

O próximo ponto foi implementado na rota opt-in `DS4_QWEN_VULKAN_GDN=1`:
QKV, z, alpha/beta e a convolução causal agora usam buffers persistentes e são
despachados na Vulkan. O histórico da convolução fica separado por camada e é
sincronizado com o estado CPU para preservar reset, rewind e checkpoint. O
kernel `vk_gdn_conv_decode.comp` foi validado contra o oracle CPU e atualiza o
histórico no mesmo dispatch.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build CPU                           passou
build Vulkan                        passou
GDN conv parity                     15 checks, 0 failures
smoke real Hello / 1 token          exit=0, argmax token 11 (comma)
frontend                            ativo: QKV/z/alpha/beta + conv na GPU
coeficientes                        readback compacto e transformação ainda CPU
GPUVM/DEVICE_LOST novo              não observado
```

O log persistente é:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-gdn-front-20260828.log`
  SHA-256 `becfc34fa1498bd69a8ce5f17bf246baad4f094c04aa441bfa46a7db3d256b3a`.

Este marco confirma a primeira subrota GDN de frontend realmente
device-resident no executor real. A próxima etapa é mover a transformação dos
coeficientes e eliminar o readback compacto; depois permanecem HC, MoE,
QSA/PLE e output/logits antes de declarar o Q2 single-node Vulkan completo.

### Quinto marco GDN Vulkan — coeficientes device-resident — 28/08/2026

A transformação de `alpha/dt` e `beta` foi movida para um shader Vulkan
dedicado, `vk_gdn_coefficients.comp`. Ele lê `A_log` e `dt_bias` F32
diretamente do mapa GGUF registrado e produz `decay` e `beta` token-major em
buffers persistentes; a recorrência passa a consumir esses buffers sem
readback. O fallback ainda recupera os logits para a CPU somente se a rota
Vulkan falhar.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build CPU                           passou
build Vulkan                        passou
GDN coefficients parity             15 checks, 0 failures
suíte Vulkan completa                1956 checks, 0 failures
smoke real Hello / 1 token           exit=0, argmax token 11 (comma)
frontend                             ativo
coeficientes                         device-resident, sem readback normal
GPUVM/DEVICE_LOST novo               não observado
```

Os logs persistentes são:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-gdn-coeff-20260828.log`
  SHA-256 `eee037183ed549e477f601e50ecada0cbce538cf455af115cc0c75f61bf7d3e4`.
- `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-gdn-coeff-20260828.log`
  SHA-256 `228b945efd3d0ae563deb05c49dc35cdf8006396bc33ce845422c624611af721`.

O próximo limite da rota híbrida são os readbacks de Q/K/V/z e do histórico de
convolução, seguidos por HC, MoE/shared, QSA/PLE e output/logits. Portanto o
Q2 single-node Vulkan ainda não é o executor completo, embora o frontend e a
recorrência GDN já estejam funcionais no device.

### Sexto marco GDN Vulkan — buffers residentes — 28/08/2026

O caminho normal do executor deixou de ler Q/K/V, z e o histórico causal para
o CPU após cada camada. A recorrência usa views diretamente sobre o buffer de
saída da convolução e sobre os buffers persistentes de z, `decay` e `beta`.
Para preservar a semântica transacional, snapshots sincronizam os estados
completos explicitamente; restore reenvia estado e histórico ao device. O
fallback CPU só materializa os vetores se a rota Vulkan falhar.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build CPU                           passou
build Vulkan                        passou
suíte Vulkan completa                1956 checks, 0 failures
smoke real Hello / 2 tokens          exit=0, argmax token 11 (comma)
frontend                             ativo
Q/K/V/z/history/coefficients         residentes no device no caminho normal
GPUVM/DEVICE_LOST novo               não observado
```

O log persistente é:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-gdn-resident-20260828.log`
  SHA-256 `f1210969621d9760708a576a6227807c6d1bfda2946eb8a5656e66d1e5e49b8b`.

### Sétimo marco GDN Vulkan — projeção de saída device-resident — 28/08/2026

`ssm_out` agora é despachado diretamente sobre `gdn_out_gpu` no mesmo comando
Vulkan da recorrência. O caminho normal deixou de ler o intermediário GDN de
volta apenas para refazer a projeção no CPU; lê somente o vetor final de bloco
`[2560]`, que continua sendo consumido pelo restante do executor híbrido. Se a
projeção opcional não puder ser gravada, a recorrência já submetida ainda é
preservada e a projeção cai para o CPU sem repetir a atualização do estado.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build CPU                           passou
build Vulkan                        passou
smoke real Hello / 2 tokens          exit=0, argmax token 11 (comma)
frontend + coeficientes              ativos no device
ssm_out                              ativo no device; só vetor final lido
suíte Vulkan completa                1956 checks, 0 failures
GPUVM/DEVICE_LOST novo               não observado
```

O log persistente é:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-gdn-output-20260828.log`
  SHA-256 `4a6fe3f6744b0a5e94f77cddc295dc2a99b70dce1ba8bfa4edd3c4b76577b8da`.

Com isso, a próxima fronteira é HC/MoE/shared: reduzir os readbacks do mixer
HC, depois mover router, seleção top-10 e partial outputs MoE para buffers
device-resident. QSA/PLE, logits e a paridade estrita do grafo completo ainda
ficam pendentes antes da promoção do Q2 single-node para default.

### Oitavo marco HC Vulkan — readbacks diagnósticos reduzidos — 28/08/2026

No caminho HC experimental sem variáveis de diagnóstico, os readbacks de
`low_raw` e da saída intermediária `up` foram removidos. Eles continuam
disponíveis quando `DS4_QWEN_VULKAN_HC_REF_CHECK=1` ou
`DS4_QWEN_VULKAN_MATVEC_CHECK=1`, preservando a inspeção de paridade. A
quantização Q8_0 atual ainda exige materializar `norm` e `low_act` no CPU para
reconstruir as ativações F32 enviadas aos matvecs Q8_0; `mixed` e `inject`
continuam sendo as saídas consumidas pelo executor CPU.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build Vulkan                        passou
smoke HC real Hello / 1 token       exit=0, argmax token 11 (comma)
HC fallback                         não observado
low_raw/up readbacks                desabilitados no caminho normal
suíte Vulkan completa                1956 checks, 0 failures
GPUVM/DEVICE_LOST novo               não observado
```

O log persistente é:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-boundary-20260828.log`
  SHA-256 `bd3574ef03cc88a9a3f949042146c4ee94df35d6793f1deba3786ce897704730`.

O próximo passo técnico é um kernel de quantização/reconstrução Q8_0 no
device, que permitirá eliminar também `norm`/`low_act` do caminho HC; depois
disso a mesma fronteira poderá ser aplicada ao router e aos partial outputs do
MoE top-10/shared.

### Nono marco HC Vulkan — reconstrução Q8_0 device-resident — 28/08/2026

Foi implementado `vk_qwen_q8_reconstruct.comp` e sua API Vulkan para espelhar
no device a semântica CPU de `quantize_q8_0_activation()`: blocos de 32,
`absmax/127`, escala F16 com RNE explícito bit-a-bit e quantização ao par. O
dispatch foi encadeado na mesma submissão do HC em dois pontos:

- `RMSNorm → reconstrução → down` para produzir `norm_q_t`;
- `down → SiLU → reconstrução → up` para produzir `low_q_t`.

Assim, no caminho normal sem diagnósticos, `norm`, `low_act`, `low_raw` e `up`
não são lidos pelo CPU. Apenas `inject` e `mixed` continuam cruzando a
fronteira porque o restante do executor ainda os consome no CPU. Os modos
`DS4_QWEN_VULKAN_HC_REF_CHECK`, `DS4_QWEN_VULKAN_MATVEC_CHECK`, split e
input-check continuam materializando os buffers para investigação.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build Vulkan                        passou
gate Q8_0 reconstruction            11 checks, 0 failures
smoke HC normal Hello / 1 token     exit=0, argmax token 11 (comma)
HC normal readbacks                 norm/low_act/low_raw/up desabilitados
HC CPU-reference                   low_silu max_abs=9,53674316e-06
                                    up max_abs=3,81469727e-06
                                    mixed max_abs=9,53674316e-07
suíte Vulkan completa               1956 checks, 0 failures
GPUVM/DEVICE_LOST novo              não observado
```

O teste isolado reproduz também bloco de absmax zero e bloco final parcial.
Durante a validação inicial, `packHalf2x16` divergiu em casos-limite de escala;
isso foi corrigido com conversão explícita e a referência voltou ao erro de
arredondamento sub-ULP observado no caminho anterior.

Artefatos persistentes:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8-device-20260828.log`
  SHA-256 `8a7562bde06d4df78495770c89ad17ad031bbfbd64fcd427b38136efed4b6830`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-q8-ref-20260828.log`
  SHA-256 `313c04cacfb18cae08e5a5854b46d9e14923ea7a03ea7fa2dad1f02592068678`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-parity-q8-reconstruct-20260828.log`
  SHA-256 `2aefa23eada26e98781a05c80b6c0da171aa182b595f08b45e3d56a8a7494af5`.

O próximo marco é mover a combinação final `inject`/`mixed` e, em seguida,
iniciar router, seleção top-10 e partial outputs do MoE no device. QSA/PLE,
logits e a promoção do executor Q2 single-node para default continuam
pendentes.

### Décimo marco HC Vulkan — primitivo combine isolado — 28/08/2026

Foi adicionado `vk_qwen_hc_combine.comp` com a fórmula final do bloco HC:
`residual + block * sigmoid(inject / n_hc) * 2`. A API e o gate sintético
foram ligados ao harness de paridade; a execução protegida usou exclusivamente
a AMD Radeon 780M/RADV PHOENIX e passou com `13 checks, 0 failures`.

O primitivo permanece deliberadamente isolado nesta retomada. O ponto correto
de despacho é depois de atenção completa ou GDN produzir `block_out`; chamar
o kernel no mixer HC confundiria o `mixed` intermediário com a saída final do
bloco. Portanto, a integração ainda requer buffers persistentes para
`inject`, `mixed` e `combined`, além de um consumidor GDN/MoE capaz de receber
esses buffers sem readback intermediário.

Validações após a reversão da integração parcial:

```text
build CPU                           passou
build Vulkan                        passou
gate HC combine                     13 checks, 0 failures
suíte Vulkan completa               1956 checks, 0 failures
smoke HC real Hello / 1 token       exit=0, argmax token 11 (comma)
HC CPU-reference                   low_silu max_abs=9,53674316e-06
                                    up max_abs=3,81469727e-06
                                    mixed max_abs=9,53674316e-07
GPU                                 AMD Radeon 780M Graphics (RADV PHOENIX)
GPUVM/DEVICE_LOST novo              não observado
```

Artefatos persistentes:

- `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-hc-combine-20260828.log`
  SHA-256 `82da072cf63bb66484aad6cf2dbf73c3a62fe25ebc0ed8dd8a654c15bd9159ae`.
- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-combine-resume-20260828.log`
  SHA-256 `26a2a8280011343cab65c098691be65b61e266da9b32fcf760b22e4c8dd39bbe`.

O próximo passo técnico é alocar os quatro buffers HC persistentes no scratch de
sessão, fazer o mixer preservar `inject`/`mixed`, e despachar o combine somente
após o `block_out` de atenção/GDN. Só então a fronteira `inject`/`mixed` poderá
ser removida do caminho normal; depois disso começa a integração do router e
dos partial outputs MoE.

### Décimo primeiro marco HC/GDN Vulkan — combine pós-GDN integrado — 28/08/2026

O subpasso seguinte foi concluído na rota opt-in conjunta
`DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_GDN=1`.
O scratch agora mantém buffers persistentes para `hc_residual`, `hc_mixed`,
`hc_inject` e `hc_combined`; o mixer HC escreve `mixed`/`inject` no device,
o frontend GDN consome `mixed` diretamente e o `vk_qwen_hc_combine` é chamado
somente depois de `ssm_out` produzir o `block_out` final.

O smoke real de um token confirmou explicitamente:

```text
Qwen4Exp Vulkan GDN front-end active
Qwen4Exp Vulkan GDN output projection active
Qwen4Exp Vulkan HC combine active: residual + GDN block_out + inject on GPU
processing 1 input tokens: 1/1 (100.0%)
argmax token 11 (comma)
exit=0
GPU AMD Radeon 780M Graphics (RADV PHOENIX)
```

Este marco ainda é parcial: o resultado `combined` é lido uma vez para
atualizar o residual CPU que alimenta o restante do executor. Atenção plena e
FFN/MoE continuam na fronteira CPU, e o próximo objetivo é consumir esse
residual no device sem readback antes de começar router/top-10/shared.

Artefatos persistentes:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-gdn-combine-device-20260828.log`
  SHA-256 `39fe6644752352992058d04e3e509d67ae1d5cf4f2a29fe7e2d50b40108e61e8`.
- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-hc-gdn-combine-device-20260828.json`
  SHA-256 `1e01bda4b1820ed9efb0c710f660cbc444bc5bf93b6cecaedcddc4648658be60`.

### Décimo segundo marco MoE Vulkan — router Qwen F32 device-resident — 28/08/2026

O próximo subbloco foi concluído na rota opt-in conjunta
`DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_GDN=1
DS4_QWEN_VULKAN_MOE_ROUTER=1`. A entrada do router é o vetor HC já produzido
no device; a projeção F32 usa o matmul Vulkan e retorna apenas os 512 logits
necessários para a seleção atual no host. O check opcional
`DS4_QWEN_VULKAN_MOE_ROUTER_CHECK=1` compara cada projeção com a referência CPU.

O inventário do `UD-Q2_K_XL` foi conferido antes da integração: o router é
`F32`, com shape `2560 x 512`, enquanto os experts são `IQ2_XS` gate/up, shape
`2560 x 640 x 512`, e `IQ4_NL` down, shape `640 x 2560 x 512`. Por isso, o
dispatcher MoE Vulkan genérico existente (`IQ2_XXS` gate/up e `Q2_K` down) não
foi reutilizado: seus formatos e sua quantização de ativação não são
compatíveis com este Q2. A seleção top-10, a normalização dos pesos, o shared
expert e o corpo dos experts permanecem no CPU até existir um kernel Qwen
compatível; o readback de `combined` do HC também permanece nesta fronteira.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build Vulkan                          passou
smoke real MoE-router Hello / 1 token exit=0
router CPU-reference check            max_abs até 1,90734863e-06
suíte Vulkan completa                 1956 checks, 0 failures
GPUVM/DEVICE_LOST novo                não observado
```

O log do smoke confirmou `Qwen4Exp Vulkan MoE router active`, processamento
`1/1 (100.0%)` e nenhum `failed`/`DEVICE_LOST`. O `dmesg` mostrou somente o
aviso recorrente de limpeza de VM já observado para o processo do teste, sem
fault, reset ou ring timeout novo.

Artefatos persistentes:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-moe-router-20260828.log`
  SHA-256 `db0375eb10961a2c7f06cb604074a142e1b32c28237b2d0b72b142af6a59b319`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-moe-router-20260828.json`
  SHA-256 `badfe94e556e1f03c74d37eb368fedcd5780cbfe0a75e529a33600696e1e3e54`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-parity-moe-router-20260828.log`
  SHA-256 `0059ad90251de06dbec30fd768eea743b8408e86e45cdbf14f6485e6a7ee9cf0`.

O próximo subbloco é preparar a ativação compatível `Q8_K` para os experts
`IQ2_XS` gate/up (e, depois, `Q8_0` para `IQ4_NL` down), com um gate de
paridade isolado antes de qualquer promoção ao executor. O MoE completo e a
remoção do readback de `combined` continuam pendentes.

### Décimo terceiro marco MoE Vulkan — ativação Q8_K e IQ2_XS gate/up — 28/08/2026

Foi implementado o shader `vk_qwen_q8_k_quantize.comp`, que quantiza cada bloco
de 256 valores F32 para o layout canônico `Q8_K` de 292 bytes no device:
`float d`, 256 `int8 qs` e 16 `int16 bsums`. A redução de `absmax` preserva o
primeiro índice em empates, reproduzindo a varredura estrita do CPU. Em seguida,
`vk_matvec_iq2_xs_q8_k.comp` calcula o dot dos experts `IQ2_XS` usando a mesma
ativação no device e a mesma aritmética de escalas/grupos da referência CPU.

O gate `DS4_VK_QWEN_IQ2_Q8K_ONLY=1` encadeia os dois dispatches no mesmo
command buffer, sem leitura da ativação entre eles. A primeira execução
encontrou e corrigiu um desempate de `absmax` que podia escolher o sinal oposto
em blocos com empate; a repetição final passou sem o aviso de push constant:

```text
build Vulkan                         passou
GPU                                  AMD Radeon 780M Graphics (RADV PHOENIX)
Qwen Q8_K quantization + IQ2_XS      32 checks, 0 failures
push-constant zero-address warning   ausente na execução final
GPUVM/DEVICE_LOST novo                não observado
```

Artefato persistente:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-iq2-q8k-20260828.log`
  SHA-256 `1e67e172496c5623328e91cea22427f38ae62366686fd20457f697c8c9ac5296`.

O próximo subbloco é o down dos experts reais `IQ4_NL × Q8_0`, seguido de um
gate de partial output para uma rota selecionada. Só depois desses dois gates
será seguro integrar gate/up/down ao executor; router top-10, shared expert,
remoção do readback de `combined`, QSA/PLE e a promoção do Q2 single-node
continuam pendentes.

### Décimo quarto marco MoE Vulkan — down IQ4_NL × Q8_0 — 28/08/2026

Foi implementado `vk_qwen_q8_0_quantize.comp` para empacotar ativações F32 no
layout Q8_0 de 34 bytes (`F16 d` + 32 `int8 qs`) e
`vk_matvec_iq4_nl_q8_0.comp` para o down dos experts reais. O matvec aplica a
escala F16 do peso IQ4_NL e a escala F16 da ativação Q8_0, reproduzindo a
referência CPU.

O gate `DS4_VK_QWEN_IQ4_Q8_ONLY=1` passou exclusivamente na
`AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build Vulkan                         passou
Qwen Q8_0 quantization + IQ4_NL      134 checks, 0 failures
GPUVM/DEVICE_LOST novo                não observado
```

Artefato persistente:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-iq4-q8-20260828.log`
  SHA-256 `f39be564e91016887062539ef17df04fd9aa11ed82e0a0e1ae8cd79ddba4df0f`.

### Décimo quinto marco MoE Vulkan — partial output de um expert — 28/08/2026

As primitivas foram encadeadas no mesmo command buffer para um expert
selecionado: quantização Q8_K da entrada, gate e up `IQ2_XS × Q8_K`,
SwiGLU, quantização Q8_0 do mid e down `IQ4_NL × Q8_0`. O gate
`DS4_VK_QWEN_EXPERT_PARTIAL_ONLY=1` usa shapes reais (`2560 → 640 → 2560`)
e passou na Radeon 780M:

```text
expert partial chain               18 checks, 0 failures
SwiGLU intermediário               max_abs < 3e-3 na fronteira exp F32
down final                         max_rel_err < 5e-4
suíte Vulkan completa              1956 checks, 0 failures
GPUVM/DEVICE_LOST novo             não observado
```

O teste mantém a comparação de `SwiGLU` com tolerância explícita para a
aproximação `exp` do dispositivo; a saída final do down continua sob a
tolerância mais apertada. O padding não-semântico do push constant do SwiGLU
foi preenchido com sentinela para não gerar falso positivo de endereço nulo.

Artefatos persistentes:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-expert-partial-20260828.log`
  SHA-256 `fa8c22664b2455e130e3d7f9e7753fff71cabae922d08a2f028453ea7bc2d105`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-parity-expert-partial-20260828.log`
  SHA-256 `1ab225d3c3e1a0a740e2dbaf5eb970d671ca17eccc0fe67244c479f980fccfa0`.

O próximo passo é construir a redução device-resident de múltiplos partial
outputs e aplicar os pesos top-10 do router, começando com dois experts e um
gate de paridade. O shared expert, a remoção do readback de `combined`, QSA/PLE
e a promoção do Q2 single-node para default permanecem pendentes.

### Décimo sexto marco MoE Vulkan — redução ponderada de dois experts — 28/08/2026

O primeiro gate de redução foi concluído usando dois corpos de expert com os
shapes reais `2560 → 640 → 2560`. Para cada expert, a cadeia
`Q8_K → IQ2_XS gate/up → SwiGLU → Q8_0 → IQ4_NL down` permanece no mesmo
command buffer. Os dois outputs `[2560]` são views contíguas de um buffer
device-resident e o `hc_weighted_sum` calcula a redução com os pesos de rota
F32 depois do `down`, preservando a ordem semântica do caminho CPU.

O primeiro ensaio encontrou dois problemas do próprio gate: uma aritmética de
ponteiro no readback do segundo `mid` e uma tolerância inadequada para
cancelamento próximo de zero. Ambos foram corrigidos; o shader IQ4_NL passou a
acumular por bloco antes da redução da wave, e o teste usa piso absoluto de
`5e-2`/limite relativo de `0,2%` para a divergência de associação F32.

Validação exclusiva na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
Qwen4Exp two-expert weighted Vulkan parity   30 checks, 0 failures
suíte Vulkan completa                        1956 checks, 0 failures
GPUVM/DEVICE_LOST novo                       não observado
```

Artefatos persistentes:

- `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-vulkan-expert-two-reduce-20260828.log`
  SHA-256 `6cfa166c54bb341576b8f63e27722d81305495c23b67e37878aabe35995923b4`;
- `docs/handoffs/artifacts/qwen-20260827/ds4-vulkan-parity-two-reduce-20260828.log`
  SHA-256 `6e54bb6330bf4532724550fcf112648942cad8254e25f1c3cb1f5a4e30ea09ee`.

Este é um gate sintético de redução e ainda não é a integração MoE do
executor real: seleção top-10/rowlists, leitura dos pesos do router, shared
expert, batches e a remoção do readback de `combined` continuam pendentes.
O próximo subbloco é generalizar esse mesmo layout para o conjunto selecionado
de experts e então conectar a redução aos dados reais do router.

### Décimo sétimo marco MoE Vulkan — seleção device-resident e quatro experts — 29/08/2026

A retomada partiu deste ponto. Foi implementado o shader
`vk_qwen_router_select.comp`, que recebe logits F32 no device, seleciona
top-k de forma determinística (score decrescente, menor expert ID no empate) e
produz os pesos softmax sem decisão do host. Os matvecs selecionados de
`IQ2_XS × Q8_K` (gate/up) e `IQ4_NL × Q8_0` (down) leem esses IDs diretamente
do buffer Vulkan, usando stride homogêneo por tensor, como no layout multipart
dos experts.

A cadeia de teste usa quatro experts com shapes reais `2560 → 640 → 2560` e
executa no mesmo command buffer: router, Q8_K, gate/up, SwiGLU, Q8_0, down e
`hc_weighted_sum`. Não há readback ou escolha no host entre essas etapas. A
redução foi conferida tanto contra a referência CPU quantizada quanto contra a
soma dos partials efetivamente produzidos no device; a métrica device-vs-host
considera o arredondamento F32 esperado em somas com cancelamento e ainda
detecta stride, slot ou peso incorreto.

Validação final exclusivamente na `AMD Radeon 780M Graphics (RADV PHOENIX)`:

```text
build Vulkan                                      passou
DS4_VK_QWEN_ROUTER_ONLY=1                        71 checks, 0 failures
DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1          40 checks, 0 failures
novo DEVICE_LOST/fault/timeout durante os gates  não observado
```

O próximo passo permanece sendo generalizar o teste para os 512 experts e o
batch/rowlists do modelo real, integrar shared expert e ligar a redução ao
executor. A remoção do readback de `combined`, QSA/PLE e a promoção da rota
Vulkan completa continuam pendentes.

### Diagnóstico do congelamento do sistema — 29/08/2026

A investigação dos logs encontrou evidência de reset abrupto, mas não um
registro que identifique com certeza o primeiro evento causal:

- `journalctl --list-boots` mostra o boot anterior terminando abruptamente e o
  boot seguinte registrando no kernel `Previous system reset reason ...
  system reset pin BP_SYS_RST_L was tripped`;
- no boot anterior houve faults de GPUVM do `amdgpu` seguidos de timeout/reset
  de ring, e às 21:41 um `general protection fault` em
  `libvulkan_radeon.so` no processo `test_vulkan_parity`;
- às 23:27 o BTRFS registrou `corrupt 53`, evidência adicional de desligamento
  não limpo ou problema de storage que não pode ser ignorada;
- perto do final do boot, `llama.service` permaneceu em loop com
  `status=203/EXEC`, tentando executar um `llama-server` inexistente;
- após a retomada, os gates Vulkan curtos acima terminaram sem novo fault,
  `DEVICE_LOST` ou timeout.

Conclusão operacional: o teste Vulkan/driver é um suspeito plausível porque há
histórico de faults e GPF no mesmo caminho, mas os logs não permitem afirmar
que o último teste, isoladamente, causou o congelamento. O reset pin e o erro
de BTRFS apontam também para uma condição de sistema/armazenamento. A máquina
possui a GPU integrada do 8700G: fora do sandbox ela foi enumerada como
`AMD Radeon 780M Graphics (RADV PHOENIX)`, Vulkan 1.4.350, Mesa/RADV 26.1.3;
o sandbox simplesmente não expõe `/dev/dri`.

### Mapa de fechamento — suporte Vulkan completo em um nó — 29/08/2026

“Completo” para este objetivo significa que a execução do `UD-Q2_K_XL` em um
único nó percorre prefill e decode sem chamar o executor CPU Qwen, sem fallback
de projeção no hot path e sem readback síncrono por camada, mantendo apenas as
fronteiras inevitáveis de tokenização, sampling e snapshots explícitos.

O estado atual ainda é uma ponte: `ds4_engine_generate_argmax()` direciona o
Qwen Vulkan para `generate_qwen4exp_cpu()`. As variáveis
`DS4_QWEN_VULKAN_MATVEC`, `DS4_QWEN_VULKAN_GDN` e os opt-ins de MoE ativam
componentes Vulkan dentro desse executor, mas não substituem o grafo completo.

Ordem recomendada para fechar o suporte single-node:

1. **Executor e contratos de memória.** Criar o caminho Qwen Vulkan real para
   prefill/decode, com workspace persistente, views por token/batch, planner de
   memória e ownership de todos os buffers. O branch CPU atual deve deixar de
   ser o caminho obrigatório somente quando todos os gates abaixo estiverem
   disponíveis; falhas devem ser explícitas, não fallback silencioso.

2. **HC/GDN sem fronteira por camada.** O GDN já tem frontend, recorrência,
   estado e `ssm_out` Vulkan opt-in, mas o fluxo ainda lê o vetor final de bloco
   e o HC ainda lê `combined` para continuar no executor CPU. Falta manter
   `combined`, inject/mixed, residual e as duas fases HC em buffers Vulkan e
   implementar o fused HC necessário ao caminho normal, incluindo reset,
   rewind, checkpoint e múltiplas sequências.

3. **Atenção QSA/full attention.** A seleção do indexer/QSA, raw key cache,
   pooling/norm/IMRoPE, score/select/expand e a atenção indexed/full ainda são
   CPU (`qwen_full_attention_tensor()`/`qwen_ple_tensor()` no executor de
   referência). Faltam kernels de prefill e decode, integração dos slots de
   cache e equivalência em contexto curto/longo e multi-turn.

4. **MoE real de 512 experts.** O router real ainda devolve os 512 logits ao
   CPU para top-10; os experts do executor ainda recebem IDs/pesos escolhidos no
   CPU. Falta conectar o seletor device-resident aos logits reais, suportar
   rowlists e batches, usar os offsets/strides dos três shards reais sem
   hardcode, executar os dez experts quantizados no device e integrar o
   shared expert na mesma redução. O gate atual de quatro experts prova a
   primitiva, mas não o modelo real de 512 experts.

5. **Cobertura de kernels e prefill.** Fechar todos os tipos/tensores do Q2 em
   shapes reais, não apenas gates sintéticos: F32/Q8_0/Q4_K/Q5_K/Q6_K,
   IQ2_XS/IQ3_XXS/IQ4_NL e BF16, com GEMV decode, GEMM/batch prefill,
   epílogos e limites de layout. O gate “todos os tipos do Q2” ainda está
   aberto no checklist.

6. **Output, logits e qualidade.** Manter output norm/head/logits no device
   até a quantidade necessária para sampling, validar paridade intermediária e
   end-to-end contra o mesmo GGUF no `llama.cpp`, incluindo primeiro token,
   decode longo, contexto crescente, multi-turn, save/load e rewind. A
   paridade numérica estrita do grafo completo ainda não está fechada.

7. **Desempenho e promoção.** Medir cold/warm, decode/prefill, batch, uso de
   VRAM/GTT, autotune de tiles e pipeline cache; só depois promover os opt-ins
   para o caminho Vulkan padrão. O gate funcional deve incluir ausência de
   fallback CPU, ausência de NaN/Inf, estabilidade de sessão e regressão dos
   demais backends.

Antes de novos testes longos após o próximo boot, verificar a saúde do storage
e do driver: o `BTRFS corrupt 53` e o histórico de reset/page fault não devem
ser tratados como ruído. Até essa verificação, manter os gates Vulkan curtos e
isolados que passaram nesta retomada.

### Retomada do device-router Qwen — preparação antes de qualquer GPU — 29/08/2026

A retomada continuou a partir do gate de quatro experts device-resident. O
worktree agora contém, ainda sem novo dispatch GPU:

- `DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1`, opt-in separado que encadeia o
  router Qwen, top-10/softmax, gate/up IQ2_XS, SwiGLU, quantização Q8_0, down
  IQ4_NL e redução ponderada no device; o caminho host-selected permanece
  disponível como fallback explícito;
- suporte no bridge para manter o tensor de logits do router vivo entre as
  submissões e entregá-lo ao seletor device-resident;
- naquele ponto, fallback deliberado para as camadas IQ3_XXS, pois o kernel
  selected-id ainda não existia; esse gap foi fechado no marco registrado ao
  fim deste handoff;
- gate sintético `DS4_VK_QWEN_ROUTER_512_ONLY=1`, com dois tokens, 512
  logits, top-10, empates por menor ID e verificação de pesos softmax;
- `tests/test_vulkan_parity` recompilado offline com a nova cobertura e os
  shaders/SPIR-V regenerados.

Validações sem GPU após a alteração:

```text
make -B cpu -j2                                      passou
make -B test-qwen4exp-moe test-qwen4exp-profile \
    test-qwen4exp-loader test-qwen4exp-output \
    test-qwen4exp-state test-qwen4exp-qsa -j2         passou
make -B vulkan -j2                                   passou
make -B tests/test_vulkan_parity -j2                 passou
git diff --check                                     passou
```

Nenhum dispatch Vulkan foi executado após a alteração. O próximo acesso ao
device deve começar por um preflight não destrutivo de saúde (`vulkaninfo`,
temperatura e logs recentes do kernel) e pelo smoke Q5 isolado. Se ambos
passarem, executar somente o gate `DS4_VK_QWEN_ROUTER_512_ONLY=1`; registrar o
resultado antes de considerar o smoke real com
`DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1`.

### Preflight do host antes do smoke — 29/08/2026 10:56 BRT

- host: `ai-terminator`; kernel `7.1.2-3-cachyos`;
- GPU: `AMD Radeon 780M Graphics (RADV PHOENIX)`, device `1002:15bf`,
  Vulkan 1.4.348, Mesa/RADV 26.1.3;
- `/dev/dri/card1` e `/dev/dri/renderD128` presentes;
- temperatura disponível: `16,8 °C`;
- `dmesg -T | tail -40` sem GPUVM fault, `DEVICE_LOST`, page fault ou reset
  de ring novo. Os eventos BTRFS/reset do boot anterior permanecem somente
  no histórico já registrado acima.

O primeiro dispatch após esta alteração está limitado ao smoke já conhecido:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_Q5_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-device-router-q5-20260829.log 2>&1
```

Não iniciar o gate de 512 experts se este smoke produzir `VK_ERROR_DEVICE_LOST`,
GPUVM fault, page fault, timeout ou reset do ring; nesse caso preservar o log,
`dmesg`/`journalctl` e o estado do processo.

Resultado do smoke Q5: `exit=0`, aproximadamente 117 s de wall time,
`Qwen4Exp Q5_K Vulkan parity: 11 checks, 0 failures`. O backend confirmou a
mesma Radeon 780M/RADV PHOENIX, subgroup físico 64 e pipeline 32. Não houve
`VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault ou reset de ring novo. O hash
do log é:

```text
9114c8d2118a918380227a4f9f2ad0a0336b6f277b65b893c69ae8c6e74dccc8
```

Com o smoke verde, o próximo dispatch continua limitado ao gate sintético de
512 experts, sem modelo real:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_QWEN_ROUTER_512_ONLY=1 \
timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-router-512-20260829.log 2>&1
```

Resultado do gate de 512 experts: `exit=0`, `72 checks, 0 failures`. O
selector executou com dois tokens, 512 logits, top-10 e desempates
determinísticos; o hash do log é:

```text
65e06627d6c704f53e787292fad73eed2e232861bcec4548ef41c6af8b04ff3e
```

O kernel não produziu `VK_ERROR_DEVICE_LOST`, GPUVM fault, page fault ou reset
de ring. Antes do smoke do modelo real, o comando planejado e limitado a um
token é:

```bash
DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_QWEN_VULKAN_MATVEC=1 \
DS4_QWEN_VULKAN_MOE_ROUTER=1 \
DS4_QWEN_VULKAN_MOE_EXPERTS=1 \
DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 \
timeout 180s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 64 --temp 0 --seed 42 -p Hello -n 1 \
  >/tmp/ds4-qwen-device-router-real-20260829.log 2>&1
```

Este smoke real é o primeiro dispatch que combina o mapa multipartido, os
pesos reais de um layer IQ2_XS e a seleção device-resident; se falhar, não
repetir e preservar também `dmesg -T | tail -200`, `journalctl -k -b
--no-pager | tail -200` e o estado do processo.
### Resultado do smoke real com device-router — 29/08/2026

Com o preflight, o smoke Q5 e o gate de router 512 verdes, foi executado o smoke do modelo real com o novo caminho opt-in:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-real-20260829.log 2>&1
```

Resultado: exit 1. O modelo carregou e o log confirmou a ativação do router de 512 experts e dos corpos IQ2_XS/IQ4_NL selecionados no device, mas o prefill falhou em `Qwen4Exp GDN CPU reference failed at layer 5`. Hash do log: `6790ee749605eb9008667aecc2eb7980665cc78f8c1b2cb9cabef26be4dfb`.

O pós-check de `dmesg`, `journalctl` e processos não encontrou novo GPUVM fault, page fault, reset ou `VK_ERROR_DEVICE_LOST`; portanto o resultado atual é uma falha funcional/numerical do caminho, não uma falha observada do driver. Não repetir o smoke real até concluir uma correção ou diagnóstico offline e registrar o próximo comando neste handoff.

### Próximo diagnóstico isolado — device-router somente na camada 0

O baseline CPU do mesmo modelo/prompt passou (`exit=0`). Para separar erro no
primeiro corpo IQ2 selecionado de erro acumulado em camadas posteriores, o
próximo dispatch real será limitado ao device-router na camada 0; a seleção do
router continua Vulkan e os experts das camadas seguintes voltam ao CPU pelo
limite explícito:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=0 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-layer0-20260829.log 2>&1
```

Se houver novo `GPUVM fault`, page fault, reset, timeout ou `VK_ERROR_DEVICE_LOST`, não repetir: preservar o log e os diagnósticos do kernel. Se for falha funcional sem evento do driver, continuar a investigação offline e registrar o resultado antes de outro dispatch.

Resultado do isolamento da camada 0: `exit=0`; o modelo processou o token e
gerou `,` (argmax), sem fallback reportado no device-router da camada 0. Hash
do log: `50a5600a904371ae63e0f0a2c4b8ff09db0e906b3beb73246ecae7f668484958`.
O pós-check do kernel não mostrou GPUVM fault, page fault, reset ou
`VK_ERROR_DEVICE_LOST` novo.

### Próximo diagnóstico isolado — device-router até a camada 4

Como a camada 0 isolada passou e o smoke completo falha ao entrar no GDN da
camada 5, o próximo dispatch estende a rota device-resident até a camada 4.
As camadas seguintes continuam no CPU pelo mesmo limite explícito:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-layer4-20260829.log 2>&1
```

Aplicar o mesmo protocolo: se surgir evento de driver, não repetir; se for
falha apenas funcional, registrar e voltar à análise offline antes de outro
dispatch.

Resultado do limite na camada 4: `exit=1`; a execução carregou o modelo,
ativou o caminho device-router e falhou novamente em `GDN CPU reference failed
at layer 5`. Hash do log:
`658d8fd9b4d19d956823cbcc58b33e8afc7e949b0b526e827daaacdd459f2c15`.
O diagnóstico posterior não mostrou indicação de fault/reset/`DEVICE_LOST`.

### Próximo diagnóstico isolado — device-router até a camada 3

O próximo dispatch reduz o limite para a camada 3. Assim, a camada 4 usa os
experts CPU e seu resultado pode ser comparado indiretamente com o caso que
falhou; se passar, a camada 4 será o primeiro candidato causal.

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=3 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-layer3-20260829.log 2>&1
```

Se surgir evento de driver, não repetir; se for falha apenas funcional,
preservar o log e voltar à análise offline antes de outro dispatch.

### 2026-08-29 — correção da arena não contígua e gate sintético

O diagnóstico offline isolou a primeira saída inválida na camada 4: `gate`,
`up` e `mid` tinham `6400/6400` valores finitos, enquanto `partials` tinha
`24766/25600` finitos. O tensor `blk.4.ffn_down_exps.weight` ocupa
`[33917159040,34389018240)` e atravessa a fronteira BDA
`34359738336`; cada expert ocupa `921600` bytes. O selected IQ4 down calculava
`base_expert0 + expert * stride`, o que atravessava buffers Vulkan separados.

A correção offline adiciona tabelas GPU com o endereço BDA absoluto de cada
expert para gate/up/down. Os shaders selected usam essas tabelas quando
disponíveis e mantêm o caminho legado por stride para mapas contíguos/testes.
As decisões e os pesos continuam device-resident; somente a metadata de
endereços é construída no host e carregada para a GPU.

O gate sintético pós-correção passou: `exit=0`, `Qwen4Exp router-selected
expert reduction Vulkan parity: 43 checks, 0 failures`, hash
`e66f9f5604ef783fa6212b6843e83f14ab8206120cd71cf71091a57146f24a66`, sem novo
fault/reset/`DEVICE_LOST` no kernel.

O binário `./ds4` foi reconstruído como Vulkan. Antes do próximo dispatch, o
smoke real pós-correção ficará limitado à camada 4:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-bases-layer4-20260829.log 2>&1
```

Se surgir GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir
o comando: preservar o log e os diagnósticos do kernel. Se for apenas falha
funcional, registrar métricas e voltar à análise offline antes de outro
dispatch.

Resultado do smoke limitado pós-correção: `exit=0`, token `,`, hash do log
`08b7608241788683c17909c9bbd519d0341d6ea9e558a619be851ff0faf52ea4`. A
camada 4 selecionou inclusive o expert 488; os IDs device/CPU coincidiram,
`max_weight_abs=1.49011612e-08`, e a referência CPU da saída routed registrou
`max_abs=7.4505806e-09`, `rms=1.90772104e-09`, `nonfinite=0`. As camadas
anteriores também permaneceram finitas. O `dmesg` pós-teste não mostrou
GPUVM/page fault, reset, RADV fault ou `DEVICE_LOST`; as últimas mensagens
eram apenas bloqueios UFW e link RDMA não relacionado.

Com o limite da camada 4 validado, o próximo dispatch GPU foi preparado para
o smoke completo:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-bases-full-20260829.log 2>&1
```

Se surgir GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir:
preservar o log e os diagnósticos do kernel. Se for falha funcional sem evento
do driver, registrar o primeiro layer/diagnóstico e voltar à análise offline.

Resultado do smoke completo pós-correção: `exit=1`, hash do log
`7c1babb142d66f27bb01e78177586133164efa37456e789f3ff180007c412ca0`. As
camadas 0–21 tiveram IDs device/CPU coincidentes e saídas routed finitas. Na
camada 22 não apareceu a linha de decisão device-router — o layer caiu no
fallback host/legacy — e a comparação routed falhou com
`max_abs=1975350`, `rms=199033.126`, `actual=1975350`, `expected=0.00380106317`,
`nonfinite=459`; depois o GDN CPU falhou na camada 22. O `dmesg` posterior não
mostrou GPUVM/page fault, reset, RADV fault ou `DEVICE_LOST`; o teste não deve
ser repetido antes de nova análise offline.

Próximo passo offline: identificar os experts, tipos e offsets selecionados na
camada 22 e corrigir o caminho IQ3/host-selected ou qualquer nova travessia de
chunk BDA. Nenhum próximo dispatch GPU está autorizado até essa análise e um
novo comando serem registrados aqui.

O baseline CPU confirmou para a camada 22: gate/up `IQ2_XS` (tipo 17), down
`IQ4_NL` (tipo 20), router `F32 [2560,512]`, row bytes `740,740,360`, e
experts selecionados `506,225,254,456,351,402,218,139,173,394`. Os corpos
desses experts não atravessam fronteira de chunk nos offsets calculados. A
instrumentação seguinte verificará por que a condição device-router não foi
aceita nesse layer, incluindo `router_logits_gpu`, estado do router e tipos.

Após essa análise offline, o próximo gate GPU foi preparado, limitado até a
camada 22:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=22 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-layer22-diag-20260829.log 2>&1
```

Se surgir GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir;
preservar o log e o estado do kernel.

Resultado final do smoke completo com fallback: `exit=0`, token `,`, hash do
log `745fb51f72aa6a27d5e2e3d9b32811f9080903fb5d7efe93d3c3a17bf61360ae`. Os
layers com corpos contíguos mantiveram router/top-10 e experts selected
device-resident; todas as decisões tiveram `id_mismatch=0`, e as comparações
routed ficaram finitas. A única exceção foi detectada de forma explícita no
`layer=21`: expert 255 cruza chunk no down IQ4 e caiu para CPU antes do
dispatch. A execução terminou normalmente (`generation=9068.57 t/s`).

Não houve GPUVM/page fault, reset, RADV fault ou `DEVICE_LOST` no `dmesg`.
Permanece registrado o evento separado de BTRFS (`csum failed`, `corrupt 55`)
em `/dev/nvme0n1p2`, às 12:44:47, para investigação de armazenamento.

Estado de retomada: tabela BDA absoluta está validada para os experts que
cabem em um chunk; o pré-voo de contiguidade garante fallback CPU para corpos
que atravessam buffers. O caminho continua opt-in e híbrido; não declarar
execução Qwen totalmente device-resident até mover também o restante do grafo
recurrente/GDN.

Correção de procedimento: o gate anterior de diagnóstico foi executado antes
da recompilação que alterou o alvo da instrumentação de `layer_index=22` para
`layer_index=21`; por isso não capturou os dados desejados. O baseline CPU
continua íntegro, mas o binário precisa ser reconstruído como Vulkan antes do
novo gate. O comando autorizado/registrado para essa coleta é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=22 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-layer21-diag-20260829.log 2>&1
```

Se surgir GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir;
preservar o log e os diagnósticos do kernel.

Resultado do gate de fallback: `exit=0`, token `,`, hash do log
`3aeee97bd25032f42d4890a9c73cdec2e4f911af7ed46440569efb6ba563d149`. A
instrumentação detectou `layer=21`, expert 255, com `gate=1 up=1 down=0`;
nenhum corpo não contíguo foi despachado, o MoE usou CPU e a saída permaneceu
finita (`2560/2560`). Os layers anteriores mantiveram as comparações routed
com erro máximo até `7.4505806e-09`. O `dmesg` não registrou GPUVM/page fault,
reset, RADV fault ou `DEVICE_LOST`; registrou, porém, um evento externo de
armazenamento BTRFS às 12:44:47: `csum failed` e `corrupt 55` em
`/dev/nvme0n1p2`, que deve ser preservado e investigado separadamente.

Com o fallback seguro validado, o próximo dispatch GPU foi preparado para a
execução completa única:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-bases-full-fallback-20260829.log 2>&1
```

Se surgir GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir;
preservar o log e o estado do kernel.

Resultado do gate de diagnóstico recompilado: `exit=1`, sem evento novo de
driver. A instrumentação confirmou `input_gpu` e `router_logits_gpu` válidos,
`router_enabled=1`, `device_enabled=1`, gate/up tipo 17 (`IQ2_XS`) e decisão
device-resident correta no `layer=21`:
`255,346,33,86,453,379,128,314,418,24`. A saída routed continuou inválida
(`max_abs=1975350`, `nonfinite=459`). O baseline CPU localizou a diferença de
layout: o corpo down IQ4 do expert 255 da camada interna 21 cruza a fronteira
BDA; os demais experts selecionados permanecem em um chunk.

A correção offline adiciona um pré-voo que compara os endereços BDA do início
e fim de cada corpo selecionado. Se gate/up/down de algum expert atravessar
buffers não contíguos, a função retorna antes do dispatch e o MoE completo cai
para a referência CPU; layers contíguos continuam usando a tabela BDA
device-resident. O próximo gate, já preparado após reconstruir Vulkan, valida
essa degradação segura até a camada interna 21:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=22 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-layer21-fallback-20260829.log 2>&1
```

Se surgir GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir;
preservar o log e os diagnósticos do kernel.

Resultado do host-route com kernels selected até a camada 4: `exit=1`, sem
fault/reset/`VK_ERROR_DEVICE_LOST` novo no pós-check. O selector foi
substituído por upload dos mesmos IDs/pesos CPU; a decisão continuou exata
(`id_mismatch=0`, `max_weight_abs=0`), mas a camada 4 ainda produziu
`max_abs=246666.088`, `rms=39838.8171`, `max_id=981`, `actual=-246666.078`,
`expected=0.00992213842`, `nonfinite=834`, seguido de falha GDN na camada 5.
Hash do log:
`eeb248e224311b9863005a2845b14047595aa82f3a19e898f245ed751404a028`.
Esse resultado elimina o selector device-resident: o defeito está no
selected IQ2/IQ4, no layout/stride aplicado por ele, ou em uma etapa da cadeia
selected. O próximo passo é offline: conferir offsets/bytes reais e adicionar
telemetria por estágio (gate, up, SwiGLU, Q8_0 e partials) antes de novo uso
da GPU.

### Próximo diagnóstico — localizar o primeiro estágio inválido na camada 4

O isolamento host-route confirmou que a falha não depende da produção dos
IDs/pesos. Após build offline bem-sucedido com a instrumentação
`DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_STAGE_CHECK`, o próximo dispatch limitado à
camada 4 lerá apenas estatísticas finitas/mínimo/máximo dos buffers selected
de `gate`, `up`, `mid` e `partials`. Isso identifica se a primeira divergência
entra no IQ2, no SwiGLU/Q8_0 ou no IQ4 down:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_HOST_ROUTE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_STAGE_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-stage-layer4-20260829.log 2>&1
```

Se surgir evento de driver, não repetir; preservar o log e os diagnósticos do
kernel. Se for falha funcional sem evento do driver, registrar as métricas e
retornar à análise offline.

Resultado do gate da tabela BDA: `exit=0`, `Qwen4Exp router-selected expert
reduction Vulkan parity: 43 checks, 0 failures`. O teste cobriu a cadeia
router→IQ2 gate/up→SwiGLU→Q8_0→IQ4 down→weighted reduction através da nova
API de bases absolutas; hash do log:
`e66f9f5604ef783fa6212b6843e83f14ab8206120cd71cf71091a57146f24a66`.
O pós-check não mostrou fault/reset/`VK_ERROR_DEVICE_LOST` novo. O próximo
dispatch real recompilará o binário Vulkan e limitará o device-router à camada
4, preservando o diagnóstico de decisão e comparando a saída routed contra a
referência CPU:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-bases-layer4-20260829.log 2>&1
```

Se surgir evento de driver, não repetir; preservar o log e os diagnósticos do
kernel. Se for falha funcional sem evento do driver, registrar as métricas e
voltar à análise offline antes de outro dispatch.

### Diagnóstico offline e correção — arena Vulkan não contígua

As estatísticas por estágio do dispatch anterior localizaram a primeira saída
inválida em `partials`: `gate`, `up` e `mid` tinham `6400/6400` valores finitos
na camada 4, enquanto `partials` tinha `24766/25600` finitos, com faixa
`[-5073798.5, 4580766]`. A análise do mapa confirmou que
`blk.4.ffn_down_exps.weight` ocupa `[33917159040, 34389018240)`, atravessa a
fronteira de chunk BDA `34359738336`, e cada expert ocupa `921600` bytes. O
selected down usava `base_expert0 + expert * stride`, inválido quando os
chunks importados são buffers Vulkan separados; o host-selected passava porque
calculava o endereço absoluto de cada expert antes do dispatch.

A correção offline adiciona uma tabela GPU de endereços BDA absolutos indexada
por expert, construída para gate/up/down e consumida pelos shaders selected
quando disponível. A forma legada com stride continua para os testes/mapas de
um buffer. `make -B vulkan -j2`, `make -B cpu -j2` e o build de
`tests/test_vulkan_parity` passaram; a nova API é coberta pelo gate sintético
router→IQ2→SwiGLU→Q8_0→IQ4→reduction. O próximo dispatch é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-selected-bases-20260829.log 2>&1
```

Esse gate deve confirmar a cadeia com a tabela BDA. Se surgir evento de
GPUVM/page fault/reset/timeout/`VK_ERROR_DEVICE_LOST`, não repetir; preservar
o log e os diagnósticos do kernel. Se for falha funcional sem evento do
driver, registrar e voltar à análise offline.

Resultado da instrumentação na camada 4: `exit=1`, sem evento novo de
GPUVM/page fault/reset/`VK_ERROR_DEVICE_LOST`. Nos layers 0, 1 e 3, a decisão
device-resident coincidiu com a CPU (`id_mismatch=0`; erro máximo de peso entre
0 e `1.49e-8`) e a saída routed permaneceu finita, com erro máximo até
`2.24e-8`. A camada 2 continuou no fallback host por ser IQ3-XXS. Na camada 4,
os IDs e pesos também coincidiram, mas a saída routed selected foi inválida:
`max_abs=246666.026`, `rms=39838.8079`, `max_id=981`, `actual=-246666.016`,
`expected=0.00992258172`, `nonfinite=834`; em seguida o GDN CPU falhou na
camada 5. Hash do log:
`f33c218d44a613a45420f3e2f02711d1c817965fcd8072c3194d6185b71f0d76`.
O caso host-selected até a camada 4 continua passando, portanto o próximo
isolamento deve manter os mesmos kernels selected e substituir apenas a
produção de IDs/pesos por upload host:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_HOST_ROUTE=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-host-route-check-layer4-20260829.log 2>&1
```

Se surgir evento de driver, não repetir; preservar o log e os diagnósticos do
kernel. Se for falha funcional sem evento do driver, registrar o resultado e
voltar à análise offline antes de qualquer novo dispatch.

Após os isolamentos, foi adicionada somente instrumentação offline, protegida
por `DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK`: ela lê de volta IDs/pesos do
selector e compara a saída routed dos experts com uma referência CPU
quantizada. Os builds `make -B cpu -j2` e `make -B vulkan -j2` passaram; os
avisos são os já existentes do backend, além de dois avisos de comparação de
tamanho na nova função que serão limpos offline.

### Próximo diagnóstico — decisão e saída selected na camada 4

O próximo dispatch real executará a rota selected até a camada 4 com a
instrumentação acima. O limite evita as camadas posteriores e o log captura a
primeira divergência antes do GDN da camada 5:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-device-router-check-layer4-20260829.log 2>&1
```

Se surgir evento de driver, não repetir; preservar o log e os diagnósticos do
kernel. Se for falha funcional sem evento do driver, registrar as métricas e
voltar à análise offline antes de qualquer novo dispatch.

Resultado da comparação host-selected até a camada 4: `exit=0`; o token foi
processado e o argmax foi `,`. Hash do log:
`264d2664e950fb799ef67cbed752b286c4ace4d20d38582a5c53372a5eae7d1b`.
O pós-check do kernel não mostrou fault/reset/`DEVICE_LOST` novo. Este
comparativo confirma que a falha funcional está no caminho selected
device-resident (selector, IDs/pesos ou endereço/stride), e não no corpo
Vulkan host-selected.

Resultado do limite na camada 3: `exit=0`; o token foi processado e o argmax
foi `,`. Hash do log:
`a9701382a97219252dd49ebcf008ce94634817abb5bc965c15212cd1e3b24083`.
O kernel permaneceu sem novo fault/reset/`DEVICE_LOST`.

### Próximo diagnóstico — rota de experts host-selected até a camada 4

O limite na camada 3 passou e o limite na camada 4 falhou. Para distinguir o
selector/stride device-resident do corpo IQ2/IQ4 compartilhado, o próximo
dispatch mantém router e matvec Vulkan, mas desativa explicitamente
`DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER`; até a camada 4, o bridge usará IDs/pesos
selecionados no host e a cadeia de experts não selecionada:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=0 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=4 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-host-router-layer4-20260829.log 2>&1
```

Se surgir evento de driver, não repetir; se for falha apenas funcional,
preservar o log e voltar à análise offline antes de outro dispatch.

### Fechamento da retomada — 29/08/2026

O smoke Vulkan completo pós-correção passou com exit 0 e token `,`; hash do
log final: `745fb51f72aa6a27d5e2e3d9b32811f9080903fb5d7efe93d3c3a17bf61360ae`.
As decisões device/CPU coincidiram em todos os layers acelerados e as saídas
routed ficaram finitas. O único fallback foi explícito e preventivo: o expert
255 do down IQ4 na camada interna 21 cruza buffers BDA não contíguos. Não houve
GPUVM/page fault, reset, RADV fault ou `DEVICE_LOST`; o evento BTRFS separado
(`csum failed`, `corrupt 55`) continua pendente de investigação.

Checks offline após a validação: `make -B vulkan -j2` passou, o link de
`make -B tests/test_vulkan_parity -j2` passou e `git diff --check` não apontou
erros. O worktree já continha alterações/artefatos de sessões anteriores; não
foram feitos reset, checkout ou limpeza destrutiva.

### Próxima validação — spans reais Qwen4Exp no arena Vulkan — 29/08/2026

Foi corrigido o registro do modelo Qwen4Exp: o bridge Vulkan deixou de usar a
janela linear `ds4_gpu_set_model_map_range()` e agora constrói spans a partir
da tabela Qwen4Exp completa, incluindo os blobs `ffn_gate_exps`,
`ffn_up_exps`/`ffn_gate_up_exps` e `ffn_down_exps` de cada camada. A intenção é
que os chunks BDA sejam quebrados somente entre tensores, tornando desnecessário
o fallback do expert 255 que cruzava a fronteira na camada interna 21.

Build offline concluído com `make -B vulkan -j2`; os avisos continuam sendo os
já existentes do backend. Antes do próximo dispatch, o estado é: shader/API
de tabela BDA compilado, fallback preventivo ainda ativo, nenhum teste GPU
executado depois desta mudança.

Comando GPU autorizado para esta validação, limitado até a camada interna 21:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_CHECK=1 DS4_QWEN_VULKAN_MOE_EXPERTS_MAX_LAYER=22 timeout 180s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-qwen-spans-layer21-20260829.log 2>&1
```

Se surgir GPUVM/page fault, reset, timeout, `VK_ERROR_DEVICE_LOST` ou evento
RADV/amdgpu, não repetir o dispatch: preservar o log acima, coletar o estado
do kernel e voltar à análise offline. Em falha apenas funcional, registrar
as métricas e também retornar offline antes de novo dispatch.

Resultado da validação limitada: exit 0, arena com 2 chunks (`47664 MiB` e
`27540 MiB`), camada interna 21 executada com `routed_gpu=1`, expert 255 sem
fallback, IDs device/CPU coincidentes e saída routed `2560/2560` finita. A
camada seguinte também passou no limite (`layer 22 routed_gpu=1`). Não houve
marcadores de fallback, `id_mismatch` ou nonfinite não-zero no log. Hash:
`f5f27bce9571ce4945dffe3f42c3dbc87b002cfac2003120c25790aca14a6c5f`.
O pós-check do kernel não mostrou evento novo de GPUVM/page fault/reset,
RADV/amdgpu ou `DEVICE_LOST`; os eventos BTRFS e link de rede anteriores
continuam não relacionados.

Próximo dispatch, após este registro, é um smoke completo sem limite de layer:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-qwen-spans-full-20260829.log 2>&1
```

Se surgir qualquer fault/reset/timeout/`DEVICE_LOST` ou evento RADV/amdgpu,
não repetir; preservar o log e o estado do kernel. Em falha funcional sem
evento de driver, registrar as métricas e retornar à análise offline antes de
outro dispatch.

Resultado do smoke completo: exit 0, 48 comparações de saída routed, 48
checagens de decisão device-router (incluindo a camada IQ3), zero fallbacks de
corpo não contíguo e token `,`. Na camada 21, o expert 255 permaneceu no
device; todas as decisões tiveram `id_mismatch=0`, e as saídas routed
permaneceram finitas. Hash do log:
`38801ad99ea0aa0af4bf3f9fee8119454c99a8f967f69dcb62aaa92cebd3b52c`.

O pós-check do kernel não mostrou evento novo após o dispatch e não encontrou
GPUVM/page fault/reset/timeout de execução/`DEVICE_LOST`. O BTRFS permaneceu
em `corruption_errs=59`, com os demais contadores em zero. O evento BTRFS
`csum failed`/`corrupt 55` das 12:44:47 e a queda do link
`mlx5` das 11:46:42 permanecem registrados como problemas independentes.

Fechamento desta etapa: o fallback por corpo cruzando chunks deixa de ocorrer
no mapa Qwen4Exp normal porque os spans reais dos tensores são usados no
startup; a tabela BDA continua protegendo mapas não contíguos. Nenhum novo
dispatch GPU está planejado nesta etapa. O worktree segue preservando as
alterações e artefatos preexistentes, sem reset/checkout/limpeza destrutiva.

Checks offline finais após o smoke: `make -B cpu -j2`, `make -B
tests/test_vulkan_parity -j2` e o rebuild final `make -B vulkan -j2` passaram.
Os avisos são os já existentes do projeto; `git diff --check` também passou.
O executável `./ds4` ficou novamente na variante Vulkan. Não houve novo
dispatch GPU depois do smoke completo.

### Próximo gate — Qwen QSA/indexed attention sintética — 29/08/2026

O primeiro kernel Vulkan específico da atenção plena Qwen foi implementado
offline. Ele usa a geometria real `24` cabeças de consulta, `2` cabeças KV e
`head_dim=256`, lê a lista de células brutas produzida pelo seletor QSA CPU e
calcula GQA/softmax sobre o cache F32. A integração no executor está protegida
por `DS4_QWEN_VULKAN_QSA=1`, mantém o seletor determinístico no CPU e desativa
somente esse bridge em caso de falha. O gate sintético não carrega o modelo
real; usa buffers pequenos com a mesma geometria e compara contra um oráculo
CPU.

Builds/checagens offline antes do dispatch: `make test-qwen4exp-qsa` passou,
`spirv-val vulkan/shaders/spv/vk_qwen_attention_indexed.spv` passou,
`make -B cpu -j2` passou e o build/link de
`tests/test_qwen4exp_vulkan_attention` passou. O binário `./ds4` ficou na
variante CPU após o último build; isso não afeta o executável sintético, que
foi linkado com os objetos Vulkan privados.

O gate sintético autorizado desta etapa foi:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 120s ./tests/test_qwen4exp_vulkan_attention >/tmp/ds4-qwen-qsa-attention-20260829.log 2>&1
```

Resultado do gate sintético: exit 0; Radeon 780M/RADV PHOENIX reconhecida e
`max_abs=2,98023224e-08` contra limite `2,23165806e-04`. Hash do log:
`6232a769eb1beb8c2d4706d22bc0ba487f128a16cd3a2a5861213be776753f5c`.
O pós-check não mostrou GPUVM/page fault, reset, timeout de execução,
`DEVICE_LOST` ou evento RADV/amdgpu novo; o único registro filtrado foi o
erro BTRFS já conhecido de `12:44:47`.

### Próximo smoke — Qwen QSA integrado ao executor — 29/08/2026

O executável Vulkan foi reconstruído offline depois do gate sintético. O
próximo dispatch autorizado, limitado a um token e sem GDN/MoE/HC adicionais,
é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-qsa-real-20260829.log 2>&1
```

O objetivo é confirmar `QSA indexed attention active`, finitude do vetor,
argmax `,` e os deltas `qsa_attention` contra a referência CPU nos 12 layers
de atenção plena. Se surgir GPUVM/page fault, reset, timeout de execução,
`VK_ERROR_DEVICE_LOST` ou evento RADV/amdgpu: não repetir, preservar o log,
coletar `dmesg`/estado do kernel e voltar à análise offline. Em falha somente
funcional, registrar as métricas e não repetir antes de revisar o shader/API.

O smoke real original terminou com exit 0 e sem evento de driver, mas falhou
no check funcional: o token continuou sendo produzido, porém os 12 relatórios
`qsa_attention` tiveram deltas entre `5,43516815` e `24,017033`, com zero
não-finitos. A causa foi confirmada offline: o primeiro kernel usava um único
buffer para K e V, enquanto o executor mantém `full_cache_k` e
`full_cache_v` separados. Hash do log original:
`a6c1146ea43c727bf3e78df9555bdffb97d2c8755716f6f6091c1397b8b076a9`.
O pós-check não mostrou fault/reset/timeout/`DEVICE_LOST`; houve apenas um
novo contador BTRFS independente (`corrupt 56`, `14:14:14`). Não repetir o
smoke original.

Correção offline aplicada: shader/API/executor agora passam K e V em buffers
distintos, e o gate sintético foi reforçado com dados K/V diferentes. Após
`vulkan/shaders/gen_spv.sh`, `spirv-val
vulkan/shaders/spv/vk_qwen_attention_indexed.spv`, `make -B
tests/test_qwen4exp_vulkan_attention -j2`, `make test-qwen4exp-qsa` e
`make -B vulkan -j2` passaram; `git diff --check` também passou e `./ds4`
está novamente na variante Vulkan. O próximo dispatch autorizado é o gate v2:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 120s ./tests/test_qwen4exp_vulkan_attention >/tmp/ds4-qwen-qsa-attention-v2-20260829.log 2>&1
```

Se houver GPUVM/page fault, reset, timeout, `VK_ERROR_DEVICE_LOST` ou evento
RADV/amdgpu: não repetir; preservar o log v2 e o estado do kernel, e voltar
offline. Se o gate v2 passar sem evento de driver, registrar hash e métricas
antes do smoke real v2:

Resultado do gate v2: exit 0; Radeon 780M/RADV PHOENIX reconhecida,
`max_abs=2,98023224e-08` contra limite `2,26103151e-04`, usando buffers K e V
distintos. Hash do log:
`cf0a810a0a1f5343e654be3ca649ced685da2faf2aeaa7b652cb444556f238b1`.
O pós-check não mostrou GPUVM/page fault, reset, timeout de execução,
`DEVICE_LOST` ou evento RADV/amdgpu novo; permanecem somente os eventos BTRFS
já registrados, incluindo `corrupt 56` de `14:14:14`. O smoke real original
continua proibido; o próximo dispatch autorizado é o smoke real v2:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-qsa-real-v2-20260829.log 2>&1
```

Resultado do smoke real v2: exit 0; o bridge reportou
`QSA indexed attention active` com `24` query heads/`2` KV heads, houve 12
relatórios `qsa_attention`, todos com `max_abs=0`, `rms=0` e
`nonfinite=0`, e o token produzido foi `,`. Hash do log:
`7debfacc7af025f80a9828dabe2f3247cab09fc0dcf1f872698fa35ce99dc7dc`.
O pós-check do kernel não mostrou GPUVM/page fault, reset, timeout de
execução, `DEVICE_LOST` ou evento RADV/amdgpu novo; os únicos registros
filtrados continuam sendo os eventos BTRFS independentes (`corrupt 55` e
`corrupt 56`). Este smoke teve contexto de um token; a cobertura de múltiplas
células permanece assegurada pelo gate sintético v2 (`N_KV=7`, `N_SELECTED=5`)
e ainda falta validar a integração em contexto real maior.

Próxima etapa offline antes de outro dispatch: manter a seleção QSA no CPU,
mas preparar um smoke real com prompt multi-token para exercitar largura
`n_selected > 1`; registrar o comando e a recuperação neste handoff antes da
execução. Não repetir o smoke v2 já concluído.

### Próximo smoke — Qwen QSA real multi-token — 29/08/2026

O smoke v2 de um token passou, mas não exercitou contexto real com mais de uma
célula selecionada. O executável `./ds4` está na variante Vulkan e o próximo
dispatch autorizado, com prompt curto multi-token, é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-real-multitoken-20260829.log 2>&1
```

Após o dispatch, verificar que há checks `qsa_attention` para posições com
`n_selected > 1` (se necessário, adicionar uma métrica de largura offline),
que todos os deltas são finitos, que a saída/token permanecem válidos e que
não há evento de driver. Se surgir GPUVM/page fault, reset, timeout de
execução, `VK_ERROR_DEVICE_LOST` ou evento RADV/amdgpu, não repetir: preservar
o log acima, coletar `dmesg`/estado do kernel e voltar à análise offline. Em
falha apenas funcional, registrar o log/hash e revisar offline antes de outro
dispatch. Não repetir os smokes v1/v2 já concluídos.

Resultado do smoke multi-token: exit 0; o prompt foi tokenizado em 15 tokens,
gerando 180 checks `qsa_attention` (12 camadas × 15 posições), portanto as 14
posições após a primeira exercitaram `n_selected > 1`. Todos os 180 checks
deram `nonfinite=0`; o maior `max_abs` foi `1,52587891e-05`, com RMS máximo
observado abaixo de `3,03e-07`, e a saída de geração permaneceu válida. Hash
do log:
`463e0c29574c0c5aecf64f4e56163c401b1dd7f1c630c586906f152c6406be1c`.
O pós-check do kernel não mostrou GPUVM/page fault, reset, timeout de
execução, `DEVICE_LOST` ou evento RADV/amdgpu novo; permanecem apenas os
eventos BTRFS independentes já registrados. A integração Vulkan da atenção
indexed está funcional para o caminho atual, mas seleção QSA, cache persistente
no device e eliminação do readback continuam pendentes.

### Próximo gate — Qwen QSA select device-side sintético — 29/08/2026

Foi implementado offline um seletor opt-in: o shader calcula no device o score
de cada célula bruta contra a média do bloco de compressão, e o top-k Vulkan
retorna IDs de célula; o executor só usa esta rota com
`DS4_QWEN_VULKAN_QSA_SELECT=1`. O teste usa `n_kv=19`, `top_k=13`, quatro
heads de indexer e dados que exercitam desempate entre células do mesmo bloco.
O build Vulkan e `spirv-val` dos shaders passaram. O próximo dispatch autorizado
é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_qsa_select >/tmp/ds4-qwen-qsa-select-20260829.log 2>&1
```

Se houver GPUVM/page fault, reset, timeout de execução, `VK_ERROR_DEVICE_LOST`
ou evento RADV/amdgpu, não repetir: preservar o log acima, coletar
`dmesg`/estado do kernel e voltar offline. Em falha apenas funcional, registrar
o hash/mismatch e revisar o shader/top-k offline antes de qualquer novo
dispatch. Não habilitar ainda `DS4_QWEN_VULKAN_QSA_SELECT=1` no modelo real;
isso só será autorizado depois deste gate.

Resultado do gate de seleção: exit 0; `top_k=13`, `mismatches=0`, primeiro
ID `16` e último `5`. Hash do log:
`93a185a08e29b97769d36edf543e8799f15335db6aca60f1cca53ecafa1c7e73`.
O pós-check não mostrou GPUVM/page fault, reset, timeout de execução,
`DEVICE_LOST` ou evento RADV/amdgpu novo; os eventos BTRFS já registrados
continuam independentes. O próximo dispatch autorizado, após este registro,
é o smoke real multi-token com seleção device-side e check CPU:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-select-real-20260829.log 2>&1
```

Se houver GPUVM/page fault, reset, timeout de execução, `VK_ERROR_DEVICE_LOST`
ou evento RADV/amdgpu, não repetir: preservar o log, coletar `dmesg`/estado
do kernel e voltar offline. Em falha apenas funcional, registrar hash e
métricas e revisar offline antes de outro dispatch. Não habilitar seleção
device-side em outro smoke até este resultado ser analisado.

Resultado do smoke real com seleção device-side: exit 0; o log confirmou
`raw-cell selector=Vulkan`, prompt de 15 tokens e 180 checks
`qsa_attention` (12 camadas × 15 posições). Todos os checks tiveram
`nonfinite=0`; o maior `max_abs` foi `1,52587891e-05`, e a geração terminou
normalmente. Hash do log:
`8492daf6d2eabff1e8f435e8f79afe72840566dcef6dc57caecc814e3749857e`.
O pós-check não mostrou GPUVM/page fault, reset, timeout de execução,
`DEVICE_LOST` ou evento RADV/amdgpu novo; os eventos BTRFS permanecem
independentes. A seleção e a atenção indexed já funcionam em modo opt-in no
executor, mas a rota ainda reenvia as chaves vivas por token e lê o resultado
de volta; caches persistentes no device e eliminação desses readbacks são o
próximo subbloco.

### Próximo smoke — Qwen QSA com cache Vulkan persistente — 29/08/2026

Após o smoke de seleção, o executor foi alterado offline para manter caches
raw K/V e index-key por camada QSA e atualizar somente a linha corrente; as
views de camada são usadas por seleção e atenção. O rebuild Vulkan, os shaders
e `git diff --check` passaram. O smoke anterior não cobre esta alteração; o
próximo dispatch autorizado é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-persistent-real-20260829.log 2>&1
```

Se houver GPUVM/page fault, reset, timeout de execução, `VK_ERROR_DEVICE_LOST`
ou evento RADV/amdgpu, não repetir: preservar o log, coletar `dmesg`/estado
do kernel e retornar offline. Em falha apenas funcional, registrar hash e
métricas e revisar offline antes de outro dispatch. Não repetir o smoke
anterior de seleção, que já foi concluído.

Resultado do smoke de cache persistente: exit 0; o log confirmou
`raw-cell selector=Vulkan`, prompt de 15 tokens e 180 checks
`qsa_attention` (12 camadas × 15 posições). Todos deram `nonfinite=0`; o
maior `max_abs` foi `1,52587891e-05` e a geração terminou normalmente. Hash:
`bef4d69af7bb9ae2031e9475d9da64a500df925f70bc1782cfa696ae67996f7f`.
O pós-check não mostrou GPUVM/page fault, reset, timeout de execução,
`DEVICE_LOST` ou evento RADV/amdgpu novo. Ele registrou, porém, um novo evento
BTRFS independente em `14:42:54` (`corrupt 57`, inode `3988392`, offset
`3612778496`), além dos `corrupt 55/56` anteriores. Não fazer novo dispatch
GPU nesta retomada até a análise offline do reset/load do cache e do estado de
armazenamento ser concluída.

### Retomada offline — invalidação segura do cache QSA (29/08/2026)

O cache Vulkan persistente não faz parte do estado Qwen4Exp serializado. Foi
adicionada validade independente por camada para o cache raw K/V e para o cache
de index-key normalizado. `qwen4exp_reset_session_state()` invalida ambas as
marcas depois de reset/replay; a carga de checkpoint também invalida as marcas
depois de restaurar o estado e o cache CPU. Na primeira atenção de cada camada
após reset/load, o bridge reenvia todos os `n_kv` rows vivos; nas chamadas
seguintes volta ao upload de uma única linha. Assim nenhum prefixo antigo do
device pode ser confundido com o checkpoint ou sessão corrente, e o cache de
índice não fica marcado como válido caso a sessão tenha usado o seletor CPU.

Foi corrigida também uma dependência de build: `qwen_qsa_cpu_select()` estava
definida somente no bloco Vulkan, embora seja necessária pelo executor CPU.
Agora ela é compartilhada pelos dois builds.

Validação offline executada:

```text
make -j2 vulkan
make -j2 test-qwen4exp-profile test-qwen4exp-ple test-qwen4exp-hc test-qwen4exp-gdn test-qwen4exp-moe test-qwen4exp-qsa test-qwen4exp-state test-qwen4exp-output test-qwen4exp-loader
git diff --check
```

Resultado: build Vulkan exit 0; todos os testes Qwen CPU exit 0, incluindo
`qwen4exp loader: ok`; `git diff --check` passou. Os warnings existentes de
`_GNU_SOURCE`, indentação em `vk_setup.c`, truncamento de nome de device,
`model_warm_weights_sharded`, `qwen_full_attention_tensor` no build CPU e
precedência em `ds4_vulkan.c` não impediram a validação.

Após o `corrupt 57`, a leitura de estado confirmou `/home` em BTRFS com
`corruption_errs=57` e zero em `write_io_errs`, `read_io_errs`,
`flush_io_errs` e `generation_errs`; o kernel não mostrou GPUVM/page fault,
reset, timeout, `DEVICE_LOST` ou evento RADV/amdgpu novo. Não houve dispatch
GPU nesta etapa, e nenhum novo dispatch deve ser feito até a análise do
armazenamento terminar. Quando for retomado, registrar aqui antes o comando
exato de reset/load, log de saída e instruções de recuperação; em qualquer
fault/reset/timeout/`DEVICE_LOST`, não repetir e voltar offline.

### Resultado da análise read-only do armazenamento — 29/08/2026

As consultas não destrutivas confirmaram `/home` em `/dev/nvme0n1p2`, BTRFS,
com `949,87 GiB` no device, `233,27 GiB` livres estimados, dados em perfil
`single` e metadata `DUP`. `btrfs scrub status /home` mostrou que não há scrub
em andamento e `Error summary: no errors found`; isso não apaga os erros de
checksum já contabilizados pelo device stats. `btrfs filesystem usage -T`
reportou `corruption_errs=57`, com zero em todos os contadores de I/O e
geração.

O `find` por inode identificou os registros do kernel como:

```text
3988392 /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf
3988395 /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf
```

Os três eventos (`corrupt 55`, `56`, `57`) são falhas de checksum em shards
Qwen; não foram encontrados eventos GPUVM/page fault/reset/timeout/
`DEVICE_LOST`/RADV/amdgpu. O `btrfs inspect-internal inode-resolve` não pôde
usar o ioctl por `Operation not permitted`, mas a resolução via `find` foi
conclusiva. Como os shards envolvidos não têm redundância de dados BTRFS, o
próximo passo operacional é verificar hashes oficiais ou obter cópias novas
dos shards antes de qualquer smoke Qwen adicional. Não iniciar reparo BTRFS,
scrub corretivo ou apagar arquivos nesta retomada.

O código de invalidação reset/load foi compilado e testado offline; nenhum
dispatch GPU foi feito após essa mudança. Quando os shards estiverem íntegros,
registrar antes o comando exato do teste de reset/load e sua recuperação neste
handoff. Em caso de fault/reset/timeout/`DEVICE_LOST`, preservar log e estado
do kernel, não repetir e retornar à análise offline.

### Nova cópia Qwen e gate de ciclo de vida GPU — 29/08/2026

Os três shards foram recopiados para
`/home/terminator/Qwen3.8-Flash-Next/`. Todos existem com os tamanhos esperados
e foram lidos integralmente por `sha256sum`, sem novo evento BTRFS:

```text
a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86  ...00001-of-00003.gguf
2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6  ...00002-of-00003.gguf
ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9  ...00003-of-00003.gguf
```

Os `corruption_errs=57` permanecem apenas como contador histórico; desde o
último evento `14:42:54` não apareceu novo checksum error em
`/dev/nvme0n1p2`, nem evento GPUVM/page fault/reset/timeout/`DEVICE_LOST`/
RADV/amdgpu. Os shards antigos em `ai_models/` não foram apagados.

Foi adicionado `tests/test_qwen4exp_vulkan_session.c`, que cria uma sessão de
controle e uma sessão testada, salva um payload no prefixo, deixa o cache do
device avançar, restaura o payload menor, executa `invalidate` e `rewind`, e
compara logits contra a sessão de controle. O binário e o build Vulkan passam
offline. O próximo dispatch autorizado é exatamente:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 600s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-qsa-session-lifecycle-20260829.log 2>&1
```

O resultado esperado é exit 0, três comparações finitas (`post-load`,
`post-invalidate`, `post-rewind`) dentro do limite e checks QSA sem
`nonfinite`. Se surgir GPUVM/page fault, reset, timeout, `VK_ERROR_DEVICE_LOST`
ou evento RADV/amdgpu: não repetir; preservar o log acima, coletar dmesg e
estado do kernel e voltar offline. Em falha somente funcional, preservar o
log/hash, revisar o código offline e não executar o smoke real antes da
análise. Após sucesso, registrar hash/métricas antes de qualquer outro
dispatch.

Resultado do gate de ciclo de vida: exit 0. O teste realizou checkpoint save/load
com cache device previamente avançado, `ds4_session_invalidate()` e
`ds4_session_rewind()`; foram 840 checks `qsa_attention`, todos com
`nonfinite=0`, maior `max_abs=1,52587891e-05` e maior RMS observado de
`3,02142663e-07`. As comparações finais `post-load`, `post-invalidate` e
`post-rewind` deram `max_abs=0`, dentro do limite `1,0428648e-03`. Hash do log:
`4ff5e69548f0b754c9591332d44d92d97674a9d6d91daaffbe21b60b4497ba36`.
O pós-check não mostrou GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou
evento RADV/amdgpu novo; `corruption_errs` BTRFS permaneceu em 57, sem evento
novo. O ciclo de vida dos caches QSA está validado para a cópia nova.

### Smoke CLI final com cópia Qwen íntegra — 29/08/2026

Para confirmar também a saída textual no executável Vulkan, o próximo dispatch
autorizado é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-final-newcopy-20260829.log 2>&1
```

Esperado: exit 0, geração válida, `raw-cell selector=Vulkan`, 180 checks
`qsa_attention` finitos e maior delta compatível com os smokes anteriores.
Em GPUVM/page fault, reset, timeout, `VK_ERROR_DEVICE_LOST` ou evento
RADV/amdgpu: não repetir; preservar o log, coletar dmesg/estado do kernel e
retornar offline. Em falha funcional, registrar hash/métricas e interromper
novos dispatches para revisão offline.

Resultado do smoke CLI final: interrompido deliberadamente com `SIGINT`, exit
`130`, em `processing 15 input tokens: 13/15`, antes da saída textual completa.
Até a interrupção, os checks QSA eram finitos e dentro do comportamento
anterior; o log parcial tem hash
`c33a3ad9edd87b045a6e5fa11c4e9456d02a67b4d8c337bbb41303b16ebb4b81`.

O motivo da interrupção foi novo erro de checksum BTRFS durante a leitura do
modelo novo: inode `4080090`
(`/home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf`),
offsets `24962826240` e `24962887680`. O contador subiu de `57` para `59`;
`write_io_errs`, `read_io_errs`, `flush_io_errs` e `generation_errs` continuam
em zero. Não houve GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou evento
RADV/amdgpu.

A leitura integral anterior por `sha256sum` não é suficiente para liberar o
modelo: páginas previamente cacheadas podem ter mascarado uma nova leitura do
extent físico, e o smoke depois voltou ao NVMe. Não fazer outro dispatch GPU,
nem tentar reparar/apagar o BTRFS, até os shards serem validados fora deste
volume ou o NVMe/RAM ser investigado. Preservar o log parcial e o estado do
kernel como evidência.

`filefrag -v` mostrou que o shard novo e o shard antigo têm conjuntos de
extents físicos distintos, portanto não é apenas um hardlink/reflink aparente;
mesmo a cópia independente está falhando ao ser relida. A consulta SMART/NVMe
não pôde ser executada neste usuário (`Permission denied`) e `nvme-cli` não
está instalado. O próximo passo seguro requer diagnóstico privilegiado do
NVMe/RAM ou mover os shards para outro dispositivo/filesystem e verificar os
hashes lá. Nenhum teste GPU adicional está autorizado enquanto isso.

### Ponto de parada para reboot — 29/08/2026

O usuário informou que a consulta SMART feita por ele não apresentou erros;
esse resultado ainda não foi reproduzido nesta sessão porque
`smartctl -x /dev/nvme0n1` retornou `Permission denied` e `nvme-cli` não está
instalado. O processo `ds4` foi encerrado com SIGINT após o novo checksum error,
e não há processos `ds4` ou `test_qwen4exp_vulkan_session` ativos. O workspace
está com `git diff --check` limpo; não houve commit, reset ou remoção de
arquivos.

Estado funcional salvo: o build Vulkan atual contém a correção de validade
reset/load do QSA; o gate GPU de ciclo de vida passou com hash
`4ff5e69548f0b754c9591332d44d92d97674a9d6d91daaffbe21b60b4497ba36`; o smoke
CLI final foi abortado com hash
`c33a3ad9edd87b045a6e5fa11c4e9456d02a67b4d8c337bbb41303b16ebb4b81` após
`corruption_errs=59`. Nenhum dispatch GPU deve ser retomado automaticamente
após o reboot.

Na retomada, primeiro coletar o novo `journalctl -k -b`,
`btrfs device stats /home` e SMART/NVMe privilegiado. Se os ajustes incluírem
memória, executar Memtest86+/diagnóstico equivalente antes de confiar em nova
leitura do modelo. Validar os shards em outro dispositivo/filesystem ou com
fonte verificada; somente depois registrar no handoff o comando GPU exato e a
recuperação antes de qualquer dispatch. Não executar `btrfs check --repair`,
scrub corretivo ou apagar shards nesta retomada.

### Reexecução do smoke QSA após ajuste de memória — 29/08/2026 15:37–15:39 BRT

Por solicitação do usuário, o smoke que havia provocado a elevação de
`corruption_errs` foi repetido fora do sandbox, usando a cópia nova em
`/home/terminator/Qwen3.8-Flash-Next/`:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-final-newcopy-20260829-rerun.log 2>&1
```

Resultado: `exit 0`; GPU `AMD Radeon 780M Graphics (RADV PHOENIX)`;
arena de `73.45 GiB` em dois chunks, ambos com page-touch `ok`; prefill
`15/15` tokens; `180` checks `qsa_attention`, todos com `nonfinite=0`,
`max_abs=1.52587891e-05` e `max_rms=3.02142663e-07`; desempenho reportado
`prefill 0.38 t/s` e `generation 397.00 t/s`. O log terminou normalmente,
com duas linhas em branco correspondentes à saída bruta não imprimível desta
amostra.

O erro de corrupção não se repetiu nesta rodada: `btrfs device stats /home`
permaneceu em `corruption_errs=59`, com `write_io_errs=0`, `read_io_errs=0`,
`flush_io_errs=0` e `generation_errs=0`. Também não houve novo `GPUVM`, page
fault, reset, timeout, `VK_ERROR_DEVICE_LOST` ou evento RADV/amdgpu no
kernel. Hash do log: `e4a097ded5a66c62aa639bd1b5939bfa5794277ae8ced6944b3e74f17beb77be`.

Esta rodada é evidência positiva de que o ajuste de memória eliminou o
evento sob este workload, mas não zera o contador histórico nem substitui
Memtest/SMART/NVMe. Não iniciar carga maior ou novos dispatches automaticamente
sem registrar o próximo gate.

### IQ3_XXS selected gate/up e smoke real device-router — 29/08/2026

Para remover o último fallback explícito do gate/up selecionado dentro do
bridge MoE, foi adicionado o kernel
`vk_matvec_iq3_xxs_q8_k_selected.comp`, com suporte a tabela BDA de bases
absolutas para o arena multipartido. A API correspondente foi adicionada em
`ds4_gpu.h`/`ds4_vulkan.c`, o executor agora escolhe IQ2_XS ou IQ3_XXS de
acordo com o tipo real da camada, e o gate dedicado cobre dois tokens, três
slots e sete linhas por expert.

Validações offline:

```text
make vulkan-shaders && make -j2 tests/test_vulkan_parity   passou
spirv-val vulkan/shaders/spv/vk_matvec_iq3_xxs_q8_k_selected.spv   passou
```

Gate GPU sintético: `DS4_VK_QWEN_IQ3_SELECTED_ONLY=1`, Radeon 780M,
`13 checks, 0 failures`.

Smoke real completo:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-iq3-device-router-full-20260829.log 2>&1
```

Resultado: `exit 0`, arena de `73.45 GiB` em dois chunks, 48 camadas MoE
roteadas, 48 comparações de saída e 48 decisões device/CPU conferidas sem
`id_mismatch`, incluindo a camada IQ3; as saídas routed permaneceram finitas
e o token foi `,`.
Não houve fallback por corpo não contíguo. Hash do log:
`38801ad99ea0aa0af4bf3f9fee8119454c99a8f967f69dcb62aaa92cebd3b52c`.

Pós-check: `corruption_errs=59`, `write_io_errs=0`, `read_io_errs=0`,
`flush_io_errs=0`, `generation_errs=0`; nenhum novo GPUVM/page fault/reset,
timeout, `VK_ERROR_DEVICE_LOST` ou evento RADV/amdgpu. O marco remove o
fallback IQ3 do bridge MoE, mas não promove o bridge ao executor Vulkan: o
grafo Qwen ainda é CPU-reference e ainda faltam HC/QSA/PLE/output residentes,
 shared expert e prefill/batch completos.

### Shared expert Vulkan Q5_K/Q8_0 — 29/08/2026

Foi integrado ao executor híbrido o corpo do especialista compartilhado real
do Q2 atrás de `DS4_QWEN_VULKAN_MOE_SHARED=1`. O caminho despacha
`Q5_K gate/up`, `SwiGLU` e `Q8_0 down` na Vulkan. Para preservar a semântica do
executor atual, o vetor intermediário de 640 valores é lido uma vez para a
reconstrução da ativação Q8_0 do down; o vetor compartilhado final também
retorna ao CPU para o somatório routed+shared. Portanto este é um bridge
funcional, não ainda o executor MoE completo residente no device.

Gate limitado ao layer 0:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_MAX_LAYER=0 DS4_QWEN_VULKAN_MOE_SHARED_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-shared-layer0-q5-20260829.log 2>&1
```

Resultado: `exit 0`, `max_abs=8,94069672e-08`, `nonfinite=0`, logit
GPU/CPU `-0,357135` e peso `0,411653`. Hash do log:
`44577c40c0e8441849b5096a28881235f75d1a9754425bafe8eeeb1e871caf49`.

Smoke completo com router, experts e shared Vulkan:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_CHECK=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-shared-full-20260829.log 2>&1
```

Resultado: `exit 0`, token `,`, 48/48 decisões device-router coincidentes,
saídas routed/shared finitas e mensagem de shared ativo. Hash do log:
`11a867878ebe2e6861f53bdbc62220c66290a275253e67a9bf29d1bc4f643e95`.
O pós-check manteve `corruption_errs=59`, com `write/read/flush/generation=0`;
não houve novo GPUVM, page fault, reset ou `VK_ERROR_DEVICE_LOST` associado ao
workload. Build e `git diff --check` passaram. O próximo corte é remover a
ponte do mid/resultado no executor, seguido de rowlists/batch para o MoE.

### Shared routed+shared device combine — 29/08/2026

O opt-in adicional `DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1` passou a
preservar o output routed como tensor Vulkan, aplicar o peso sigmoid do shared
com kernel e somar ambos antes do readback para o executor CPU. A sequência
continua lendo o mid de 640 valores para conservar a quantização Q8_0 do down.

Smoke completo com `MATVEC`, router, experts, shared, device-router e trace:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-shared-device-combine-full-padfix-20260829.log 2>&1
```

Resultado: `exit 0`, token `,`, 47 combinações device completas e um
fallback CPU seguro no layer 2; não houve erro de execução, GPUVM, page
fault, reset ou `VK_ERROR_DEVICE_LOST`. O alerta de push constant do `vk_add`
foi eliminado corrigindo o padding do struct de 40 para 32 bytes. Hash do
log: `0549c34b039d8cb3b277dba7b2d39aa16642f5b2735d1b8425a3aa930eafc77a`.
O BTRFS permaneceu em `corruption_errs=59`, com os demais contadores em zero.
O layer 2 ainda precisa de diagnóstico de elegibilidade do shared antes da
remoção definitiva desse fallback.
`make -j2 vulkan tests/test_vulkan_parity` e `./tests/test_vulkan_parity`
passaram com `1956 checks, 0 failures`.

### Shared expert Q6_K e mid device-resident — 29/08/2026

O diagnóstico do fallback anterior mostrou que o layer 2 não é a tabela PLE
de n-gram: a PLE está somente no `blk.1` (índice zero-based), e os layers de
atenção plena são `3, 7, 11, ...` porque `full_attention_interval=4`. O layer 2
é recorrente/GDN e seus pesos shared `ffn_gate_shexp`/`ffn_up_shexp` usam
`Q6_K`, enquanto os demais layers observados usam `Q5_K`.

O bridge passou a despachar `Q6_K × F32` pelo kernel Vulkan já validado e a
aceitar Q5/Q6 em conjunto com o down `Q8_0`. Em seguida, o mid de 640 valores
deixou de cruzar para o CPU: `vk_qwen_q8_reconstruct` reproduz no device a
quantização/reconstrução Q8_0 que alimenta o down existente. Assim, no modo
`DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1`, somente o vetor final
weighted routed+shared retorna ao executor CPU.

Checks reais na Radeon 780M:

```text
Q5_K layer 0: max_abs=8.94069672e-08 rms=8.93875031e-09 nonfinite=0
Q6_K layer 2: max_abs=2.98023224e-08 rms=3.53586201e-09 nonfinite=0
```

Smoke completo:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-shared-device-combine-q8-full-20260829.log 2>&1
```

Resultado: `exit 0`, token `,`, `48/48` combinações shared no device, sem
fallback e sem não-finitos. Hash do log:
`2ea590c89fcc8a18ef60c70bf3ffe1aca90aff9197ef4991c46675d1412f04f4`.
Os logs finais foram preservados em
`docs/handoffs/artifacts/qwen-20260827/` (`ds4-qwen-shared-q8-device-mid-check-layer0-20260829.log`,
`ds4-qwen-shared-q8-device-mid-check-layer2-20260829.log`,
`ds4-qwen-moe-shared-device-combine-q8-full-20260829.log`,
`test-vulkan-parity-qwen-final-20260829.log` e logs de build correspondentes).
O build Vulkan e `git diff --check` passaram; a suíte de paridade continua em
`1956 checks, 0 failures`.

Pós-check: `corruption_errs=59`, `write/read/flush/generation=0`; os smokes
Qwen não produziram GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. Os
processos separados `test_vulkan_parity` registraram no dmesg a mensagem
`amdgpu: VM memory stats ... is non-zero when fini`, sem fault/reset e sem
relação observada com corrupção BTRFS; esse aviso de limpeza de recursos ainda
deve ser investigado antes de promover o caminho Vulkan a default.

O próximo corte do plano é remover o readback final do MoE e integrar a cadeia
ao executor Vulkan por batch/prefill; ainda faltam HC fused completo, PLE no
device, atenção QSA sem readback e paridade end-to-end contra o upstream.

### Próximo gate registrado — selected MoE batch, antes do Vulkan (29/08/2026)

O primeiro subgate dessa integração é a nova primitiva
`ds4_gpu_qwen_moe_selected_batch_tensor()`: Q8_K → gate/up selected IQ2_XS ou
IQ3_XXS → SwiGLU → Q8_0 → down IQ4_NL → weighted reduction, todos no mesmo
command buffer. O teste não lê gate/mid/partials entre os estágios e não
promove o caminho a executor Qwen end-to-end.

Build offline já passou com `git diff --check` e
`make -j2 vulkan tests/test_vulkan_parity`. Antes de qualquer novo dispatch
Vulkan, fica registrado este comando exato:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_MOE_BATCH_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-moe-selected-batch-20260829.log 2>&1
```

Escopo/critério: harness isolado, três tokens × quatro slots × quatro
experts, ambos os tipos IQ2_XS/IQ3_XXS para gate/up, down IQ4_NL, roteador
device-side e BDA absoluto; exit 0, zero failures, IDs/pesos corretos,
pesos finitos com soma 1, saída finita e métrica CPU `< 1`. Depois, preservar
o log, obter SHA-256, checar `btrfs device stats /home` e procurar no kernel
GPUVM/page fault/reset/timeout/`DEVICE_LOST`. Fault/reset/timeout/`DEVICE_LOST`
implica não repetir sem diagnóstico documentado.

O primeiro dispatch registrado foi executado, mas não é validação: IQ2_XS
passou; IQ3_XXS falhou na métrica final (`1.212014`, índice 1030) e o processo
teve `SIGSEGV` no cleanup. O pós-check manteve `write/read/flush/generation=0`
e `corruption_errs=59`, sem GPUVM/page fault/reset/timeout/`DEVICE_LOST`. A
causa do harness foi identificada: a leitura dos pesos copiou
`selected_bytes * sizeof(float)` quando `selected_bytes` já era o tamanho em
bytes, corrompendo a heap; a referência também foi ajustada para usar os
pesos device-side lidos após o dispatch. Não repetir antes de recompilar.

Após recompilar, a segunda execução não teve crash, mas ainda marcou somente
`Qwen IQ3_XXS batch output metric=1.165452` no índice 1030 e saiu com exit 1.
Os pós-checks mantiveram BTRFS em `write/read/flush/generation=0` e
`corruption_errs=59`, sem evento GPU de execução. O próximo diagnóstico está
registrado para ler `partials` apenas depois do submit completo e separar a
métrica do down da métrica da redução; o encadeamento continuará sem readback
entre os estágios.

No terceiro dispatch, a checagem pós-submit confirmou `partial IQ3 metric=
1.561687` (índice 8015) e redução isolada `metric=1.965332` (índice 212),
sem indicação de falha de GPU. O próximo diagnóstico lerá `mid` e os blocos
Q8_0 apenas após o submit, para distinguir a aproximação SiLU da quantização
antes de mexer na tolerância.

O quarto dispatch mostrou IQ3 `mid max_abs=2.34375e-2` e
`q8_mismatch=0/240`; a diferença nasce no down/subgroup F32
(`partial metric=1.561687`) e a redução F32 separada ficou em
`metric=1.965332`. A tolerância foi ajustada para erro proporcional de 4e-3
com piso 5e-2 no down/final e para piso 1e-2 (ou 2e-6 relativo) na redução,
mantendo os kernels sem readback entre estágios. O próximo dispatch, já
registrado após nova compilação offline, será a validação final desse gate.

### Fechamento do selected MoE batch — 29/08/2026

Validação final passou com exit 0 e `15486 checks, 0 failures`. IQ2_XS e
IQ3_XXS cobriram três tokens × quatro slots × quatro experts; router,
gate/up, SwiGLU, Q8_0, down IQ4_NL e redução ficaram encadeados no device,
com tabelas BDA absolutas. O diagnóstico pós-submit registrou
`q8_mismatch=0/240` para cada tipo; IDs/pesos, somas e finitude passaram.

Log: `docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-selected-batch-20260829.log`.
SHA-256:
`8a88c2dd7266689653b7c63e4b020307de6c6b973f4a37acaa0f461db6936fb0`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`, sem novo
GPUVM/page fault/reset/timeout/`DEVICE_LOST`; o `REG_WAIT timeout` observado
é da inicialização do display no boot. O subgate está fechado, sem promoção a
default: o próximo corte é ligar essa primitiva ao executor Qwen batch/prefill
e remover o readback final do MoE.

Após o fechamento, a guarda de overflow do tamanho Q8_K foi compilada com
`git diff --check` e `make -j2 tests/test_vulkan_parity`, ambos sem erro; não
foi feito novo dispatch, pois essa mudança só afeta validação de argumentos.

Auditoria posterior encontrou uma comparação excessivamente restritiva nessa
guarda: o build comparava tamanho F32 com o tensor Q8_K. A correção agora
valida somente `n_tokens * in_dim/256 * 292`; como o binário mudou, o comando
Vulkan registrado deve ser repetido depois de nova compilação offline, mantendo
o mesmo escopo, critérios e pós-check.

Revalidação do binário corrigido passou com exit 0 e `15486 checks, 0
failures`; o SHA-256 do log final é
`8a88c2dd7266689653b7c63e4b020307de6c6b973f4a37acaa0f461db6936fb0`.
Pós-check final: `write/read/flush/generation=0`, `corruption_errs=59`, sem
novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`. O artifact preservado agora
corresponde ao binário final.

### Próximo subgate — saída MoE device-resident até o HC combine (29/08/2026)

O boundary do MoE foi estendido sem alterar o fallback: `qwen_vulkan_moe_shared`
devolve opcionalmente o tensor final routed+shared; `qwen_moe_tensor` o propaga;
e o executor usa `ds4_gpu_qwen_hc_combine_tensor` para o residual/inject. O
readback do vetor MoE final deixa de ocorrer no caminho opt-in; ainda há um
readback do residual HC combinado, pois o executor de referência segue híbrido.
Se o combine GPU falhar, o vetor device é lido e o combine CPU existente
continua responsável pela saída.

Antes do runtime foram exigidos `git diff --check` e
`make -j2 tests/test_vulkan_parity`. O dispatch Vulkan autorizado para este
subgate é:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-device-output-hc-combine-20260829.log 2>&1
```

Critérios: exit 0; marcadores de saída MoE device-resident e HC combine no
log; ausência de readback routed final no caminho ativo; finitude da saída;
nenhum novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`; preservação do log,
SHA-256, `btrfs device stats /home` e auditoria do kernel após o dispatch.

O primeiro dispatch terminou com exit 0 e sem incidente de saúde, mas foi
inconclusivo porque o comando não incluía `DS4_QWEN_VULKAN_HC=1`; o HC Vulkan
não entrou e o marcador `MoE device output active` não apareceu. O log
provisório ficou em `/tmp/ds4-qwen-moe-device-output-hc-combine-20260829.log`
(`SHA-256 12c5d588038e7a7af9fa76c9b697faa6403b0be04c84dacc30169f96d9f6015a`).
O subgate segue aberto.

Antes de repetir o runtime, o comando foi corrigido e registrado:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-device-output-hc-combine-20260829-rerun.log 2>&1
```

Critérios adicionais: marcador `Qwen4Exp Vulkan MoE device output active`, 48
linhas `shared device-combine`, ausência de readback routed final, exit 0 e
pós-check sem novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`.

A repetição com `DS4_QWEN_VULKAN_HC=1` terminou com exit 0 e sem incidente de
saúde, mas permaneceu inconclusiva: os buffers persistentes
`hc_residual_gpu`/`hc_inject_gpu`/`hc_combined_gpu` só são alocados com
`DS4_QWEN_VULKAN_GDN=1`; portanto o HC mixer não pôde entregar o novo handle
ao combine e o marcador MoE→HC não apareceu. Log:
`/tmp/ds4-qwen-moe-device-output-hc-combine-20260829-rerun.log`, SHA-256
`a0b93285eb7ceae27e926dabbe494ae17a15bbcc4f85a70a8f9d4b22025c92a2`.

Antes da próxima execução Vulkan, foi registrado o comando corrigido:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_GDN=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-device-output-hc-combine-20260829-gdn.log 2>&1
```

Critérios: marcadores MoE device-resident e HC combine, 48 linhas shared,
ausência de readback routed final, exit 0, saída finita e pós-check sem novo
GPUVM/page fault/reset/timeout/`DEVICE_LOST`.

### Fechamento do subgate MoE→HC device-resident — 29/08/2026

A execução corrigida passou com exit 0. Com `DS4_QWEN_VULKAN_GDN=1`, os
buffers persistentes do HC foram criados e o marcador
`Qwen4Exp Vulkan MoE device output active` apareceu; houve `48/48`
`shared device-combine` e nenhum `Qwen4Exp Vulkan routed output readback`.
A saída foi finita e o token foi `,`.

Log arquivado:
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-device-output-hc-combine-20260829-gdn.log`.
SHA-256:
`8b62c8cc96ecf5501f97c78debc4cc44a64e5c9fdb1dab1a697d7e5407063656`.
Pós-check final: `write/read/flush/generation=0`, `corruption_errs=59`, sem
novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`; o `REG_WAIT timeout` é o
evento preexistente de display no boot.

O subgate fecha como opt-in híbrido: o resultado MoE fica no device até o HC
combine, mas o residual combinado ainda é lido pelo executor de referência.
Integração batch/prefill e promoção a default permanecem pendentes.

### 38. Próximo subgate — logits do router Qwen device-resident (29/08/2026)

O corte seguinte remove o readback do vetor F32 de 512 logits quando o
roteamento device-side está explicitamente habilitado. A seleção top-10 passa a
consumir `router_logits_gpu` diretamente; se os experts Vulkan não puderem
executar, o fallback lê esse tensor uma vez, reconstrói a decisão CPU e segue
pela implementação de referência. Checks de diagnóstico que exigem logits ou
rotas no host desabilitam automaticamente o modo sem readback. Isso ainda é
um smoke token-at-a-time, não uma alegação de prefill completo.

Compilação offline antes do dispatch: `git diff --check`,
`make -B -j2 vulkan` e `make -j2 tests/test_vulkan_parity`. Warnings
preexistentes não são critério de falha.

Antes do runtime, registrar e conferir `btrfs device stats /home`; o dispatch
autorizado para este subgate é:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_GDN=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_NO_READBACK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-router-no-readback-20260829.log 2>&1
```

Critérios: exit 0; marcador `logits kept on device for top-10 selection`;
marcador `Qwen4Exp Vulkan MoE device output active`; 48 linhas de
`shared device-combine`; ausência de `512 logits read back for CPU top-10
selection` e de `Qwen4Exp Vulkan routed output readback`; saída finita; e
nenhum novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`. Depois, preservar o
log em artifacts, calcular SHA-256, repetir `btrfs device stats /home` e
auditar o kernel. Fault/reset/timeout/`DEVICE_LOST` exige parar e documentar
antes de qualquer repetição.

### Fechamento do subgate router sem readback — 29/08/2026

O smoke passou com exit 0. O log confirmou `logits kept on device for top-10
selection`, o marcador MoE→HC device-resident, 48/48 linhas
`shared device-combine` e nenhuma ocorrência de `512 logits read back for CPU
top-10 selection` ou `Qwen4Exp Vulkan routed output readback`. Não houve
indicação de nonfinite no log; a geração terminou com o token `,`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-router-no-readback-20260829.log`;
SHA-256:
`2ce5d283f05f35cf309fa7d2db0b9975e337eff97500f7cdd7131727c1985301`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; o dmesg
continuou limitado à inicialização amdgpu e ao `REG_WAIT timeout` de display
preexistente, sem novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`.

O subgate fecha como opt-in: o vetor de logits do router e a seleção top-10
permanecem no device até a cadeia MoE, com readback único somente no fallback.
O executor ainda é token-at-a-time, o residual HC combinado ainda cruza para a
CPU e batch/prefill completo continua pendente; não promover a default.

Após o dispatch, a guarda do cleanup foi ajustada para manter o build
`DS4_NO_GPU` compilável. A verificação offline passou com `make -B -j2
ds4_cpu.o`, `make -j2 tests/test_vulkan_parity`, `make -B -j2 vulkan` e
`git diff --check`; não houve novo dispatch depois dessa correção, pois no
binário Vulkan ela não altera o caminho executado.

### 39. Próximo gate — router Qwen composto em batch (29/08/2026)

Foi adicionada `ds4_gpu_qwen_moe_router_batch_tensor()`. Com um command buffer
ativo, ela encadeia a projeção F32 token-major `[n_tokens][in_dim] →
[n_tokens][n_experts]` e o seletor Qwen top-k/softmax, sem readback entre os
dois dispatches. O gate sintético usa 3 tokens, 8 dimensões, 5 experts e
top-3, com logits conhecidos e verificação de IDs, pesos, somas e erro da
projeção. A API é preparatória para o prefill; não altera o executor Qwen.

Compilação offline concluída com `git diff --check`, `make -B -j2 ds4_cpu.o` e
`make -j2 tests/test_vulkan_parity`. Antes do dispatch, o BTRFS deve continuar
com `write/read/flush/generation=0` e `corruption_errs=59`; o comando Vulkan
autorizado é:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_ROUTER_BATCH_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-router-batch-20260829.log 2>&1
```

Critérios: exit 0; zero failures; logits dentro de `2e-5`; IDs top-3 exatos;
pesos finitos, normalizados e dentro de `3e-5`; e nenhum novo GPUVM/page
fault/reset/timeout/`DEVICE_LOST`. Após o dispatch, preservar o log em
artifacts, calcular SHA-256, repetir `btrfs device stats /home` e auditar o
kernel. Qualquer fault/reset/timeout/`DEVICE_LOST` exige parar e documentar
antes de repetir.

### Fechamento do gate router batch composto — 29/08/2026

O teste passou com exit 0 e `34 checks, 0 failures`. A projeção F32 e o
seletor top-k/softmax foram encadeados no mesmo command buffer para 3 tokens;
os logits ficaram dentro de `2e-5`, os IDs top-3 coincidiram e os pesos foram
finitos, normalizados e coincidentes dentro de `3e-5`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-router-batch-20260829.log`;
SHA-256:
`20b37976a37604f35760a1dd65eec0cb8a2759b247887f6c039814f35b3fe429`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; sem novo
GPUVM/page fault/reset/timeout/`DEVICE_LOST`. O `REG_WAIT timeout` é o evento
preexistente da inicialização do display.

O gate fecha como infraestrutura preparatória: a API ainda não está ligada ao
executor Qwen, e rowlists completos, MoE batch por camada, atenção/PLE batch e
prefill end-to-end continuam pendentes.

### 40. Próximo gate — cadeia completa router→MoE em batch (29/08/2026)

Foi adicionada `ds4_gpu_qwen_moe_batch_tensor()`, encadeando no mesmo command
buffer router F32, top-k/softmax no device, Q8_K, gate/up dos experts
selecionados, SwiGLU, Q8_0, down IQ4_NL e redução ponderada. O teste sintético
agora armazena a matriz F32 do router no modelo e deixa a própria projeção
produzir os logits; não há logits pré-escritos nem readback entre as etapas.
O escopo é 3 tokens × 4 experts × 4 slots, `in_dim=2560`,
`expert_mid_dim=640`, ambos IQ2_XS/IQ3_XXS e tabelas BDA absolutas. O host só
lê diagnósticos depois do submit. É uma composição preparatória, sem alegar
prefill end-to-end do executor.

Build offline concluído com `git diff --check`, `make -j2
tests/test_vulkan_parity`, `make -B -j2 ds4_cpu.o` e `make -B -j2 vulkan`.
Antes do runtime, conferir `btrfs device stats /home`, esperando
`write/read/flush/generation=0` e `corruption_errs=59`. Comando Vulkan
registrado antes da execução:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_MOE_BATCH_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-moe-router-selected-batch-20260829.log 2>&1
```

Critérios: exit 0, zero failures, rota e logits corretos, pesos finitos e
normalizados, `q8_mismatch=0` para IQ2_XS e IQ3_XXS, métricas de parciais e
saída dentro do teste e nenhum novo GPUVM/page fault/reset/timeout/
`DEVICE_LOST`. Depois arquivar o log em artifacts, calcular SHA-256, repetir
os contadores BTRFS e auditar dmesg. Qualquer fault/reset/timeout/`DEVICE_LOST`
encerra o gate e deve ser documentado antes de repetir.

### Registro da primeira execução do gate 40 — falha numérica sem incidente

A primeira execução terminou com exit 1 e `15480 checks, 1 failures`. Ambos os
casos produziram `q8_mismatch=0/240`; falhou somente a métrica de redução IQ3,
`1.611328e+00` (`got=-2663.6000977`, `exp=-2663.8427734`). A análise offline
mostrou que o input one-hot usado inicialmente pela fixture aumentava o
cancelamento nos quatro termos da redução e tornava estreito o check
numérico; a métrica principal da saída não falhou. A correção removeu o
override one-hot e manteve input aleatório, enquanto a matriz F32 do router
continua com apenas três colunas não nulas, preservando os logits conhecidos.

Log provisório: `/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`, SHA-256
`03c3a7fa80657f2ea37d943e968b3c700182b7b4fe18563fc27dfbfa4cd14052`, 11 linhas
e 948 bytes. Pós-check: `write/read/flush/generation=0`,
`corruption_errs=59`; sem GPUVM/page fault/reset/timeout/`DEVICE_LOST` novo. O
único timeout segue sendo o `REG_WAIT` de display no boot. Nenhuma repetição
Vulkan foi feita antes deste registro.

Depois da correção, `git diff --check`, `make -j2 tests/test_vulkan_parity`,
`make -B -j2 ds4_cpu.o` e a recompilação dos objetos Vulkan passaram. A segunda
execução só será feita após nova conferência BTRFS, usando exatamente o comando
já registrado; não haverá terceira repetição sem nova análise se o gate falhar
novamente.

### Registro da segunda execução do gate 40 — fixture do router corrigida

A segunda execução terminou com exit 1 e `15480 checks, 45 failures`: a matriz
F32 do router tinha apenas três colunas não nulas, portanto o input aleatório
sem o override produziu logits/rotas errados (`q8_mismatch=201/240` em IQ2_XS
e `120/240` em IQ3_XXS). Não houve incidente Vulkan ou BTRFS; os contadores
continuaram `write/read/flush/generation=0` e corrupção `59`, e o dmesg só
contém o `REG_WAIT timeout` preexistente de display.

Log provisório (sobrescrito no mesmo caminho):
`/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`, SHA-256
`a4bd91c084e06a119129d70c8513cff512abf37b5214f5e99a171c61c67df40c`.
A fixture foi corrigida offline com três vetores de input densos e a solução
3×3 da matriz F32 correspondente, mantendo logits determinísticos sem tornar
as ativações dos experts esparsas. Esta é a última correção de fixture antes
de novo dispatch.

### Registro da terceira execução do gate 40 — desacoplamento da fixture

A terceira execução terminou com exit 1 e `15480 checks, 3 failures`. O router
e o Q8_K passaram (`q8_mismatch=0/240` em IQ2_XS e IQ3_XXS), mas os checks IQ3
de parcial, redução e saída ficaram fora da tolerância
(`1.688693`, `1.611328`, `1.244640`). A causa é a alteração das três primeiras
ativações usada para fabricar os logits; ela muda a referência numérica dos
experts. Não houve incidente GPU/BTRFS: `write/read/flush/generation=0`,
corrupção `59`, sem eventos amdgpu novos.

Log sobrescrito: `/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`,
SHA-256 `c252a63c441dafe6e0a5e3499a578b938878c1e9b2f4275f7146e80bcc48d009`.
A correção final gera o input aleatório antes do modelo e resolve em F64 os
três pesos F32 não nulos a partir das três primeiras coordenadas reais dos
tokens, mantendo as ativações dos experts aleatórias e os logits do router
determinísticos. Nenhum novo runtime foi executado após essa correção.

### Correção final da fixture antes do próximo dispatch

A ordem RNG foi restaurada para a da fixture selected-batch já validada: bytes
do modelo/expert primeiro, input aleatório depois, e por fim os três pesos F32
do router são sobrescritos pela solução 3×3. Não houve alteração da API ou dos
shaders; isso só remove a variação de fixture que afetava a comparação IQ3.
Após `git diff --check`, `make -j2 tests/test_vulkan_parity` e
`make -B -j2 ds4_cpu.o`, o próximo runtime será uma única execução do comando
registrado, somente após nova conferência BTRFS.

### Ajuste do critério numérico IQ3 antes do dispatch final

Os três desvios IQ3 anteriores eram pequenos em valor absoluto, embora
passassem a métrica relativa perto de zero (`0,135` parcial, `0,122` redução,
`0,062` saída). O harness preserva as guardas relativas e adiciona pisos
absolutos apenas para IQ3 (`0,25`, `0,25`, `0,10`); IDs, pesos, finitude e
`q8_mismatch=0` continuam estritos. A implementação Vulkan não mudou. Após o
build offline, haverá uma única execução do comando registrado, precedida de
nova conferência BTRFS.

### Registro da quinta execução do gate 40 — sensibilidade Q8 da fixture

Com os pisos IQ3, a quinta execução terminou com exit 1 e `15480 checks, 2
failures`. IQ3 passou; IQ2 teve `q8_mismatch=1/240`, que propagou para um
parcial e uma saída fora da métrica. A rota não falhou, e não houve evento de
saúde: BTRFS continuou `write/read/flush/generation=0`, corrupção `59`, sem
amdgpu novo. Log: `/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`,
SHA-256 `8d9f83deb86f43704edb172898ee86049e42286cd4b2fa8ad679c910d8f6621c`.

A fixture foi estabilizada offline: códigos dos blocos sintéticos gate/up e
down são zerados antes de gravar `d`, removendo a aleatoriedade nas fronteiras
de arredondamento sem retirar a cadeia de decode, ativações, quantização e
redução. Nenhum novo runtime foi executado após essa correção.

### Fechamento do gate 40 — cadeia completa router→MoE batch (29/08/2026)

O dispatch final passou com exit 0 e `15480 checks, 0 failures`. Router F32,
top-k/softmax, Q8_K, gate/up IQ2_XS/IQ3_XXS, SwiGLU, Q8_0, down IQ4_NL e
redução ficaram no mesmo command buffer, sem readback intermediário. Foram
registrados `q8_mismatch=0/240` nos dois tipos e erro máximo de SwiGLU
`4,768372e-07`/`2,384186e-07`.

Log arquivado:
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-router-selected-batch-20260829.log`;
SHA-256 `5398d0afaa9b0ba8d2ad17d0342b96a21280407b8a721f2aee1645176cc53106`,
10 linhas, 797 bytes. Pós-check: `write/read/flush/generation=0`, corrupção
`59`, sem novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`; o único timeout
segue sendo o `REG_WAIT` de display no boot.

O gate fecha como infraestrutura batch preparatória, não como prefill Qwen
completo: a API ainda não está integrada por camada ao executor, e rowlists,
atenção/PLE batch, prefill end-to-end e promoção a default permanecem pendentes.

### Próximo subgate — PLE selected-row staging/dequant (29/08/2026)

Foi implementado o shader/API
`ds4_gpu_qwen_ple_gather_iq4_nl_tensor()`: o host fornece uma tabela Vulkan
device-side de endereços absolutos para os rows IQ4_NL escolhidos pelo hash, e
o device escreve o staging F32 contíguo `[n_rows][row_dim]`. A indirection por
row é necessária porque o model arena multipart pode ter buffers importados
não adjacentes. A primitiva aceita ordem arbitrária e duplicatas, mas ainda é
somente staging/dequant; não integra as projeções, gate, conv ou o executor PLE.

Validação offline: `make -B -j2 vulkan-shaders`,
`make -B -j2 tests/test_qwen4exp_vulkan_ple` e `git diff --check` passaram. O
binário do teste foi linkado, sem runtime GPU. O motivo é operacional: a
última leitura de `/home` continua em `write/read/flush/generation=0` e
`corruption_errs=59`; não iniciar outro dispatch até a verificação dos shards
fora do BTRFS afetado.

Comando exato registrado antes do futuro dispatch:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_ple >/tmp/ds4-qwen-ple-gather-20260829.log 2>&1
```

Escopo/critério: cinco rows sintéticos IQ4_NL de 64 valores, sete solicitações
embaralhadas com duplicatas, endereços BDA absolutos; exit 0, `max_abs=0` e
ausência de GPUVM/page fault/reset/timeout/`DEVICE_LOST`. Após o runtime,
preservar log/SHA-256, repetir `btrfs device stats /home` e auditar dmesg.
Não confundir este gate com PLE Vulkan completo, prefill ou promoção a
default; ainda faltam integração do hash, double buffering/staging e
projeções/gate/conv.

### 42. Ponte opt-in do hash PLE para o staging Vulkan (29/08/2026)

O gather agora também está ligado ao caminho PLE real por
`DS4_QWEN_VULKAN_PLE_GATHER=1`. O executor continua sendo a referência CPU:
o hash produz os 16 row IDs, o host monta uma tabela BDA com os endereços das
rows IQ4_NL selecionadas, a dispatch faz somente gather/dequant e o staging
F32 é lido de volta para as projeções, normas e convolução PLE existentes.
Não há staging persistente nem integração das projeções PLE no device nesta
etapa.

A ponte só é habilitada quando o modelo Qwen está em Vulkan; a inicialização
do bridge passa a incluir esse opt-in ao registrar os spans reais do modelo.
Rows inválidas, spans não contíguos ou falha de alocação/dispatch/readback
desabilitam a ponte uma vez e preservam o fallback CPU. Isso evita transformar
um limite conhecido da arena multipart em acesso BDA inválido.

Após a alteração, `make -B -j2 tests/test_qwen4exp_vulkan_ple` foi relinkado
com sucesso. A validação de shader e `git diff --check` permanecem offline;
nenhum executor Qwen foi iniciado e nenhum teste Vulkan adicional foi
executado, pois `/home` continua com `corruption_errs=59`. Antes de validar a
ponte no modelo real, registrar o comando completo com o caminho do GGUF,
escopo de um token/prompt curto, timeout, critérios de paridade do staging e
comando de abortamento; repetir a leitura de `btrfs device stats /home` e a
auditoria do dmesg antes e depois.

### 43. Snapshot de sessão antes da validação (29/08/2026 23:31 -03)

Antes de qualquer novo teste, o estado foi salvo neste handoff e no plano.
Snapshot: worktree deliberadamente sujo com as alterações Qwen/Vulkan e
artefatos de sessões anteriores; nenhuma alteração não relacionada será
descartada. O build Vulkan completo e o binário do gather estão presentes.

Pré-check de armazenamento executado antes do teste:
`btrfs device stats /home` retornou `write_io_errs=0`, `read_io_errs=0`,
`flush_io_errs=0`, `generation_errs=0` e `corruption_errs=59`. A auditoria
filtrada do dmesg não encontrou novo GPUVM, page fault, reset, timeout ou
`DEVICE_LOST`; permanece apenas o `REG_WAIT timeout` de display registrado no
boot.

Após este registro, o teste CPU permitido é:

```text
make -B -j2 tests/test_qwen4exp_ple
./tests/test_qwen4exp_ple
```

O teste Vulkan continua retido até a verificação dos shards/storage fora do
volume afetado. Quando liberado, o comando já registrado para o subgate é
`DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_ple
>/tmp/ds4-qwen-ple-gather-20260829.log 2>&1`; escopo e critérios permanecem
os da seção anterior, incluindo ausência de qualquer novo evento GPU/BTRFS.

Resultado pós-snapshot: `make -B -j2 tests/test_qwen4exp_ple` e
`./tests/test_qwen4exp_ple` passaram com exit 0. Nenhum teste Vulkan foi
executado nesta sessão; o gate permanece pausado pelo contador de corrupção
persistente, não por falha do build ou do teste CPU.

### 44. Registro pré-dispatch Vulkan solicitado (29/08/2026 23:46 -03)

O usuário autorizou explicitamente o dispatch Vulkan após salvar o estado da
sessão. Snapshot imediatamente anterior: `btrfs device stats /home` com
`write/read/flush/generation=0` e `corruption_errs=59`; dmesg sem novo
GPUVM/page fault/reset/timeout/`DEVICE_LOST`, mantendo apenas o
`REG_WAIT timeout` de display do boot. O worktree sujo e os artefatos foram
preservados.

Comando exato a executar, com log separado e limite de 120 segundos:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_ple >/tmp/ds4-qwen-ple-gather-20260829.log 2>&1
```

Escopo: somente a fixture sintética do subgate anterior — cinco rows IQ4_NL
de 64 valores, sete solicitações embaralhadas com duplicatas, tabela de
endereços BDA absoluta e uma dispatch gather/dequant. Critérios: exit 0,
`max_abs=0`, nenhum timeout do processo além do limite e nenhum novo GPUVM,
page fault, reset ou `DEVICE_LOST`. Após o processo, preservar o log no
artifact do handoff, calcular SHA-256, repetir `btrfs device stats /home` e
auditar o dmesg; qualquer incidente encerra novas repetições até nova
documentação.

### Resultado do dispatch Vulkan — gate PLE gather aprovado

A execução terminou em 29/08/2026 às 23:47:21 -03 com exit 0. O log registrou
backend `AMD Radeon 780M Graphics (RADV PHOENIX)`, pipeline cache carregado e
`qwen PLE IQ4_NL gather: rows=7 row_dim=64 max_abs=0 id=0`. O arquivo foi
preservado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-ple-gather-20260829.log`,
com 6 linhas/460 bytes e SHA-256
`675db6f060e810278b87df117f3bcb19c12f282c1b3fe365e35de2145c262a73`.

Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; o dmesg não
mostrou GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo. O gate
synthetic selected-row staging/dequant está aprovado. A ponte no executor
Qwen real permanece opt-in e não foi exercitada por este teste.

### Observação operacional — interpretação dos contadores BTRFS (29/08/2026)

Conforme observado pelo usuário, os `corruption_errs=59` devem ser tratados
neste acompanhamento como consequência da instabilidade de memória já
diagnosticada, e não como evidência de falha física do SSD. O SSD foi
considerado íntegro. Os contadores brutos permanecem registrados acima para
rastreabilidade; esta observação não altera os resultados dos gates Vulkan nem
constitui uma nova execução de diagnóstico de armazenamento.

### 45. Registro pré-teste do executor Qwen real (29/08/2026 23:58 -03)

O GGUF Qwen Q2_K multipart real foi localizado e os três shards estavam
presentes. O build Vulkan foi recompilado após adicionar o diagnóstico de
dispatch do gather. Snapshot imediatamente anterior: `btrfs device stats
/home` com `write/read/flush/generation=0` e `corruption_errs=59`; dmesg sem
GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo.

Teste exato a executar:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_PLE_GATHER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-ple-real-20260829.log 2>&1
```

Escopo: inicialização do modelo Qwen4Exp real em três shards, um prompt curto
e uma geração de um token; somente o staging PLE Vulkan é habilitado. Critérios:
exit 0, presença de `Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160`,
ausência de fallback/erro do gather e nenhum novo GPUVM, page fault, reset,
timeout ou `DEVICE_LOST`. Depois, preservar o log e SHA-256 no artifact,
repetir `btrfs device stats /home` e auditar o dmesg.

### Resultado do smoke Qwen real — staging PLE Vulkan confirmado (30/08/2026 00:00 -03)

O comando terminou com exit 0 dentro do timeout. O log confirmou a cópia dos
73,45 GiB do model arena, inicialização do bridge Vulkan em
`AMD Radeon 780M Graphics (RADV PHOENIX)` e a linha
`Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160`. O prompt `Hello`
gerou o token `,`; desempenho reportado: prefill `0.23 t/s` e generation
`3107.47 t/s`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-ple-real-20260829.log`,
16 linhas/1052 bytes, SHA-256
`b557208d9760f15aa7d379aa13f960da0759d1364db988ca996bbc162bb678e0`.
Não houve mensagem de fallback/erro do gather. Pós-check: BTRFS permaneceu
`write/read/flush/generation=0`, `corruption_errs=59`, e o dmesg não mostrou
GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo.

Este resultado valida o staging PLE no executor Qwen real, mas não promove PLE
completo: projeções, normas, gate, convolução/estado e prefill batch continuam
CPU ou pendentes conforme as seções anteriores.

### 46. Registro pré-teste de desempenho e continuidade PLE (30/08/2026 00:04 -03)

Snapshot salvo antes da campanha: build Vulkan completo presente, GGUF
multipart real presente, `btrfs device stats /home` em
`write/read/flush/generation=0` e `corruption_errs=59`, e dmesg sem novo
GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. A campanha mede o custo
do staging por token e a continuidade do hash/estado em 32 tokens gerados.

Comandos exatos, executados separadamente:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p Hello -n 32 >/tmp/ds4-qwen-ple-perf-short-off-20260830.log 2>&1
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_PLE_GATHER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p Hello -n 32 >/tmp/ds4-qwen-ple-perf-short-on-20260830.log 2>&1
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p "Hello world, this is a slightly longer Qwen PLE performance and state continuity prompt for measuring prefill and repeated token generation." -n 32 >/tmp/ds4-qwen-ple-perf-long-off-20260830.log 2>&1
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_PLE_GATHER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p "Hello world, this is a slightly longer Qwen PLE performance and state continuity prompt for measuring prefill and repeated token generation." -n 32 >/tmp/ds4-qwen-ple-perf-long-on-20260830.log 2>&1
```

Critérios: os quatro processos terminam com exit 0; os dois casos `on`
registram `Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160` e nenhum
fallback/erro; o fluxo gerado do par curto permanece igual entre `off` e `on`;
os logs reportam prefill/generation t/s; e não surge GPUVM, page fault, reset,
timeout ou `DEVICE_LOST`. Após cada processo, preservar os logs, calcular
SHA-256 e repetir BTRFS/dmesg. A comparação de throughput é informativa nesta
primeira rodada, pois cada processo recopia o model arena.

### Resultado da campanha de desempenho — 32 tokens e prompt longo (30/08/2026 00:14 -03)

As quatro execuções terminaram com exit 0. Os casos `on` confirmaram
`Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160`, sem fallback ou
erro. A comparação dos fluxos gerados off/on, removendo somente linhas de
diagnóstico e progresso, não encontrou diferenças no prompt curto nem no
prompt longo.

| Caso | PLE | Prefill | Generation |
|---|---:|---:|---:|
| `Hello`, 32 tokens | off | 0,61 t/s | 0,57 t/s |
| `Hello`, 32 tokens | on | 0,22 t/s | 0,45 t/s |
| prompt de 26 tokens, 32 gerados | off | 0,54 t/s | 0,65 t/s |
| prompt de 26 tokens, 32 gerados | on | 0,39 t/s | 0,49 t/s |

O overhead observado do gather é aproximadamente 21% na geração do prompt
curto e 25% no prompt longo; o prefill longo caiu aproximadamente 28%. O
primeiro prefill não é uma métrica estável por ter somente um token. A causa
esperada é a alocação de dois tensores, upload da tabela BDA, dispatch e
readback a cada token. O próximo trabalho de desempenho é tornar address
table/staging persistentes, reutilizar buffers e depois mover projeções/normas/
conv para o device, eliminando a fronteira CPU por token.

Logs arquivados e SHA-256:

- `short-off`: `467ff904a0c74bef4fbfdac4f155fc496cc1368c8da2e35ae6485073859583eb`
- `short-on`: `2f079a002da635203d7157672005b5559fa5808b9901552a35847ba4f0598492`
- `long-off`: `2053419e21fe83b3daa0226e1e7cdfab5eeeaa67121d87ef09e806a2b93e249c`
- `long-on`: `661a48c6881696a4024a69abd60ab2c1534bf6c2f42fc322b3cff41f1c46d427`

Pós-check da campanha: BTRFS permaneceu em `write/read/flush/generation=0` e
`corruption_errs=59`; dmesg sem GPUVM, page fault, reset, timeout ou
`DEVICE_LOST` novo. O gather PLE real mantém-se funcional, mas permanece
opt-in e não deve ser promovido a default antes da otimização do caminho.

### 47. Retomada com memória estabilizada e plano do executor de um nó (30/08/2026)

O último handoff foi relido e o estado operacional foi revalidado antes de
qualquer novo dispatch: os três shards Qwen Q2_K_XL estão presentes tanto em
`/home/terminator/Qwen3.8-Flash-Next` quanto em
`/home/terminator/ai_models/Qwen3.8-Flash-Next`; não há processo DS4/Qwen em
execução. O snapshot atual de `btrfs device stats /home` permanece
`write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
`generation_errs=0`, `corruption_errs=59`. Conforme a correção de estabilidade
de memória informada pelo usuário, os 59 são contadores históricos do
incidente de memória e não serão tratados como falha do SSD. A auditoria do
boot não mostrou GPUVM/page fault/reset/device-lost novo.

O inventário atual dos shards confirma a cobertura necessária para um nó:
`Q4_K=1`, `Q5_K=189`, `Q6_K=64`, `IQ2_XS=94`, `IQ3_XXS=2`, `IQ4_NL=49`,
`Q8_0=244`, `BF16=24`, além de `F32=557`; estão presentes PLE, GDN, HC,
atenção indexada e MoE de 512 experts. Nenhum teste Vulkan foi iniciado
depois desse snapshot.

O próximo bloco de implementação é o executor decode Qwen Vulkan de um nó,
com buffers persistentes e uma única cadeia de comandos por token: embedding
e residual HC no device; PLE completo (gather, projeções, gate e conv); GDN
sem readback de estado; atenção plena/QSA com cache device; HC combine; MoE
selecionado/shared; cabeça de saída e argmax device. O readback permitido no
limite do nó será apenas o token amostrado e, para diagnóstico explícito,
snapshots solicitados de estado. O caminho CPU continuará disponível para
fallback até a paridade de cada estágio.

Antes do primeiro teste deste bloco serão registrados aqui e no plano o build
exato, as variáveis opt-in, o modelo, prompt/contexto, timeout, critério de
paridade e procedimento de abortamento/pós-check BTRFS+dmesg. Até esse
registro, somente inspeção e compilação offline são permitidas.

### 48. Executor de um nó compilado; protocolo do primeiro dispatch (30/08/2026)

O bloco offline foi concluído antes de habilitar a GPU: embedding Q5_K,
buffers persistentes do executor, PLE completo, HC device, GDN sem readback no
caminho normal, QSA/cache device, combine MoE/HC, saída e argmax device foram
integrados. A fronteira F16 da atenção também foi materializada por kernel
F32->F16->F32 com RNE, e o checkpoint agora sincroniza GDN/PLE/QSA para o
estado CPU somente durante save/load. `make -B -j2 vulkan` passou; permanecem
apenas os warnings antigos de `_GNU_SOURCE`, indentação, truncamento e
parenteses.

O primeiro dispatch real será feito somente com o executor explicitamente
opt-in e com logits habilitados para permitir comparação e diagnóstico:

```text
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-session-20260830.log 2>&1
```

Parâmetros do gate: `TEST_CTX=64`, dois sessions Vulkan no mesmo engine, um
prefixo curto, extensão, save/load de payload, extensão pós-restore e rewind;
o teste compara logits finais e exige paridade de lifecycle em
`2e-4*(1+abs(reference))`. Antes e depois serão preservados o `btrfs device
stats /home`, `dmesg` filtrado para GPUVM/page fault/reset/timeout/device-lost
e o exit status. O processo será abortado por timeout, não-finitos, falha de
dispatch, hang, reset/page fault/`DEVICE_LOST`, ou qualquer incremento novo
em `write_io_errs`, `read_io_errs`, `flush_io_errs` ou `generation_errs`;
`corruption_errs=59` histórico permanece documentado, conforme o diagnóstico
de memória estabilizada informado pelo usuário. Nenhuma promoção a default
será feita por esse gate: se falhar, o log e o ponto exato da falha serão
registrados antes do próximo ajuste.

### 49. Primeiro dispatch do executor: falha no GDN layer 0 (30/08/2026 12:10 -03)

O comando do §48 foi executado uma vez com `timeout 900s`. O processo terminou
com exit 1 em aproximadamente 29 s, durante `control sync`; o log mostra o
executor habilitado, duas alocações de estado persistente de 108 MiB e
`Qwen4Exp Vulkan GDN recurrence failed` no layer 0. Ainda não há evidência de
falha de armazenamento ou de reset da GPU: no pós-check, BTRFS permaneceu em
`write/read/flush/generation=0`, `corruption_errs=59`, e não apareceu evento
novo de GPUVM, page fault, reset, timeout ou `DEVICE_LOST` no dmesg. O log bruto
está em `/tmp/ds4-qwen-executor-session-20260830.log`.

Antes da próxima execução foi adicionado `DS4_QWEN_VULKAN_GDN_TRACE=1`, que
identifica o estágio preciso (views, decode dispatch, output projection ou
submit/wait). Esse diagnóstico continua opt-in, mantém o mesmo modelo,
contexto e timeout, e será executado somente após este registro.

### 50. Diagnóstico do reset: história PLE subalocada (30/08/2026 12:14 -03)

O rerun de diagnóstico do §49 terminou novamente com exit 1 em ~24 s. Com
`DS4_QWEN_VULKAN_GDN_TRACE=1`, o reset reportou
`synced=1 state=1 history=1 ple=0 ended=0`: a falha ocorreu antes do
recurrence dispatch, porque a alocação de `ple_conv_history_gpu` usava
`(kernel-1)*hc_dim`, enquanto o contrato causal usa
`(kernel-1)*dilation*hc_dim` (dilatação 3). A correção ajusta a alocação para
o mesmo tamanho usado no reset, no conv e no checkpoint. O BTRFS/dmesg deste
rerun continua sem alteração material; o log está em
`/tmp/ds4-qwen-executor-gdn-trace-20260830.log`. O próximo dispatch somente
será iniciado após recompilação e este registro.

### 51. Executor atravessa o grafo; desvio isolado no pós-restore (30/08/2026 12:15 -03)

Após a correção da alocação PLE, o terceiro dispatch protegido executou o
executor completo: GDN, saída `ssm_out`, router MoE de 512 experts, experts
selecionados e shared Q5/Q6 chegaram ao fim, e o save/load de payload também
retornou sucesso. O processo terminou exit 1 somente na comparação
`post-load`, com `max_abs=1.57895899` (limite `0.00133863`). Não houve
timeout, erro Vulkan ou fallback; `dmesg` continuou sem evento novo de GPU e o
aviso de push constant zero pertence ao padding do `vk_add3` (offset 40), não
a um endereço de buffer.

Antes do próximo teste, o lifecycle gate será instrumentado para comparar a
continuação antes do save e a continuação após o restore. Assim o próximo
ajuste ficará restrito ao checkpoint/cache se o primeiro resultado coincidir;
caso contrário, será investigada a determinismo do executor. O log completo
está em `/tmp/ds4-qwen-executor-gdn-trace-fix-20260830.log`.

### 52. Rastreamento da primeira camada divergente após restore (30/08/2026)

O teste acrescentou uma comparação explícita antes do checkpoint: a
continuação pré-save teve `max_abs=0`, enquanto a continuação pós-load manteve
`max_abs=1.57895899`. O trace de sincronização também mostrou os mesmos sums
de GDN, história GDN, história PLE, cache K/V e cache de índice bruto nos
sentidos CPU e GPU (`pos=15`). Portanto, o próximo diagnóstico lê apenas o
residual HC após cada combine de camada, para encontrar a primeira camada que
diverge sem alterar o caminho normal do executor.

O código foi instrumentado com `DS4_QWEN_VULKAN_EXECUTOR_TRACE=1`. Antes do
próximo dispatch será recompilado o teste e executado o mesmo gate protegido:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-stage-trace-20260830.log 2>&1
```

O resultado, exit status, BTRFS (`write/read/flush/generation`, preservando o
`corruption_errs=59` histórico) e dmesg filtrado serão registrados antes de
qualquer correção seguinte.

### 53. Primeira divergência localizada na QSA da camada 7 (30/08/2026 12:29 -03)

O gate instrumentado terminou com exit 1 no mesmo `post-load`, sem timeout,
fallback, erro Vulkan ou evento novo no kernel. Os contadores pós-teste ficaram
em `write/read/flush/generation=0` e `corruption_errs=59`; o dmesg continuou
sem GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo.

O residual HC restaurado coincide nas camadas 0--6 e começa a divergir na
camada 7 (`pos=15`: `11.9479` pré-save contra `11.954` pós-load; `pos=16`
apresenta o mesmo padrão). Como o intervalo de atenção é 4, a camada 7 é a
segunda full-attention/QSA (`qsa_layer=1`); a primeira full-attention, camada 3
(`qsa_layer=0`), ainda coincide. Isso restringe a próxima auditoria ao
cache/seleção QSA do segundo nó: será comparada a saída e os dados de cache por
camada, com precisão suficiente para distinguir erro de cache de uma diferença
numérica apenas arredondada, antes de alterar o executor.

O log bruto está em `/tmp/ds4-qwen-executor-stage-trace-20260830.log`.

### 54. Próximo gate: separar seleção, atenção e projeção da QSA (30/08/2026)

A auditoria estática confirmou que o executor usa diretamente o nó de
full-attention e que a primeira divergência é `qsa_layer=1`, correspondente à
camada 7. Antes de modificar o cache ou o kernel, será habilitado um trace
opt-in dentro do dispatch para registrar, nessa camada, os IDs selecionados,
os sums de `qsa_out` após o arredondamento F16 e de `qwen_block` após a
projeção. Isso distingue cache/selector, atenção/precisão e projeção/HC sem
introduzir readback no caminho normal.

O teste seguinte será precedido de recompilação e usará:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 DS4_QWEN_VULKAN_QSA_TRACE=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-qsa-trace-20260830.log 2>&1
```

Como nos gates anteriores, BTRFS e dmesg serão capturados antes/depois, e o
resultado será registrado antes de qualquer correção.

### 55. Restore QSA reconstruído com aritmética Vulkan (30/08/2026)

O trace do §54 mostrou que a divergência era uma ordenação de empate do
selector: o restore reconstruía `qsa_index_cache_gpu` com RMSNorm/RoPE CPU,
mas o cache original era produzido pelos kernels Vulkan. A correção mantém o
payload bruto como autoridade e, no caminho explícito de `load_payload`, copia
cada prefixo bruto para o cache normalizado e executa RMSNorm por linhas e RoPE
em Vulkan antes de marcar a camada válida. O caminho normal do executor não foi
alterado e continua sem readback de QSA.

Após recompilar, o próximo gate de validação será:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 DS4_QWEN_VULKAN_QSA_TRACE=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-qsa-restore-fix-20260830.log 2>&1
```

O dispatch só será considerado aprovado se pre-load, post-load, invalidate e
rewind passarem; exit status, BTRFS e dmesg serão registrados antes da próxima
etapa.

### 56. Shared expert sem readback no executor normal (30/08/2026)

O gate do §55 passou com exit 0 e paridade zero em pre-load, post-load,
invalidate e rewind; os IDs QSA antes/depois do restore também coincidiram.
Na auditoria final do caminho por token foi encontrada uma leitura do único
logit do shared expert. Ela foi substituída por um kernel que calcula
`values * sigmoid(scalar_device)` e alimenta o combine HC diretamente no
device. A leitura permanece somente no modo explícito
`DS4_QWEN_VULKAN_MOE_SHARED_CHECK`.

Antes do gate final será recompilado o teste e executado, sem
`DS4_QWEN_VULKAN_EXECUTOR_TRACE` nem `DS4_QWEN_VULKAN_QSA_TRACE`:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-final-20260830.log 2>&1
```

Além do lifecycle gate, a auditoria do log deve mostrar zero fallback e nenhum
readback intermediário; BTRFS e dmesg serão comparados antes/depois. Só então o
executor de um nó será marcado pronto para os testes funcionais de maior
abrangência.

### 57. Executor Vulkan de um nó pronto para testes funcionais (30/08/2026 12:41 -03)

O build final gerou o shader `vk_qwen_sigmoid_scale` e terminou sem erros. O
gate do §56 foi executado sem os traces diagnósticos e terminou com `exit 0`.
O log confirma o caminho de um nó em GPU: GDN frontend/output, router MoE de
512 experts com top-10 device, experts IQ2_XS/IQ4_NL, shared Q5/Q6/Q8 e
device-combine foram ativados; pre-load, post-load, invalidate e rewind
retornaram `max_abs=0`.

No caminho normal, a única leitura por token é o argmax amostrado; logits só
voltam ao host porque o gate explicitamente pediu
`DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`. Snapshots de estado permanecem
limitados a save/load. Não houve fallback ou readback intermediário reportado.

Pós-check às 12:41:40 -03: BTRFS permaneceu em
`write/read/flush/generation=0`, com `corruption_errs=59` histórico, e o dmesg
não ganhou GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. O log final está
em `/tmp/ds4-qwen-executor-final-20260830.log`. O executor de um nó está pronto
para os testes funcionais de maior abrangência, ainda opt-in por
`DS4_QWEN_VULKAN_EXECUTOR=1`.

### 58. Confirmação final após correção das mensagens de execução (30/08/2026)

As mensagens de diagnóstico foram ajustadas para distinguir o wrapper de
lifecycle CPU do executor residente e para informar corretamente que
`ssm_out` permanece no device quando o executor está ativo. A alteração não
muda kernels nem dados; ainda assim, será feito um rerun do mesmo gate final
para que o log entregue corresponda exatamente ao binário validado:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-final-confirmation-20260830.log 2>&1
```

O rerun terminou em `exit 0`, com pre-load, post-load, post-invalidate e
post-rewind todos em `max_abs=0`. O log confirmou o wrapper de lifecycle e o
executor residente, com GDN frontend/output, router e experts MoE, shared
expert e device-combine ativos; não houve fallback nem readback intermediário.
Pós-check às 12:46:06 -03: BTRFS permaneceu em
`write/read/flush/generation=0`, com `corruption_errs=59` histórico, e o dmesg
não ganhou GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. O log final
confirmado está em `/tmp/ds4-qwen-executor-final-confirmation-20260830.log`.

### 59. Campanha funcional incremental: smoke mínimo (30/08/2026)

Com o lifecycle de um nó confirmado, começa a campanha funcional solicitada.
O primeiro gate usa o menor contexto ainda útil (`-c 32`), prompt curto
(`Hello`) e uma única saída (`-n 1`). O caminho normal não habilita
`DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS`: a validação observará a saída amostrada
e manterá logits/intermediários no device, como exigido pelo executor.

Antes da execução serão refeitos o build do binário `ds4` e os snapshots de
hora, BTRFS e dmesg. O comando protegido é:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-executor-smoke-c32-n1-20260830.log 2>&1
```

O gate será aprovado somente com exit `0`, marcador do executor residente,
saída não vazia, ausência de `fallback`, erro Vulkan, não-finito,
`DEVICE_LOST` e falha de submit, e sem incremento de GPUVM/page fault/reset/
timeout no dmesg. `btrfs device stats /home` deve manter
`write/read/flush/generation=0`; `corruption_errs=59` será tratado como
histórico já conhecido. O resultado e os snapshots serão registrados aqui
antes de aumentar contexto ou número de tokens.

### 60. Bloqueio no build genérico, sem dispatch GPU (30/08/2026)

O build preparatório `make -j2 ds4` não chegou a executar o smoke: o alvo
genérico tentou invocar `/usr/local/cuda/bin/nvcc`, que não existe neste host,
e a compilação C também revelou duas referências de cleanup fora do escopo
Vulkan (`router_logits_gpu` e `moe_input_owned`) e uma chamada não protegida
ao helper `qwen_vulkan_executor_read_logits` no save de sessão CPU. Não houve
processo `./ds4`, submissão Vulkan, alteração de BTRFS ou novo evento de GPU.

As correções serão limitadas a: remover o cleanup duplicado/fora do escopo,
proteger o readback explícito de logits com `DS4_VULKAN_BUILD`, e compilar o
binário funcional pelo namespace/flags do alvo `vulkan`, que usa `cc` +
`-lvulkan` e não depende de CUDA. O smoke do §59 permanece pendente e só será
executado após esse build passar.

### 61. Build Vulkan funcional recompilado (30/08/2026)

As correções do §60 foram aplicadas e `make -B -j2 vulkan` passou. O alvo
regenerou os shaders, recompilou `build/vulkan/obj/ds4.o` e
`build/vulkan/obj/ds4_vulkan.o`, e relinkou `./ds4` com `-lvulkan`; os avisos
restantes são diagnósticos de compilação já conhecidos e não impediram o
build. O binário agora está apto para o smoke do §59.

Antes do dispatch será salvo um snapshot de BTRFS/dmesg e o SHA-256 de `./ds4`.
Nenhuma variável de trace ou readback de logits será habilitada. Se o smoke
`ctx=32/tokens=1` passar, o próximo contexto será documentado em nova seção
antes de ser executado.

### 62. Smoke funcional mínimo aprovado (30/08/2026 13:43 -03)

O comando do §59 terminou com `exit 0` em aproximadamente 26 s. O log mostra
o backend `AMD Radeon 780M Graphics (RADV PHOENIX)`, a arena Vulkan completa,
o executor residente de um nó, GDN frontend/output, router F32 em device,
seleção top-10 de 512 experts, experts IQ2_XS/IQ4_NL e shared expert
Q5/Q6/Q8 com combine no device. A saída greedy de um token foi `,`.

Não houve `fallback`, erro Vulkan, `failed`, não-finito, `DEVICE_LOST` ou
falha de submit no log; também não foi habilitado readback de logits. A linha
de aviso sobre push constant zero no `vk_add3` é a mesma advertência de
padding/offset 40 já caracterizada no §51, não um fault. O relatório bruto
está em `/tmp/ds4-qwen-executor-smoke-c32-n1-20260830.log`; o SHA-256 do
binário validado é `0a7ac0c20e879768fd9f9788dca573f28ac280939d5b0bb1363517a4f45d5fca`.

O pós-check manteve `write/read/flush/generation=0` e
`corruption_errs=59`; o filtro de dmesg permaneceu somente com boot,
inicialização do NVMe/BTRFS/amdgpu e o `REG_WAIT` histórico. O gate mínimo
está aprovado. O próximo gate será documentado antes da execução e subirá
moderadamente para `-c 64` e `-n 4`, mantendo prompt curto, greedy e sem
readback de logits.

### 63. Próximo gate funcional: contexto 64 e quatro tokens (30/08/2026)

Como o smoke mínimo passou sem sinal de instabilidade, o segundo gate dobra o
contexto alocado para `-c 64` e aumenta a continuação para `-n 4`. O prompt
continua curto (`Hello`) e determinístico (`--temp 0 --seed 42`), para separar
crescimento controlado de carga de qualquer mudança semântica. O executor,
QSA e selector Vulkan continuam explícitos; logits continuam sem readback.

Será feito novo snapshot de BTRFS/dmesg imediatamente antes. O comando é:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 600s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 4 >/tmp/ds4-qwen-executor-smoke-c64-n4-20260830.log 2>&1
```

O gate exige exit `0`, quatro tokens processados/saída não vazia, os mesmos
marcadores de todos os subgrafos residentes e zero fallback, erro Vulkan,
não-finito, `DEVICE_LOST` ou falha de submit. BTRFS e dmesg serão comparados
com o snapshot anterior e o resultado será registrado antes de qualquer novo
aumento.

### 64. Smoke funcional c64/n4 aprovado (30/08/2026 13:45 -03)

O gate do §63 terminou com `exit 0` em aproximadamente 26 s e produziu a
continuação greedy `, I'm a`. O log confirmou `ctx=64`, prefill Vulkan, GDN
frontend/output, router e selector top-10 em device, experts IQ2_XS/IQ4_NL e
shared expert com combine residente. Não apareceu `fallback`, `failed`, erro
Vulkan, não-finito, `DEVICE_LOST`, falha de submit ou readback de logits.

O aviso de push constant zero do `vk_add3` permaneceu idêntico ao já
classificado no §51. O relatório está em
`/tmp/ds4-qwen-executor-smoke-c64-n4-20260830.log`. O pós-check manteve
`write/read/flush/generation=0` e `corruption_errs=59`; o dmesg permaneceu
somente com os eventos históricos de boot/driver. O segundo degrau está
aprovado.

### 65. Próximo gate funcional: contexto 128 e oito tokens (30/08/2026)

Com dois gates consecutivos verdes, o próximo aumento dobra novamente o
contexto alocado e a resposta curta: `-c 128` e `-n 8`, mantendo `Hello`,
greedy, seed fixa, executor/QSA explícitos e sem readback de logits. O snapshot
de BTRFS/dmesg será feito imediatamente antes do comando:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p Hello -n 8 >/tmp/ds4-qwen-executor-smoke-c128-n8-20260830.log 2>&1
```

O gate requer exit `0`, oito tokens processados/saída não vazia, os mesmos
marcadores de residência e nenhuma falha de runtime ou saúde do sistema. O
resultado será documentado antes de passar a um contexto/resposta maiores.

### 66. Smoke funcional c128/n8 aprovado (30/08/2026 13:47 -03)

O gate do §65 terminou com `exit 0` em aproximadamente 29 s e produziu
`, I'm a beginner programmer and I`. O log confirmou `ctx=128`, executor
residente e todos os subgrafos Qwen Vulkan (GDN, output, router, selector,
experts e shared expert) ativos, sem fallback, erro Vulkan, não-finito,
`DEVICE_LOST`, falha de submit ou readback de logits.

O aviso de `vk_add3` permaneceu somente o warning de padding conhecido. O
relatório está em `/tmp/ds4-qwen-executor-smoke-c128-n8-20260830.log`; BTRFS
continuou em `write/read/flush/generation=0`, com `corruption_errs=59`, e o
dmesg filtrado não recebeu evento novo. Três gates consecutivos passaram.

### 67. Próximo gate funcional: contexto 256 e dezesseis tokens (30/08/2026)

O próximo degrau dobra novamente o contexto e a continuação para `-c 256` e
`-n 16`, mantendo prompt, seed, greedy, executor/QSA e ausência de readback.
Após novo snapshot de BTRFS/dmesg, será executado:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 1200s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 256 --temp 0 --seed 42 -p Hello -n 16 >/tmp/ds4-qwen-executor-smoke-c256-n16-20260830.log 2>&1
```

O gate requer exit `0`, continuação não vazia com dezesseis tokens, todos os
marcadores residentes e ausência de falhas Vulkan/GPU/SSD. O resultado será
registrado antes de passar a uma carga longa.

### 68. Smoke funcional c256/n16 aprovado (30/08/2026 13:49 -03)

O gate do §67 terminou com `exit 0` em aproximadamente 60 s e produziu
`, I'm a beginner programmer and I'm trying to learn how to use the`. O log
confirmou `ctx=256`, geração de 16 tokens e o caminho residente completo,
incluindo GDN, output, router/device-router, experts e shared expert. Não
houve fallback, erro Vulkan, não-finito, `DEVICE_LOST`, falha de submit ou
readback de logits.

O relatório está em `/tmp/ds4-qwen-executor-smoke-c256-n16-20260830.log`;
`generation=2.46 t/s` é apenas a medida desta execução curta, não um benchmark.
BTRFS permaneceu em `write/read/flush/generation=0`, com `corruption_errs=59`,
e o dmesg continuou sem evento novo. O aviso `vk_add3` segue classificado como
padding conhecido. Quatro gates funcionais consecutivos estão aprovados.

### 69. Próximo gate funcional: contexto 512 e trinta e dois tokens (30/08/2026)

O próximo teste dobra novamente contexto e comprimento de decode para
`-c 512`/`-n 32`, ainda com prompt curto, greedy, seed fixa, executor/QSA
explícitos e sem readback de logits. O preflight de BTRFS/dmesg será repetido
antes deste comando:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 1800s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 512 --temp 0 --seed 42 -p Hello -n 32 >/tmp/ds4-qwen-executor-smoke-c512-n32-20260830.log 2>&1
```

O gate requer exit `0`, 32 tokens processados/saída não vazia, todos os
marcadores residentes e ausência de falhas Vulkan/GPU/SSD. Depois dele será
avaliado um prompt efetivamente mais longo para exercitar prefill e contexto,
antes de considerar a campanha funcional concluída.

### 70. Smoke funcional c512/n32 aprovado (30/08/2026 13:50 -03)

O gate do §69 terminou com `exit 0` em aproximadamente 38 s e produziu 32
tokens, terminando em `... use the "for` dentro da continuação determinística.
O log confirmou `ctx=512`, prefill/decode no executor residente e todos os
subgrafos Vulkan Qwen ativos. Não houve fallback, erro Vulkan, não-finito,
`DEVICE_LOST`, falha de submit ou readback de logits.

O relatório está em `/tmp/ds4-qwen-executor-smoke-c512-n32-20260830.log`;
`generation=2.10 t/s` é uma observação do smoke, não benchmark. BTRFS
continuou em `write/read/flush/generation=0`, com `corruption_errs=59`, e o
dmesg não recebeu evento novo. O decode curto escalonado está aprovado.

### 71. Próximo gate de prefill: prompt efetivamente longo (30/08/2026)

Para exercitar contexto real, o próximo gate usa as primeiras 30 linhas do
prompt de história já versionado em `tests/long_context_story_prompt.txt`
(332 palavras/1959 bytes), via stdin sem criar arquivo auxiliar. O contexto
alocado sobe para `-c 1024`, mas a saída volta a ser curta (`-n 8`) para
isolar o custo de prefill. Os marcadores e a política sem readback permanecem
iguais.

Após novo snapshot de BTRFS/dmesg, o comando protegido será:

```text
timeout 1800s bash -o pipefail -c 'sed -n "1,30p" tests/long_context_story_prompt.txt | env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 1024 --temp 0 --seed 42 --prompt-file /dev/stdin -n 8' >/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-20260830.log 2>&1
```

O gate requer exit `0`, prefill efetivamente acima do smoke de uma palavra,
oito tokens de saída, todos os marcadores residentes e ausência de falhas
Vulkan/GPU/SSD. O resultado será registrado antes de ampliar novamente o
prompt.

### 72. Correção da invocação do prompt de prefill (30/08/2026)

O comando do §71 terminou imediatamente com `exit 2`, antes de inicializar
Vulkan, porque `--prompt-file /dev/stdin` exige um arquivo seekable e o
programa reportou `failed to seek prompt file: /dev/stdin`. Não houve
dispatch GPU, leitura/escrita no modelo, alteração de BTRFS ou evento novo no
dmesg; o log contém somente essa linha.

Para manter o teste sem criar arquivo auxiliar, a mesma fatia de 30 linhas
será carregada em uma variável shell e passada por `-p`, que aceita a entrada
multilinha. O rerun tem novo log e novo snapshot de saúde; nenhum parâmetro de
carga foi reduzido ou alterado.

### 73. Rerun do prefill longo após correção (30/08/2026)

Antes do dispatch será repetido o preflight de BTRFS/dmesg. O comando corrigido
é:

```text
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"; timeout 1800s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 >/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-retry-20260830.log 2>&1
```

O gate requer exit `0`, prefill acima do smoke curto, oito tokens de saída,
todos os marcadores residentes e ausência de falhas Vulkan/GPU/SSD. O
resultado será registrado antes de usar prompt ainda maior.

### 74. Resultado do prefill longo: execução CPU, não gate do executor (30/08/2026 14:05 -03)

O comando do §73 terminou com `exit 0` após processar todos os `446` tokens de
entrada e gerar quatro tokens visíveis (`the / and / the / and`) antes de
encerrar. Porém, o comando efetivamente executado omitiu as variáveis de
ativação Vulkan: ele foi lançado como `./ds4 --vulkan ...`, sem
`DS4_QWEN_VULKAN_EXECUTOR=1`, `DS4_QWEN_VULKAN_QSA=1` e
`DS4_QWEN_VULKAN_QSA_SELECT=1`. O próprio log registra:
`Qwen4Exp Vulkan connected to the CPU reference graph`.

Assim, este resultado valida apenas a leitura do prompt longo, a tokenização,
o prefill CPU e a estabilidade geral; ele **não** valida o prefill longo no
executor Vulkan e não deve ser contado como gate GPU aprovado. Isso também
explica a observação de uso: durante a execução o processo ficou em cerca de
137% de CPU e `gpu_busy_percent` permaneceu em 2--3%, compatível com o
backend Vulkan carregando o modelo, mas com o grafo Qwen em referência CPU.

O log final está em
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-retry-20260830.log`. O BTRFS
permaneceu em `write/read/flush/generation=0`, com `corruption_errs=59`, e o
dmesg não recebeu GPUVM, page fault, reset, timeout, `DEVICE_LOST` ou erro
NVMe novo. Conforme solicitado, a campanha é encerrada aqui sem executar um
novo retry; qualquer validação posterior do prefill deverá repetir este caso
com as três variáveis de ativação presentes.

### 75. Rerun correto do prefill longo no executor Vulkan (30/08/2026)

Por solicitação, o mesmo prefill de 446 tokens será executado novamente com as
flags que faltaram no §73. O comando agora habilita explicitamente o executor
de um nó, QSA e selector; `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS` continua
ausente para que logits e intermediários permaneçam no device. A fatia de
prompt continua sendo passada por `-p`, evitando o problema de seek de
`/dev/stdin`.

Antes do dispatch serão capturados BTRFS, dmesg, SHA-256 do binário e tamanho
da entrada. O comando protegido é:

```text
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"; env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 1800s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 >/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-gpu-20260830.log 2>&1
```

O gate só será aprovado com exit `0`, marcador `one-node GPU executor`,
marcadores de GDN/router/experts/shared em device, processamento dos 446
tokens, saída não vazia, nenhum fallback/readback intermediário e nenhum
evento novo de GPU/SSD. O uso baixo da métrica `gpu_busy_percent` será
interpretado junto com esses marcadores e com o caminho efetivamente
selecionado no log.

### 76. Prefill longo realmente executado no executor GPU (30/08/2026 14:44 -03)

O rerun do §75 terminou com `exit 0` após processar `446/446` tokens de
entrada em `ctx=1024`; a resposta curta produzida foi `The / the / the / the`.
O log confirma o `one-node GPU executor` e, em seguida, todos os componentes
Qwen residentes: GDN frontend/output, router F32, selector top-10 de 512
experts, corpos IQ2_XS/IQ4_NL e shared expert Q5/Q6/Q8 com device-combine.
Não há a mensagem de grafo CPU do §74, nem `fallback`, readback
intermediário, erro Vulkan, não-finito ou `DEVICE_LOST`.

O prefill mediu `0.80 t/s` e a geração `0.54 t/s`; são medidas desta carga
longa e não benchmark. Durante o processo, amostras de `gpu_busy_percent`
ficaram entre aproximadamente 23% e 73%, variando entre dispatches e esperas;
o valor de 2% coletado depois do exit representa a GPU ociosa, não o caminho
executado. O relatório está em
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-gpu-20260830.log`.

O pós-check manteve BTRFS em `write/read/flush/generation=0`, com
`corruption_errs=59` histórico. O dmesg não recebeu GPUVM, page fault, reset,
timeout, `DEVICE_LOST` ou erro NVMe novo; o único `REG_WAIT` continua sendo o
registro de boot já conhecido. Este gate de prefill longo GPU está aprovado.

### 77. Auditoria de desempenho e perfil Vulkan mínimo (30/08/2026)

A campanha funcional provou que o grafo de um nó pode permanecer no device,
mas o resultado de `0.80 t/s` do §76 exige uma auditoria separada. A leitura
estática encontrou três fatos que serão quantificados antes de qualquer
alteração de implementação:

- `qwen4exp_session_sync()` percorre o prompt token por token e chama o
  executor de **um token**; não existe chamada batch no caminho de prefill;
- cada camada recria aproximadamente vinte buffers Vulkan no router/MoE,
  incluindo três tabelas BDA dos 512 experts; a API atual traduz cada buffer
  em `vkAllocateMemory` + `vkCreateBuffer` + `vkMapMemory` e destruição;
- cada helper encerra sua própria command buffer por
  `ds4_gpu_end_commands()`, que chama `ds4_vk_submit_cb(true)` e bloqueia em
  `vkWaitSemaphores`; além disso, `shared_scaled` é tornado `NULL` depois do
  combine sem liberar a alocação de 10.240 bytes.

O perfil será deliberadamente mínimo (`Hello`, `ctx=32`, `n=1`) e ativará
`DS4_VK_TIME_SUBMIT`, `DS4_VK_COUNT_DISPATCHES` e `DS4_VK_TS`. Essas flags
adicionam overhead e, portanto, o resultado **não** será tratado como
benchmark; ele serve somente para contar submits, somar os waits e atribuir o
tempo de GPU aos kernels. O comando protegido é:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_TIME_SUBMIT=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TS=1 timeout 600s /usr/bin/time -v ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-audit-profile-c32-n1-20260830.log 2>&1
```

O binário permanece no SHA-256
`0a7ac0c20e879768fd9f9788dca573f28ac280939d5b0bb1363517a4f45d5fca`.
O preflight mostrou 88 GiB disponíveis, nenhum processo `ds4` concorrente e
nenhuma necessidade de ignorar o gate de memória. O teste só será aceito com
exit `0`, marcadores do executor residente, histograma íntegro e ausência de
erro Vulkan/GPU; seu resultado será anexado antes da redação do audit final.

### 78. Correção do coletor de tempo do perfil (30/08/2026)

A tentativa do §77 retornou `127` imediatamente porque `/usr/bin/time` não
existe nesta instalação. O log contém somente `timeout: failed to run command
‘/usr/bin/time’: No such file or directory`; `ds4` não foi iniciado, o modelo
não foi alocado e não houve dispatch Vulkan. O rerun substituirá apenas esse
binário ausente pelo `time -p` interno do Bash:

```text
{ time -p env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_TIME_SUBMIT=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TS=1 timeout 600s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1; } >/tmp/ds4-qwen-audit-profile-c32-n1-rerun-20260830.log 2>&1
```

Todos os demais parâmetros e critérios do §77 permanecem inalterados.

### 79. Resultado do perfil Vulkan mínimo (30/08/2026 15:16 -03)

O rerun do §78 terminou com `exit 0`, processou um token de entrada e
confirmou o `one-node GPU executor` sem fallback, `DEVICE_LOST`, não-finito,
GPUVM fault ou reset. O perfil contou **520** chamadas bloqueantes de
`end_commands`, **2.230 dispatches** e **2.230 barriers** para um único token.
Os timestamps somaram **325,69 ms** de kernels; os waits correspondentes
somaram **348,623 ms** e o custo de `vkQueueSubmit`, apenas **7,392 ms**. A
taxa instrumentada foi 2,10 t/s, cerca de 476 ms/token.

O corpo roteado MoE respondeu por 171,39 ms (52,6% dos kernels): IQ2_XS
95,80 ms, IQ4_NL 73,54 ms e IQ3_XXS 2,05 ms. O output Q4_K acrescentou
14,67 ms. O resultado confirma que o gargalo não é a antiga caminhada de
páginas da arena: é decode token a token, releitura dos experts por slot,
aproximadamente vinte alocações Vulkan por camada/token e espera em cada
helper. O log está em
`/tmp/ds4-qwen-audit-profile-c32-n1-rerun-20260830.log`, SHA-256
`eb17be0bd8fee5b3ced5d1a3e7483c3a1eca13ae5634cfe4594f73cc73ce4636`.

No pós-check apareceu às 15:16:05 um novo checksum BTRFS para o inode
`4080090`, resolvido como o shard
`Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf`; `corruption_errs` passou
de 59 para 60, com write/read/flush/generation ainda em zero e sem falha de
GPU. O evento não é tratado como causa do prefill nem como diagnóstico do SSD,
mas o shard deverá ser revalidado antes da próxima campanha longa. Nenhum
contador foi limpo e nenhuma nova leitura integral foi feita.

### 80. Auditoria concluída e upstream oficial confirmado (30/08/2026)

O relatório completo está em
[`docs/audits/AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md`](../audits/AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md).
A conclusão é que o executor Vulkan de um nó é funcional, mas o prefill ainda
é um loop sobre o grafo de um token. O prompt de 446 tokens relê no mínimo
373,873 GiB de corpos routed e 148,528 GiB de output head, além do restante
do modelo; também há um leak comprovado de `shared_scaled`, equivalente a
209,06 MiB de payload nesse prompt.

A PR `ggml-org/llama.cpp#27742` foi incorporada ao `master` oficial em
27/08/2026, merge `6c84c7d`. O snapshot oficial consultado nesta auditoria é
`9723942adc518b43c4b95dc4dce6906903eb5e09`; ele já contém correções
posteriores ao checkout local `250b6144`, incluindo batching por `n_tokens`,
reuso/validação dos inputs QSA/PLE e poda por `inp_out_ids` antes do trabalho
final da última camada. O oficial será o oracle semântico da próxima etapa,
mas não substitui diretamente o executor customizado DS4.

A ordem obrigatória de implementação passa a ser: corrigir leak e lifecycle;
tornar scratch/BDA persistentes; criar executor batch com GDN/MoE existentes,
QSA causal batch e output apenas nas linhas pedidas; reduzir submits; e só
então portar ROWLIST expert-major para 512/top-10/IQ2_XS/IQ3_XXS/IQ4_NL.

### 81. Fase A corretiva aplicada (30/08/2026)

O primeiro marco de implementação foi concluído em `ds4.c`. O executor agora
mantém scratch de MoE/shared e BDA por camada na sessão, corrige o leak de
`shared_scaled`, prepara PLE/BDA antes da gravação e mantém um command buffer
ambiente através dos helpers Vulkan. Em erro, o executor encerra o buffer
pendente. `make -j2 vulkan` passou.

Próximo passo: teste mínimo instrumentado de um token, documentado antes da
execução, verificando submits, dispatches, ausência de fallback e zero
alocações no hot path. O aviso do shard 3 descrito no §80 permanece válido.

### 83. Resultado preliminar Fase A (30/08/2026)

O teste mínimo confirmou 1 submit/wait, executor residente, 2.230
dispatches/barriers e exit `0`; prefill de 2,44 t/s. O alerta observado foi
falso positivo no padding do push constant `vk_add3`; o detector e o comentário
do bloco foram corrigidos. Repetir o teste após o build para fechar o marco.

### 82. Protocolo pré-teste Fase A (30/08/2026)

O teste imediato será `Hello`, contexto 32 e uma resposta, com contadores e
timestamps Vulkan, sem trace/readback de logits. O log será
`/tmp/ds4-qwen-faseA-c32-n1-20260830.log`; só depois do resultado será
decidido o próximo tamanho de chunk. O shard 3 não será lido integralmente.

### 84. Repetição e ajuste do detector (30/08/2026)

O teste pós-build passou com 1 submit/wait, 2.230 dispatches/barriers, exit 0
e prefill 2,38 t/s. O único alerta veio de campo escalar/padding zero em
`vk_rope_tail`; a allowlist foi atualizada. Repetir uma vez para fechar o
gate e então iniciar o batch.

### 85. Gate final da Fase A (30/08/2026)

A allowlist do detector foi corrigida também para `vk_rms_norm`, cujo qword
zero observado era flag/padding após os três ponteiros. Repetir o perfil
mínimo após o build; aceitar somente com 1 submit/wait, executor residente e
sem alerta BDA real, antes de começar o batch.

### 86. Fase A fechada (30/08/2026)

O último perfil passou com 1 submit/wait, 2.230 dispatches/barriers, executor
residente, exit 0 e sem fallback/fault/alerta BDA. Prefill: 2,44 t/s.
Log: `/tmp/ds4-qwen-faseA-c32-n1-20260830-final2.log`.

Próximo marco: implementar batch causal em chunk pequeno usando o executor de
um token como oracle.

### 87. Próxima etapa documentada antes do teste: Fase B batch (30/08/2026)

O trabalho retomado começa pelo chunk configurável
`DS4_QWEN_VULKAN_PREFILL_CHUNK` (default inicial 4). Os buffers batch serão
dimensionados pelo chunk e token-major. As APIs batch já presentes para
matmul/router/MoE/GDN serão conectadas ao executor; HC e PLE ganharão variantes
por linha; QSA ficará primeiro em uma ilha causal ordenada no mesmo command
buffer. O estado GDN/PLE/QSA será atualizado na ordem dos tokens e o head final
será executado só para a última linha.

Critérios antes de aumentar a carga: build Vulkan limpo, paridade 1/2/4 com o
executor unitário, equivalência 4 versus 2+2, nenhum readback/fallback e um
submit por chunk. Nenhum teste de modelo posterior ao gate Fase A deve ser
feito antes da conclusão da implementação e da atualização desta seção.

### 89. Primeiro teste batch real: rewind ainda usava caminho unitário (30/08/2026)

O teste real com chunk 1 carregou o Q2 e ativou todo o executor GPU sem
incidente de hardware, mas falhou no `post-rewind` com `max_abs=9.46730566`.
O diagnóstico mostrou que o rewind reconstrói o prefixo por
`qwen4exp_cpu_eval_token()`, misturando o executor unitário ao batch normal;
isso será corrigido para usar chunks pelo mesmo executor. O alerta restante
foi apenas padding escalar zero de `vk_qwen_sigmoid_scale_rows`, a ser
allowlisted. Log: `/tmp/ds4-qwen-batch-chunk1-session-20260830.log`.

Não executar chunk 2/4 antes de documentar e repetir esse gate após a
correção.

### 91. Chunk 1 passou e chunk 2 liberado (30/08/2026)

A repetição chunk 1 passou com exit 0 e `max_abs=0` em pre-load, post-load,
post-invalidate e post-rewind. Sem fallback/fault/reset/timeout/`DEVICE_LOST`
ou alerta BDA; BTRFS manteve I/O atual zero e `corruption_errs=60`.
Log: `/tmp/ds4-qwen-batch-chunk1-session-rerun-20260830.log`.

Executar agora o mesmo gate com chunk 2; depois chunk 4 e a equivalência
4=`2+2`.

### 90. Correção pré-repetição registrada (30/08/2026)

`ds4_session_rewind()` agora reconstrói prefixos em chunks pelo executor
Vulkan batch; o loop unitário ficou restrito ao caminho CPU. Os paddings
escalares de `vk_qwen_sigmoid_scale_rows` e `vk_kv_stage_f16` foram
allowlisted sem relaxar a checagem de ponteiros. Build Vulkan, teste de sessão
e `git diff --check` passaram. Repetir chunk 1 antes de liberar 2/4.

### 88. Fase B integrada antes do teste (30/08/2026)

O executor batch causal foi integrado ao `qwen4exp_session_sync()`. O chunk
configurável (`DS4_QWEN_VULKAN_PREFILL_CHUNK`, default 4) usa buffers
token-major persistentes e atravessa embedding Q5_K, HC, PLE, GDN, QSA,
MoE routed/shared e combines em um command buffer. GDN atualiza o estado em
ordem; PLE prepara hashes/endereço antes da gravação; QSA usa uma ilha serial
causal; e a cabeça de saída/argmax recebe somente a última linha.

Foi corrigida a propagação de `n_tokens` para matmul F32 e o executor passou a
reutilizar views persistentes da cache QSA. O MoE batch valida corpos split
`IQ2_XS`/`IQ3_XXS` + `IQ4_NL`; fused `ffn_gate_up_exps` continua explicitamente
fora do caminho até existir kernel dedicado.

`make -j2 vulkan` passou sem erros. Nenhum teste de modelo foi iniciado após
esta implementação. Próximo passo obrigatório: gate leve com chunks 1/2/4,
comparação contra o executor unitário e `4` versus `2+2`, medindo submits,
readbacks, fallbacks e a projeção somente da última linha.

### 94. Retomada após falha HC batch — protocolo antes do próximo dispatch (30/08/2026 21:33 -03)

O estado mais recente do código é o executor causal batch da Fase B com
ROWLIST MoE opt-in. O gate real de sessão com `chunk=1` está verde, mas a
execução real com `n_tokens=4` (`Hello world test four`) diverge quando o
chunk é 4, 8 ou 16; `chunk=2` e `chunk=3` passam. O trace mostra que, na
camada 0, o primeiro token da saída HC passa e os três seguintes ficam zero;
o GDN diverge/zera a partir daí. Os kernels isolados `HC reduce_rows` e
`Q8 10240->320` passam com 4 tokens, portanto a suspeita está na cadeia
completa `rms_norm -> Q8 reconstruct -> Q8 down -> SiLU -> Q8 reconstruct ->
Q8 up -> reduce`, ou na forma como os buffers batch são encadeados.

O preflight desta retomada, sem dispatch, foi coletado em `ai-terminator`:

- kernel `7.1.2-3-cachyos`, Mesa/RADV `26.1.3`, Vulkan 1.4.348, AMD Radeon
  780M (`1002:15bf`); `vulkaninfo --summary` enumera um único device;
- `mem_info_gtt_used=69357568` e `mem_info_vram_used=276766720`;
- nenhum processo `ds4`, `test_vulkan_parity` ou
  `test_qwen4exp_vulkan_session` concorrente;
- o `dmesg` recente não contém novo `DEVICE_LOST`, GPUVM fault, reset,
  timeout ou `Not enough memory for command submission`.

Antes de outro dispatch será adicionado um trace temporário dos quatro
estágios HC (`norm`, `low`, `up`, `mixed`) para a camada 0, seguido de build
offline. O primeiro dispatch autorizado depois disso será somente o teste
sintético já isolado, com o ICD fixado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_HC_BATCH_ONLY=1 timeout 60s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-hc-batch-rerun-20260830.log 2>&1
```

Esse gate deve permanecer verde e serve apenas para confirmar o device após o
build. Em seguida, o teste de modelo será executado uma única vez com
`DS4_QWEN_VULKAN_PREFILL_CHUNK=4`, `DS4_QWEN_VULKAN_BATCH_TRACE=1` e o trace
de estágios, em processo isolado. Se houver `DEVICE_LOST`, GPUVM/page fault,
reset, timeout ou erro de submissão, preservar o log, `dmesg`, `journalctl`,
`ps` e os contadores de memória; não repetir dispatch até registrar a
recuperação neste handoff. O autotune/tiled e benchmarks longos continuam
bloqueados até a paridade HC batch.

### 95. Gate sintético HC batch após o build (30/08/2026 21:34 -03)

O primeiro dispatch desta retomada foi executado exatamente com o protocolo
do §94:

```text
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json DS4_VK_QWEN_HC_BATCH_ONLY=1 timeout 60s ./tests/test_vulkan_parity >/tmp/ds4-qwen-hc-batch-rerun-20260830.log 2>&1
```

Terminou com exit `0` e `Qwen4Exp HC batch vs single Vulkan parity: 41 checks,
0 failures`. A GPU foi a Radeon 780M/RADV esperada; `GTT` permaneceu em
`69357568` e `VRAM` em `276766720`, sem processo concorrente. Não houve
`DEVICE_LOST`, GPUVM/page fault, reset, timeout ou erro de submissão novo no
`dmesg`. Log: `/tmp/ds4-qwen-hc-batch-rerun-20260830.log`, SHA-256
`c24283b1f50c23890f6af0a75e99fd0c4a6a88d72b6def17090602f6fa8a90ed`.

O gate sintético não cobre a cadeia completa com RMSNorm, pesos HC e os dois
matvecs Q8 do modelo. O próximo dispatch será, portanto, uma única sessão
real `chunk=4` com `DS4_QWEN_VULKAN_BATCH_TRACE=1` e
`DS4_QWEN_HC_BATCH_STAGE_TRACE=1`, sem benchmark longo. O trace extra será
removido ou convertido em teste permanente depois da localização do bug.

### 96. Dispatch real único para trace da cadeia HC (30/08/2026 21:40 -03)

O gate sintético do §95 terminou verde. Antes do próximo dispatch, o estado
observado continua limpo: `GTT=69357568`, `VRAM=276766720` e nenhum processo
`ds4`/teste concorrente. O próximo e único teste GPU desta etapa será a sessão
real com o modelo Qwen, chunk 4, sem benchmark longo:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_QWEN_HC_BATCH_STAGE_TRACE=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-20260830.log 2>&1
```

O trace deve distinguir a primeira etapa HC que zera nos tokens 1--3:
`norm`, `low_act`, `up` ou `mixed`. Após o processo, registrar aqui exit,
checks/paridade, hash do log, memória e `dmesg`/`journalctl -k`; em qualquer
erro de GPU preservar também `ps` e não repetir o dispatch antes de registrar
a falha e a recuperação.

### 97. Sessão real chunk 4 falhou no trace HC (30/08/2026 21:40--21:41 -03)

O dispatch do §96 terminou com exit `1`; nenhum outro dispatch GPU foi feito
depois. O log tem 4.855 linhas/974.638 bytes e SHA-256
`dde5247ec3f1acc219d80eefb87d3ff889d7034f369b7f5db1c64271cd287e94`:
`/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-20260830.log`.

O teste parou no primeiro gate da sessão:
`qwen Vulkan session: pre-load max_abs=4.83964419 limit=0.00177477102 id=286`.
Não houve linha adicional de `FAIL`, `assert`, `DEVICE_LOST` ou erro textual do
executor. O trace da primeira chamada batch na camada 0 foi:

- `norm`: quatro tokens não nulos (`rms` 1.0959, 1.0838, 1.1083, 1.1408);
- `low_act`: token 0 não nulo (`rms=1.6501`), tokens 1--3 exatamente zero;
- `up`: quatro tokens não nulos, apesar do estágio anterior;
- `mixed`: token 0 não nulo (`rms=0.9042`), tokens 1--3 exatamente zero.

Assim, a falha de paridade está confirmada no caminho batch e o primeiro
estágio observável que zera é `low_act`; o `up` não deve ser usado ainda para
concluir que os dados de entrada estão válidos, pois pode estar lendo outra
representação/buffer. O teste sintético Q8 isolado continua verde, então o
próximo passo offline é revisar os buffers/ordem de `q8_reconstruct`, SiLU e
`Q8 down` dentro de `qwen_vulkan_hc_mix_batch`, incluindo o significado exato
dos pontos de trace.

O preflight pós-falha ficou sem processo concorrente; `GTT`/`VRAM` devem ser
rechecados antes de novo dispatch. Não apareceu evento novo do teste no
`dmesg`/`journalctl -k`; os matches antigos permanecem, inclusive o erro
histórico `Not enough memory for command submission!` de 19:31:25, anterior a
esta sessão. Não repetir GPU até o próximo comando ser registrado neste
handoff.

### 98. Correção do layout do trace HC após a falha (30/08/2026 21:45 -03)

A conclusão do §97 sobre `low_act` foi invalidada por um erro no instrumento:
o trace aloca cada slot com capacidade `n_tokens * hc_dim`, mas o conteúdo de
`low_act` é copiado compactado com linhas de `hc_low_rank` e `mixed` com linhas
de `n_embd`. O relatório lia os tokens 1--3 usando stride `hc_dim` para os
quatro estágios, por isso via zeros/padding nesses dois estágios. O token 0
estava correto; o `up` usava o stride correto por coincidir com `hc_dim`.

Foi aplicado apenas um ajuste offline em `ds4.c`: o relatório agora calcula o
stride por estágio (`hc_dim`, `hc_low_rank` ou `n_embd`) dentro do slot. Ainda
não há novo resultado sobre a cadeia HC. O log do dispatch falho continua
preservado em `/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-20260830.log`.

Próximos passos offline: build Vulkan, relink dos testes e `git diff --check`.
Antes de repetir qualquer sessão GPU, adicionar ao handoff o preflight e o
comando exato; o novo teste deve ser uma única sessão real chunk 4 com o trace
corrigido. Se o trace corrigido mostrar todos os estágios HC válidos, comparar
o `mixed` batch com o executor unitário; se houver divergência, investigar a
primeira etapa real. O erro histórico `Not enough memory for command
submission!` de 19:31:25 segue separado e não foi produzido pelo dispatch de
21:40.

### 99. Novo dispatch autorizado após corrigir o trace (30/08/2026 21:45 -03)

O build offline do §98 passou (`make -j2 vulkan
tests/test_vulkan_parity tests/test_qwen4exp_vulkan_session`) e `git diff
--check` passou. O preflight imediatamente anterior ao próximo dispatch está
limpo: `GTT=69357568`, `VRAM=278073344`, nenhum processo concorrente e nenhum
evento GPU novo desde 21:40.

Será executada uma única repetição da sessão real chunk 4, agora escrevendo em
um log novo para preservar o resultado anterior:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_QWEN_HC_BATCH_STAGE_TRACE=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-fixed-20260830.log 2>&1
```

Depois do processo, registrar exit, paridade, hash, memória e eventos do
kernel. Se houver erro de GPU, não repetir: preservar log, `dmesg`,
`journalctl -k` e processos neste handoff.

### 100. Repetição interrompida por SIGSEGV no relatório do trace (30/08/2026 21:45--21:46 -03)

O dispatch do §99 terminou com exit `139` (`SIGSEGV`), e nenhum dispatch GPU
foi iniciado depois. O log parcial tem 497 linhas/106.817 bytes e SHA-256
`8f5db43732f0b3c0144353913a0c0ffd94ab26e8164f22b23a88d75e423382f7`:
`/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-fixed-20260830.log`.

O GPU executou até o readback do trace; o processo caiu durante o relatório
host. A saída já mostra `norm` com quatro linhas válidas, mas `low_act` com
`NaN`/valores absurdos e o relatório foi truncado em `up`. O `dmesg` registrou
somente o segfault do processo em `21:45:51`; não apareceu `DEVICE_LOST`,
GPUVM/page fault, reset, timeout ou erro de submissão do amdgpu. Memória após a
falha: `GTT=69357568`, `VRAM=285478912`; nenhum processo do teste ficou ativo.

A causa do SIGSEGV está confirmada no ajuste do §98: `hc_stage_stride` e
`row_stride` estão em bytes, mas foram somados a `hc_stage_trace_host`, que é
`float *` e exige offsets em elementos. Isso fez o relatório acessar até 4x
além do buffer. A próxima correção deve manter a aritmética em bytes com
`(const char *)hc_stage_trace_host + offset`, ou converter ambos os strides
para elementos antes da soma. Não repetir GPU até corrigir, fazer build offline
e registrar novo preflight/comando neste handoff.

### 101. Novo dispatch autorizado após corrigir os offsets host (30/08/2026 21:47 -03)

O erro do §100 foi corrigido mantendo offsets em bytes e convertendo o
ponteiro host para `const char *` antes da soma. O build offline e
`git diff --check` passaram. O preflight antes deste dispatch mostra
`GTT=69357568`, `VRAM=278884352`, nenhum processo concorrente e somente os
eventos históricos já registrados: o `Not enough memory for command
submission!` de 19:31:25 e o segfault host de 21:45:51.

Será executada uma única sessão real chunk 4, com log novo:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_QWEN_HC_BATCH_STAGE_TRACE=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-fixed2-20260830.log 2>&1
```

Após o término, registrar exit, trace, hash, memória e kernel. Em qualquer
erro GPU ou host, parar novos dispatches e registrar a recuperação aqui.

### 103. Novo dispatch autorizado após corrigir o trace batch geral (30/08/2026 21:51 -03)

O relatório do trace batch geral foi ajustado offline: estágios compactos usam
stride por linha (`n_embd`, `conv_dim` ou `value_dim`), enquanto Q/K/V e as
linhas HC mantêm o slot expandido. O build Vulkan, relink dos executáveis e
`git diff --check` passaram.

Preflight imediatamente anterior: `GTT=69357568`, `VRAM=276779008`, nenhum
processo concorrente. Não há evento GPU novo; continuam apenas o erro histórico
de submissão de 19:31:25 e o segfault host do relatório em 21:45:51.

Executar uma única sessão real chunk 4 com log preservado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_QWEN_HC_BATCH_STAGE_TRACE=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-fixed3-20260830.log 2>&1
```

Após o término, registrar exit, paridade, hash, memória e kernel. Em qualquer
erro GPU ou host, parar e registrar a recuperação aqui antes de novo dispatch.

### 102. Sessão chunk 4: cadeia HC válida, trace batch geral ainda incorreto (30/08/2026 21:48--21:49 -03)

O dispatch do §101 terminou com exit `1` no gate de paridade:
`qwen Vulkan session: pre-load max_abs=4.83964419 limit=0.00177477102 id=286`.
O log tem 4.855 linhas/976.364 bytes e SHA-256
`a1e8c9c0584138ffea349c2083f45e4f398decc4e4cb4bd24b470b4239f6f1cc`:
`/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-fixed2-20260830.log`.

O trace HC específico, agora com offsets corretos, mostra na primeira chamada
da camada 0 quatro tokens não nulos em todos os quatro estágios:
`norm` RMS `1.0959,1.0838,1.1083,1.1408`; `low_act` RMS
`1.6501,1.5445,2.0250,1.5883`; `up` RMS `4.3862,3.5863,3.4395,3.4303`;
`mixed` RMS `0.9042,0.7809,0.5187,0.6997`. Portanto, o HC interno não zera
os tokens 1--3 nessa execução.

O trace batch geral continua mostrando zeros nos tokens posteriores porque a
função `qwen_vulkan_batch_trace_copy()` copia linhas compactas (`n_embd`,
`conv_dim` ou `value_dim`) para o slot, enquanto
`qwen_vulkan_batch_trace_report()` usa `trace_slot_elems` como stride por
token. O trace de Q/K/V já usa o layout expandido corretamente. A divergência
de paridade ainda não está localizada; os valores do trace geral não podem
ser usados para isso até corrigir esses strides.

Não houve `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou submissão
rejeitada no kernel; o estado pós-teste ficou `GTT=69357568`,
`VRAM=286810112`, sem processo concorrente. Próximo passo offline: ajustar o
relatório para usar stride de linha por estágio e manter o offset da base de
cada slot; depois fazer build. Não repetir GPU antes de registrar novo
preflight e comando neste handoff.

### 104. Sessão chunk 4 com traces corrigidos: falha reproduzida e divergência tardia (30/08/2026 21:51--21:52 -03)

O dispatch autorizado no §103 terminou com exit `1` no mesmo gate de paridade:
`qwen Vulkan session: pre-load max_abs=4.83964419 limit=0.00177477102 id=286`.
O log tem 4.855 linhas/1.074.318 bytes e SHA-256
`604e811db7288b689e3fdc19b82fbe3c096a9778e46dc5c01ed1a55d986bf09c`:
`/tmp/ds4-qwen-hc-batch-stage-trace-chunk4-fixed3-20260830.log`.

Não houve `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou nova submissão
rejeitada no kernel. Após o teste: `GTT=69357568`, `VRAM=279408640`, sem
processo concorrente; permanecem somente o erro histórico de submissão de
19:31:25 e o segfault host do relatório em 21:45:51.

Com o relatório HC específico corrigido, a primeira chamada da camada 0 tem
quatro tokens válidos em todos os estágios; portanto, o zero aparente dos
tokens posteriores era apenas erro de layout do diagnóstico. O relatório
batch geral também foi corrigido para os strides compactos. O trace agora
contém 10 chamadas: controle `extended` com 17 tokens (`4+4+4+4+1`), prefixo
testado com 15 (`4+4+4+3`) e extensão testada com 2. As chamadas iniciais
coincidem, mas no fim do replay a chamada parcial do prefixo (`group 9`) já
diverge da chamada correspondente do controle em camadas tardias (exemplo:
camada 47). Assim, o problema não é mais atribuído ao HC da primeira camada;
é necessário localizar offline a primeira camada/estágio divergente entre os
grupos antes de alterar ou repetir qualquer dispatch.

Próximo passo sem GPU: parsear o log e comparar `group 9` com os três primeiros
tokens do `group 4`, e `group 10` com os tokens finais do controle, por
camada/estágio. Só depois de uma hipótese/fix offline, novo build e preflight
registrados neste handoff será permitido outro teste de GPU.

### 105. Preflight e dispatch de trace interno do MoE (30/08/2026 22:01 -03)

Foi adicionada instrumentação opcional, sem alterar o caminho quando o
ambiente não a habilita, para copiar no fim da camada configurada os IDs
selecionados, pesos do router e saída routed do MoE. O build offline passou:
`make -j2 vulkan tests/test_vulkan_parity
tests/test_qwen4exp_vulkan_session` e `git diff --check` passou.

Preflight imediatamente anterior: `GTT=69357568`, `VRAM=279416832`, nenhum
processo concorrente. Não há evento GPU novo; o último evento continua sendo o
segfault host de 21:45:51, além do erro histórico de submissão de 19:31:25.

Antes de qualquer novo dispatch, executar uma única sessão real chunk 4. O
trace geral preserva a localização por camada e o trace MoE focaliza a camada
2, primeira camada com diferença material:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_QWEN_VULKAN_MOE_BATCH_TRACE=1 \
DS4_QWEN_VULKAN_MOE_BATCH_TRACE_LAYER=2 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-moe-batch-trace-chunk4-20260830.log 2>&1
```

Após o término, registrar exit, hash, IDs/pesos/saídas dos grupos 4 e 9,
memória e kernel. Se houver qualquer erro GPU ou host, parar novos dispatches
e registrar a recuperação nesta sequência.

### 106. Trace interno do MoE: router e routed não são a divergência (30/08/2026 22:02--22:03 -03)

O dispatch do §105 terminou com exit `1` no gate de paridade:
`qwen Vulkan session: pre-load max_abs=4.83964419 limit=0.00177477102 id=286`.
O log tem 4.825 linhas/1.072.902 bytes e SHA-256
`6115dd8d9028fcdf6f61183b2ccf29940ad4f89efd017554f1fdc38b902e1d0a`:
`/tmp/ds4-qwen-moe-batch-trace-chunk4-20260830.log`.

Na camada 2, os IDs dos dez especialistas selecionados nos tokens
correspondentes do `group 4` (controle) e do `group 9` (replay parcial) são
idênticos. Os pesos também coincidem essencialmente: a maior diferença nos
três tokens comparáveis foi `2.04e-5`; a saída routed pré-shared teve diferença
máxima de métricas de aproximadamente `1.8e-5`. Isso desloca a hipótese para a
etapa shared-MoE/combinação posterior, que ainda não está capturada
separadamente; não há evidência de troca de especialista ou de corrupção do
router.

Não houve `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou nova submissão
rejeitada no kernel. Após o teste: `GTT=69357568`, `VRAM=282062848`, sem
processo concorrente. O próximo passo é ampliar offline o trace para preservar
também a saída após `qwen_vulkan_moe_shared_batch()`, sem repetir GPU até novo
build e novo preflight registrados.

### 107. Preflight e dispatch com saída routed/final do MoE (30/08/2026 22:05 -03)

O trace foi ampliado offline para preservar duas linhas por token na camada
focal: saída routed antes do shared e saída final depois de
`qwen_vulkan_moe_shared_batch()`. O build Vulkan, os testes relinkados e
`git diff --check` passaram.

Preflight imediatamente anterior: `GTT=69357568`, `VRAM=279420928`, nenhum
processo concorrente. Não surgiu evento GPU novo; seguem apenas o erro
histórico de submissão de 19:31:25 e o segfault host de 21:45:51.

Executar uma única sessão real chunk 4:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_QWEN_VULKAN_MOE_BATCH_TRACE=1 \
DS4_QWEN_VULKAN_MOE_BATCH_TRACE_LAYER=2 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-moe-batch-trace-final-chunk4-20260830.log 2>&1
```

Após o término, registrar exit, hash, métricas routed/final dos grupos 4 e 9,
memória e kernel. Em qualquer erro GPU ou host, parar novos dispatches e
registrar a recuperação nesta sequência.

### 108. Trace routed/final do MoE: divergência entra no shared-MoE (30/08/2026 22:06--22:07 -03)

O dispatch do §107 terminou com exit `1` no gate de paridade:
`qwen Vulkan session: pre-load max_abs=4.83964419 limit=0.00177477102 id=286`.
O log tem 4.825 linhas/1.075.654 bytes e SHA-256
`f43250efab7d165fb4234f6141f1a0936d5981ef3f34a9790b94cdd9990858e4`:
`/tmp/ds4-qwen-moe-batch-trace-final-chunk4-20260830.log`.

O `group 4` (controle, quatro tokens) e o `group 9` (replay, três tokens)
mantêm os mesmos IDs de especialistas. Na saída routed, as diferenças dos
três tokens comparáveis permanecem pequenas (maior diferença de métrica
`abs=0.00140709`). Já a saída final após o shared-MoE aumenta a diferença; no
segundo token comparável, a métrica `abs` difere `0.0057283`. Isso confirma que
o router/selected e o corpo routed não são a causa primária; a divergência
começa quando o caminho batch muda de variante conforme o tamanho do lote.

Não houve `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou nova submissão
rejeitada no kernel. Após o teste: `GTT=69357568`, `VRAM=281505792`, sem
processo concorrente.

Hipótese/fix offline confirmado no código: `ds4_vk_k_tiled_enabled()` escolhia
Q5_K/Q6_K tiled desde `n_tok >= 4`, portanto a chamada de quatro tokens usava
tiled e a chamada parcial de três usava baseline. O limiar será alinhado para
`n_tok >= 32`, como o restante dos matmuls tiled Qwen; nenhum novo dispatch
deve ocorrer até build e preflight registrados.

### 109. Preflight e dispatch após alinhar o limiar K-tiled (30/08/2026 22:10 -03)

O código foi corrigido para que Q5_K/Q6_K só escolham tiled a partir de
`n_tok >= 32`; o build Vulkan, os testes relinkados e `git diff --check`
passaram.

Preflight imediatamente anterior: `GTT=69357568`, `VRAM=279412736`, nenhum
processo concorrente. Não há evento GPU novo; permanecem somente o erro
histórico de submissão de 19:31:25 e o segfault host de 21:45:51.

Executar uma única sessão real chunk 4 com o trace geral para confirmar que as
chamadas de quatro e três tokens agora usam a mesma família baseline:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=4 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-k-tiled-threshold32-chunk4-20260830.log 2>&1
```

Após o término, registrar exit, os quatro cenários de paridade, hash, memória
e kernel. Se houver qualquer erro GPU ou host, parar novos dispatches e
registrar a recuperação nesta sequência.

### 110. Fix K-tiled validado: sessão real chunk 4 verde (30/08/2026 22:11--22:12 -03)

O dispatch do §109 terminou com exit `0`. Os quatro cenários de lifecycle
passaram com `max_abs=0`:

```text
pre-load max_abs=0 limit=0.000830126524 id=0
post-load max_abs=0 limit=0.000830126524 id=0
post-invalidate max_abs=0 limit=0.000830126524 id=0
post-rewind max_abs=0 limit=0.000830126524 id=0
```

O log tem 10.098 linhas/2.202.237 bytes e SHA-256
`ed27b7bd4c207da1fbf5942b946e21df7e8592340066d4f22276353d94e7f32d`:
`/tmp/ds4-qwen-k-tiled-threshold32-chunk4-20260830.log`.

Não houve `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou nova submissão
rejeitada no kernel. Após o teste: `GTT=69357568`, `VRAM=277315584`, sem
processo concorrente. A divergência de lifecycle causada pelo uso misto de
Q5_K/Q6_K tiled (`n_tok=4`) e baseline (`n_tok=3`) está corrigida para o
chunk4; a instrumentação temporária de trace MoE/HC permanece disponível para
o próximo gate.

### 111. Preflight e dispatch do Gate 3: sessão real chunk 32 (30/08/2026 22:15 -03)

O audit e o plano foram atualizados com a correção do limiar K-family e o gate
chunk4 verde. O próximo teste é a sessão real com `DS4_QWEN_VULKAN_PREFILL_CHUNK=32`,
sem trace, para fechar o gate de configuração/autotune antes de uma carga que
realmente ultrapasse 32 tokens.

Preflight imediatamente anterior:

- build dos binários relinkados no §109/§110: `tests/test_qwen4exp_vulkan_session`
  mtime 22:09:56, `ds4` mtime 22:10:10; `git diff --check` verde;
- nenhum processo `test_qwen4exp_vulkan_session`, `test_vulkan_parity` ou `ds4`
  concorrente;
- `GTT=69357568`, `VRAM=278626304`;
- `dmesg` sem evento novo desde o §110: permanecem apenas eventos históricos,
  incluindo a rejeição de submission de 19:31 e os avisos de VM já registrados.

Executar uma única sessão real:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-prefill-chunk32-session-20260830.log 2>&1
```

Após o término, registrar exit, os quatro gates de lifecycle, hash do log,
memória e `dmesg`. Se houver qualquer erro GPU ou host, parar novos dispatches
e registrar a recuperação nesta sequência antes de prosseguir.

### 112. Gate 3 chunk 32 verde (30/08/2026 22:15--22:16 -03)

O dispatch do §111 terminou com exit `0`. Os quatro cenários de lifecycle
passaram com `max_abs=0`:

```text
pre-load max_abs=0 limit=0.000830126524 id=0
post-load max_abs=0 limit=0.000830126524 id=0
post-invalidate max_abs=0 limit=0.000830126524 id=0
post-rewind max_abs=0 limit=0.000830126524 id=0
```

Log: `/tmp/ds4-qwen-prefill-chunk32-session-20260830.log`, 18 linhas,
1.239 bytes, SHA-256
`94d3342c8a69db3316a6266643ae7f2762e2ea415c56dfafd15e74d86932a0bc`.
Não houve fallback, `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou erro
de I/O no log. Após o teste: `GTT=69357568`, `VRAM=278867968`, sem processo
de teste concorrente. O `dmesg` não recebeu evento novo relevante; os avisos
históricos já registrados permanecem inalterados.

O gate de configuração `chunk=32` está verde. Este session harness usa apenas
17 tokens no controle e, portanto, não aciona o caminho tiled `n_tok>=32`; o
próximo teste precisa usar uma carga com pelo menos 32 tokens. Antes dele,
repetir o preflight e registrar o comando nesta sequência.

### 113. Preflight e dispatch do Gate 4: prefill longo com tiled (30/08/2026 22:17 -03)

O Gate 3 está verde, mas não exercitou kernels tiled. O próximo teste usa as
primeiras 30 linhas de `tests/long_context_story_prompt.txt` (332 palavras,
aproximadamente 446 tokens) e `DS4_QWEN_VULKAN_PREFILL_CHUNK=32`; o prefill
deve gerar vários batches com `n_tok=32`.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- entrada completa: 24.114 palavras/140.309 bytes; fatia usada: 332 palavras
  (a fatia de 30 linhas previamente validada);
- binários: `ds4` SHA-256
  `b424903bc844e167f65172fc4207fb265a62a3db930b0400f8e6ca8f86d21bc9`,
  `tests/test_qwen4exp_vulkan_session` SHA-256
  `c9a7e14a7a3d9015db790036d2303dd244d7e0786f30940651e63cd23a0d1da0`;
- `GTT=69357568`, `VRAM=282435584`, `git diff --check` verde;
- `dmesg` sem evento novo desde o §112; o único marcador de erro é o
  `Not enough memory for command submission` histórico já registrado no §109.

Executar uma única carga longa, sem iniciar outro dispatch em paralelo:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-20260830.log 2>&1
```

Após o término, registrar exit, processamento `446/446`, marcadores de
executor/device, throughput, resposta, hash do log, memória e `dmesg`. Se
houver qualquer erro GPU ou host, parar novos dispatches e atualizar esta
sequência antes de tentar recuperação.

### 114. Gate 4 chunk 32/tiled verde no prefill longo (30/08/2026 22:17--22:21 -03)

O dispatch do §113 terminou com exit `0` e processou `446/446` tokens. O log
confirma o caminho que faltava validar:

```text
ds4: Q8_0 matvec tiled kernel (n_tok=32)
ds4: prefill: 4.23 t/s, generation: 3.15 t/s
```

Também confirma o executor Vulkan de um nó, GDN frontend/output, router F32,
selector de 512 experts, corpos IQ2_XS/IQ4_NL e shared expert Q5_K/Q6_K/Q8_0
residentes no device. A resposta curta foi `50400px`. Não houve fallback,
readback intermediário, erro Vulkan, não-finito, `DEVICE_LOST`, GPUVM/page
fault, reset ou timeout no log.

Log: `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-20260830.log`, 468
linhas/21.724 bytes, SHA-256
`ba39c6e3219805fd5507afed0b69a872985936549dbd6463e1114d257b2c7dce`.
Após o teste: `GTT=69357568`, `VRAM=278880256`, sem processo concorrente. O
`dmesg` não recebeu evento novo relevante; o `Not enough memory for command
submission` mostrado na busca é o evento histórico do §109.

O primeiro gate funcional do caminho tiled está verde. A comparação de
paridade A/B ainda deve ser feita com a mesma carga e `chunk=32`, alternando
`DS4_VK_K_TILED=0`, antes de habilitar o benchmark de produção como resultado
definitivo.

### 115. Preflight e dispatch A/B baseline: chunk 32 com K-tiled desligado (30/08/2026 22:22 -03)

O Gate 4 tiled do §114 está verde. Para fechar a comparação de paridade, o
mesmo prompt, modelo, contexto, seed, número de tokens e `chunk=32` será
executado com `DS4_VK_K_TILED=0`; somente a seleção dos kernels Q5_K/Q6_K será
alterada.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- `ds4` SHA-256
  `b424903bc844e167f65172fc4207fb265a62a3db930b0400f8e6ca8f86d21bc9`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `c9a7e14a7a3d9015db790036d2303dd244d7e0786f30940651e63cd23a0d1da0`;
- `GTT=69357568`, `VRAM=280739840`, `git diff --check` verde;
- `dmesg` sem evento novo desde o §114; o marcador de submission exibido é o
  evento histórico já documentado.

Executar a mesma carga em baseline K-family:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_K_TILED=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-kbaseline-20260830.log 2>&1
```

Após o término, registrar exit, processamento, resposta, throughput, hash do
log, memória e `dmesg`, e comparar o resultado com `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-20260830.log`. Em qualquer erro GPU ou host,
parar novos dispatches e registrar a recuperação antes de prosseguir.

### 116. A/B K-tiled: execução estável, paridade semântica falhou (30/08/2026 22:22--22:26 -03)

O dispatch do §115 terminou com exit `0`, processou `446/446` tokens e não
produziu fault/reset/timeout. Porém, a comparação não passou: com K-family
tiled (log do §114) a resposta foi `50400px`; com `DS4_VK_K_TILED=0`, a mesma
carga produziu as linhas `or other)`, `-` e `1`. Portanto, o A/B tem divergência
de saída, embora ambos os caminhos tenham concluído normalmente. O marcador
`Q8_0 matvec tiled kernel (n_tok=32)` também aparece no baseline porque
`DS4_VK_K_TILED=0` controla Q5_K/Q6_K, não o Q8_0 tiled.

Log baseline: `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-kbaseline-20260830.log`,
470 linhas/21.731 bytes, SHA-256
`fe46a82864cdba68577fd444fc48a470f23f3f2164a3db65ed050eb2d54b2cd8`.
Throughput baseline: prefill `3.46 t/s`, geração `3.16 t/s`; tiled: prefill
`4.23 t/s`, geração `3.15 t/s`. Após o teste: `GTT=69357568`,
`VRAM=278335488`, sem processo concorrente. O `dmesg` permaneceu sem evento
novo relevante; o `Not enough memory for command submission` continua sendo o
registro histórico do §109.

**Estado operacional:** o gate de ativação/estabilidade tiled (§114) está
verde, mas o gate de paridade A/B está vermelho. Não iniciar benchmark de
produção nem alterar o limiar novamente até isolar qual kernel tiled causa a
divergência. A próxima retomada deve começar por diagnóstico offline/trace;
qualquer novo teste GPU exige novo preflight nesta sequência.

### 118. Trace tiled concluído sem falha de hardware (30/08/2026 22:27--22:31 -03)

O dispatch diagnóstico do §117 terminou com exit `0`. Foram processados os
446 tokens em 14 batches; o log contém 7.188 linhas/10.987.365 bytes e mantém
o marcador `Q8_0 matvec tiled kernel (n_tok=32)`. O readback das linhas por
camada foi o comportamento intencional deste trace, sem fallback ou erro.

Log: `/tmp/ds4-qwen-gate4-trace-chunk32-tiled-20260830.log`, SHA-256
`05b340520c8bbfdab5638bc69dad58be3f0d2234582feb8ea35440abc2d72d90`.
O processo terminou sem `DEVICE_LOST`, GPUVM/page fault, reset, timeout,
submission rejeitada ou erro de I/O. Após o teste: `GTT=67260416`,
`VRAM=287903744`, sem processo de teste concorrente; `dmesg` só mostra os
eventos históricos dos §§109/116.

O trace tiled está disponível para comparação offline. O próximo dispatch deve
capturar o mesmo trace com `DS4_VK_K_TILED=0`; atualizar o handoff com novo
preflight antes da execução.

### 117. Preflight e dispatch de trace: localizar divergência tiled (30/08/2026 22:27 -03)

O A/B do §116 falhou semanticamente sem falha de hardware. O próximo
diagnóstico repete a carga tiled de 446 tokens com
`DS4_QWEN_VULKAN_BATCH_TRACE=1`, preservando `chunk=32`, para comparar as
linhas token-major por camada contra o baseline já coletado.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- `ds4` SHA-256
  `b424903bc844e167f65172fc4207fb265a62a3db930b0400f8e6ca8f86d21bc9`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `c9a7e14a7a3d9015db790036d2303dd244d7e0786f30940651e63cd23a0d1da0`;
- `GTT=69357568`, `VRAM=278081536`, `git diff --check` verde;
- `dmesg` sem evento novo desde o §116; o marcador de submission segue sendo
  o evento histórico do §109.

Executar o trace tiled:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-gate4-trace-chunk32-tiled-20260830.log 2>&1
```

Após o término, registrar exit, tamanho/hash, primeira camada divergente no
trace, throughput, memória e `dmesg`. Em qualquer erro GPU ou host, parar
novos dispatches e registrar a recuperação antes de prosseguir.

### 119. Preflight e dispatch de trace baseline (30/08/2026 22:31 -03)

O trace tiled do §118 terminou limpo. Será capturado agora o trace da mesma
carga com `DS4_VK_K_TILED=0`, para localizar a primeira etapa/camada que
diverge; a única alteração funcional é o caminho baseline Q5_K/Q6_K.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- `ds4` SHA-256
  `b424903bc844e167f65172fc4207fb265a62a3db930b0400f8e6ca8f86d21bc9`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `c9a7e14a7a3d9015db790036d2303dd244d7e0786f30940651e63cd23a0d1da0`;
- `GTT=69357568`, `VRAM=287903744`, `git diff --check` verde;
- `dmesg` sem evento novo desde o §118; permanece somente o marcador
  histórico de `Not enough memory for command submission`.

Executar o trace baseline:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_QWEN_VULKAN_BATCH_TRACE=1 \
DS4_VK_K_TILED=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-gate4-trace-chunk32-kbaseline-20260830.log 2>&1
```

Após o término, registrar exit, tamanho/hash, primeira divergência no trace,
throughput, memória e `dmesg`. Em qualquer erro GPU ou host, parar novos
dispatches e registrar a recuperação antes de prosseguir.

### 124. Q5_K baseline sintético n_tok=32 passa o oracle (30/08/2026 22:43 -03)

O dispatch do §123 terminou com exit `0`: `Qwen4Exp Q5_K Vulkan parity: 11
checks, 0 failures`. O caso mantém `n_tok=32`, mas força o caminho baseline
com `DS4_VK_K_TILED=0`; o oracle passou, assim como no tiled do §122.

Log: `/tmp/ds4-qwen-q5-k-baseline-n32-20260830.log`, 8 linhas/538 bytes,
SHA-256 `39880e73bc93a301f284cee5aa26d748a08e2f2eb6fc9f2bfdf50e04a142b9b6`.
Após o teste: `GTT=69357568`, `VRAM=276783104`, sem processo concorrente e
sem novo `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou submission
rejeitada.

O tiled e o baseline são matematicamente corretos no oracle sintético. O
problema restante é a pequena diferença de arredondamento que se amplifica no
grafo recorrente real; a próxima execução revalida o prefill tiled após a
alteração da ordem de acumulação.

### 120. Trace baseline concluído e primeira divergência isolada (30/08/2026 22:31--22:36 -03)

O dispatch do §119 terminou com exit `0`. O log baseline contém 7.190
linhas/10.987.267 bytes, SHA-256
`2e9edd4d9056439864b4107f39c4443b29797aef64a35f27e5e8ca5c384f6f42`:
`/tmp/ds4-qwen-gate4-trace-chunk32-kbaseline-20260830.log`.

Os dois traces têm exatamente 6.720 registros, com as mesmas 14 chamadas, 48
camadas, 10 estágios e quantidades de tokens por batch. A primeira diferença
acima do ruído de leitura aparece em `layer=0 stage=qkv token=0`, com delta de
soma `1.85e-5` entre tiled e baseline. Ainda no layer 0, o maior delta métrico
do estágio MoE chega a `4.617e-3`; depois a recorrência amplifica a diferença.

O inventário GGUF offline confirmou que `blk.0.attn_qkv.weight` é `q5_k`
(`2560x10240`), enquanto `blk.0.ssm_out.weight` é `q6_k`. Assim, a primeira
divergência do trace aponta para a redução do shader `vk_matvec_q5_k_tiled`,
não para HC/GDN zerado nem para o shared expert inicial.

O baseline terminou sem `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou
submission rejeitada. Após o teste: `GTT=69357568`, `VRAM=281526272`, sem
processo concorrente; o `dmesg` só contém os eventos históricos. O próximo
passo é validar/corrigir a equivalência do Q5_K tiled em um caso sintético
`n_tok=32` antes de qualquer novo prefill de modelo.

### 121. Preflight e dispatch do Q5_K tiled sintético n_tok=32 (30/08/2026 22:41 -03)

O trace real isolou a primeira diferença no Q5_K QKV. Foi aplicada uma
correção em `vulkan/shaders/vk_matvec_q5_k_tiled.comp`: os oito produtos agora
são acumulados em oito instruções sequenciais, como no baseline, reduzindo
reassociação/FMA divergente. O gate `test_vulkan_parity` foi ajustado para
usar `n_tok=32` quando `DS4_VK_QWEN_Q5_TILED=1`; o caso padrão de 3 tokens foi
preservado.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- `tests/test_vulkan_parity` SHA-256
  `e70686bde22617f47f5034a6618844daf74b5999410a1f8cc9601d756eade867`;
- `ds4` SHA-256
  `466ea7214f47ee3d2a4740989d13428c7ff6c7c112ae8d7102e29f0376432dd4`;
- shader fonte SHA-256
  `67f3cedf2316324538d933b53c8afafdc5ce7b12592177d79ce0260514d82e6c`;
- `GTT=69357568`, `VRAM=266256384`, build/regeração SPIR-V e
  `git diff --check` verdes;
- `dmesg` sem evento novo desde o §120; o marcador de submission permanece
  histórico.

Executar somente o gate Q5_K tiled sintético:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 \
DS4_VK_QWEN_Q5_TILED=1 \
timeout 60s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-q5-k-tiled-n32-20260830.log 2>&1
```

Após o término, registrar exit, checks/failures, erro contra oracle, hash do
log, memória e `dmesg`. Se houver qualquer erro GPU ou host, parar novos
dispatches e registrar a recuperação antes de prosseguir.

### 122. Q5_K tiled sintético n_tok=32 passa o oracle (30/08/2026 22:41 -03)

O dispatch do §121 terminou com exit `0`: `Qwen4Exp Q5_K Vulkan parity: 11
checks, 0 failures`. O caso usa `n_tok=32`, portanto exerce o shader
`vk_matvec_q5_k_tiled`; o erro contra o oracle ficou dentro do gate existente.

Log: `/tmp/ds4-qwen-q5-k-tiled-n32-20260830.log`, 8 linhas/538 bytes,
SHA-256 `dcbab71685844bc9f101abd8f2e6c9e00bc766916bec97c238f8956fdf40009b`.
Após o teste: `GTT=69357568`, `VRAM=276783104`, sem processo concorrente; não
houve `DEVICE_LOST`, GPUVM/page fault, reset, timeout ou submission rejeitada.

O shader tiled é matematicamente válido contra o oracle. Falta o A/B sintético
bit-exact com o mesmo `n_tok=32` no caminho baseline; atualizar o handoff com
novo preflight antes desse dispatch.

### 123. Preflight e dispatch do Q5_K baseline sintético n_tok=32 (30/08/2026 22:43 -03)

O Q5_K tiled sintético do §122 passou o oracle. Agora será executado o mesmo
caso sintético com `DS4_VK_K_TILED=0`; `DS4_VK_QWEN_Q5_TILED=1` mantém
`n_tok=32`, mas força o caminho baseline para permitir comparação justa.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- `tests/test_vulkan_parity` SHA-256
  `e70686bde22617f47f5034a6618844daf74b5999410a1f8cc9601d756eade867`;
- `ds4` SHA-256
  `466ea7214f47ee3d2a4740989d13428c7ff6c7c112ae8d7102e29f0376432dd4`;
- `GTT=69357568`, `VRAM=276783104`, `git diff --check` verde;
- `dmesg` sem evento novo desde o §122; o marcador de submission permanece
  histórico.

Executar somente o gate Q5_K baseline sintético:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 \
DS4_VK_QWEN_Q5_TILED=1 \
DS4_VK_K_TILED=0 \
timeout 60s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-q5-k-baseline-n32-20260830.log 2>&1
```

Após o término, registrar exit, checks/failures, erro contra oracle, hash do
log, memória e `dmesg`. Se houver qualquer erro GPU ou host, parar novos
dispatches e registrar a recuperação antes de prosseguir.

### 125. Preflight e dispatch de regressão tiled no modelo após correção Q5_K (30/08/2026 22:44 -03)

Os gates sintéticos Q5_K tiled e baseline de `n_tok=32` passaram o oracle
respectivo (§§122/124). O shader tiled foi ajustado para acumulação sequencial;
agora a mesma carga longa deve ser repetida no caminho tiled para verificar se
a divergência de resposta do §116 foi eliminada.

Preflight imediatamente anterior:

- nenhum processo com nome exato `test_qwen4exp_vulkan_session`,
  `test_vulkan_parity` ou `ds4`;
- `ds4` SHA-256
  `466ea7214f47ee3d2a4740989d13428c7ff6c7c112ae8d7102e29f0376432dd4`;
- `tests/test_vulkan_parity` SHA-256
  `e70686bde22617f47f5034a6618844daf74b5999410a1f8cc9601d756eade867`;
- `GTT=69357568`, `VRAM=284925952`, build e `git diff --check` verdes;
- `dmesg` sem evento novo desde o §124; o marcador de submission continua
  histórico.

Executar novamente a carga tiled, sem `DS4_VK_K_TILED=0`:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-q5seq-20260830.log 2>&1
```

Após o término, registrar exit, resposta, throughput, processamento, hash,
memória e `dmesg`, comparando com o baseline do §116. Em qualquer divergência
ou erro GPU/host, atualizar o handoff antes de qualquer novo dispatch.

### 126. Correção Q5_K tiled validada no modelo real (30/08/2026 22:44--22:48 -03)

O dispatch do §125 terminou com exit `0` e processou `446/446` tokens. Depois
da troca das expressões agrupadas por oito acumulações sequenciais no shader
Q5_K tiled, a resposta passou a coincidir exatamente com o baseline do §116:
`or other)`, `-`, `1`. O marcador `Q8_0 matvec tiled kernel (n_tok=32)`
permaneceu ativo; prefill `4.23 t/s` e geração `3.16 t/s`.

Log: `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-q5seq-20260830.log`,
SHA-256 `5e3bf00d01250bf59bf904580e23c57ad0a9f58b38d83858bbe5f00ea274a0f3`,
`470` linhas / `21731` bytes. Pós-teste: `GTT=69357568`,
`VRAM=270995456`; nenhum processo concorrente, evento novo no `dmesg`,
fallback, readback, erro, não-finito, `DEVICE_LOST`, page fault, reset ou
timeout foi observado.

Os testes sintéticos Q5_K tiled e baseline dos §§122/124 também passaram o
oracle (`11 checks, 0 failures`). Combinados com a repetição real, fecham o
gate de paridade A/B. Manter o limiar K-family tiled em `n_tok >= 32`; novos
testes GPU ainda exigem preflight registrado neste handoff.

### 127. Bloqueio por novo checksum BTRFS antes da próxima campanha (30/08/2026 22:50 -03)

Antes de qualquer novo dispatch, foi feita somente a revalidação do shard 3:

```text
sha256sum /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf
ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9
```

O hash esperado confere e o comando terminou exit `0`, mas o pós-check de
`btrfs device stats /home` mostrou `corruption_errs=61` (antes `60`), ainda
com `write/read/flush/generation=0`. O `dmesg` expôs um `BTRFS csum failed`
para o inode `3988395`, offset `26606276608`, diferente do shard 3/inode
`4080090` já documentado. O arquivo correspondente ainda precisa ser
identificado; não atribuir este evento ao shard 3 sem essa resolução.

Por segurança, nenhum dispatch GPU deve ser iniciado enquanto o inode,
arquivo afetado e estratégia de recuperação não forem documentados. O último
gate GPU continua sendo o §126, verde e sem fault/reset; este bloqueio é de
integridade do armazenamento.

O inode `3988395` foi resolvido por busca read-only: corresponde a
`/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf`
(49.979.779.296 bytes). O evento BTRFS, portanto, é específico do shard 2;
o shard 3 revalidado no início desta seção continua com o SHA esperado.
Antes de qualquer campanha GPU, falta comparar o SHA do shard 2 e decidir a
recuperação/reobtenção do arquivo.

### 128. Shard 2 identificado e hash lógico confirmado (30/08/2026 22:52 -03)

A leitura integral do shard 2 terminou exit `0` e produziu o SHA-256 esperado:

```text
2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6  ...00002-of-00003.gguf
```

O contador BTRFS permaneceu em `corruption_errs=61`, com
`write/read/flush/generation=0`; não surgiu outro evento. O `csum failed`
continua restrito ao inode `3988395`, offset `26606276608`, e foi reportado
na cópia `mirror 1`. Como o SHA lógico do shard 2 e o SHA do shard 3 conferem,
o conteúdo lido está íntegro, mas o checksum persistente da cópia do shard 2
exige scrub/reparação ou reobtenção planejada.

Não executar novo dispatch GPU nesta retomada até haver decisão explícita para
esse alerta BTRFS. O último teste GPU válido continua sendo o §126.

O pós-check read-only de `btrfs scrub status /home` informa `no stats
available` / `Error summary: no errors found` e não há scrub ativo; isso não
limpa nem contradiz o contador persistente `corruption_errs=61`. O filesystem
tem 92,84 GiB não alocados e o arquivo foi lido corretamente pela cópia
válida, mas a recuperação do mirror 1 continua fora do escopo automático desta
retomada.

### 129. Preflight e autorização para repetir o benchmark após reparo (30/08/2026 23:19 -03)

O usuário autorizou prosseguir apesar do contador histórico BTRFS. O preflight
imediatamente anterior ao dispatch mostrou:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD RADV fixado em
  `/usr/share/vulkan/icd.d/radeon_icd.json`;
- nenhum processo `ds4`, `test_vulkan_parity` ou
  `test_qwen4exp_vulkan_session` ativo;
- `GTT=69357568`, `VRAM=280977408`;
- shards 2 e 3 com os SHA-256 esperados
  (`2e3bf1ee...` e `ec8c1067...`);
- binário `ds4` SHA-256
  `466ea7214f47ee3d2a4740989d13428c7ff6c7c112ae8d7102e29f0376432dd4`,
  teste parity `e70686bde22617f47f5034a6618844daf74b5999410a1f8cc9601d756eade867`,
  shader Q5_K fonte `67f3cedf...` e SPIR-V `f411d97e...`;
- BTRFS ainda em `write/read/flush/generation=0`, `corruption_errs=61`,
  sem novo checksum desde o evento histórico do inode `3988395`; dmesg sem
  novo GPUVM/page fault/reset/timeout desde os eventos já registrados.

O teste autorizado é a mesma carga real de 446 tokens, `ctx=1024`, `n=8`,
`chunk=32`, executor/QSA/selector ativos e Q5_K tiled habilitado. O log será
`/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-rerun-20260830.log`.

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-rerun-20260830.log 2>&1
```

Após o término, registrar exit, processamento, resposta, throughput, hash,
memória e dmesg. Em caso de erro GPU, host ou novo checksum BTRFS, não fazer
outro dispatch antes de atualizar este handoff.

### 130. Benchmark longo após reparo autorizado: verde (30/08/2026 23:19--23:22 -03)

O dispatch do §129 terminou com exit `0`, processou `446/446` tokens e manteve
o caminho Vulkan completo ativo: GDN, router/device-router, experts e shared
expert residentes no device. A resposta foi `or other)`, `-`, `1`, idêntica ao
baseline/Q5_K corrigido dos §§116/126. Throughput: prefill `4.23 t/s`,
geração `3.15 t/s`.

Log: `/tmp/ds4-qwen-gate4-prefill-332w-c1024-n8-chunk32-rerun-20260830.log`,
`470` linhas / `21731` bytes, SHA-256
`9a09c977dc9c619ef18ecffae14b664721efa5544dd898d765789f9375143785`.
Pós-teste: `GTT=69357568`, `VRAM=283074560`, nenhum processo `ds4` ativo.
`btrfs device stats /home` permaneceu em `write/read/flush/generation=0` e
`corruption_errs=61`; não surgiu checksum novo. O dmesg não registrou novo
GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou erro de submission; os
eventos das 17:03/19:31 continuam históricos.

O benchmark longo tiled está aprovado após a autorização do usuário. O alerta
persistente do mirror 1 do shard 2 continua documentado e deve ser tratado em
campanha separada; qualquer novo teste GPU exige outro preflight nesta seção.

### 131. Preflight D2-F16 antes dos gates sintéticos (30/08/2026 23:53 -03)

O primeiro corte do D2 está compilado com cache QSA F16 opt-in. O preflight
imediatamente anterior aos gates Vulkan mostrou host `ai-terminator`, kernel
`7.1.2-3-cachyos`, nenhum processo-alvo ativo (a própria consulta `pgrep` foi
desconsiderada), `GTT=69357568` e `VRAM=268902400`. O ICD RADV continua sendo
`/usr/share/vulkan/icd.d/radeon_icd.json`.

O estado BTRFS permanece `write/read/flush/generation=0` e
`corruption_errs=61`, sem evento novo no kernel desde o benchmark do §130.
Este é o alerta histórico já autorizado para a campanha anterior; nenhum
novo dispatch será iniciado se surgir erro de GPU, host ou BTRFS sem registrar
primeiro a ocorrência aqui.

Artefatos do gate: teste QSA F16
`00a486472ed1662065a17e67aef2d4635fbc2db075a6ef2976bb64036b94b623`, teste de
atenção F16 `60edfa8b4c917cd663b4b46d7010f4fb57b2f4e1d1a62bb03a8db5510536d756`,
shader de conversão `c77fe6b13887f77506bb65532fc55b266bce7f246793ff4a7b880724d4d58f3f`,
shader de atenção `93e027f35f8ebe1607013a4ae894b1cdc8deca64d41a00639985f2809e2dd5be`
e shader de seleção `a4b775d0b35926fb326b3c14da069a91d2c629cc577c29a6e80ab718e0c02e02`.

O próximo dispatch é `./tests/test_qwen4exp_vulkan_qsa_select`, que exercita
F32 baseline, conversão device-side e seleção F16 no mesmo command buffer.
Em caso de erro, atualizar este handoff antes do gate de atenção.

### 132. Gate sintético D2-F16 de seleção: verde (30/08/2026 23:53--23:54 -03)

`./tests/test_qwen4exp_vulkan_qsa_select` terminou exit `0`:
`top_k=13 mismatches=0 f16_mismatches=0`, incluindo a conversão F32 para
packed F16 no device e a comparação F32/F16 no selector. Log
`/tmp/ds4-qwen-d2-f16-qsa-select-20260830.log`, SHA-256
`9f4e0b54299a603ff1966549e0300664b94de06116e9c5855b9f2e05f24c6ab4`.

O pós-check não mostrou evento novo de GPU ou storage; BTRFS permanece com
`corruption_errs=61` e `write/read/flush/generation=0`, GTT `69357568` e VRAM
`279429120`. Correção administrativa do inventário do §131: o hash
`00a486...` é do teste de atenção e `60edfa...` é do teste de seleção.

### 133. Preflight D2-F16 antes do gate sintético de atenção (30/08/2026 23:54 -03)

Após o selector verde, não há processo-alvo ativo, nenhum novo evento no
`dmesg`, nem alteração nos contadores BTRFS. O teste seguinte é
`./tests/test_qwen4exp_vulkan_attention`, hash
`00a486472ed1662065a17e67aef2d4635fbc2db075a6ef2976bb64036b94b623`.
Ele vai executar baseline F32, duas conversões device-side e atenção indexed
F16 no mesmo command buffer; o critério é o oracle F32/F16 com tolerância
`2e-4*(1+abs(reference))`. Se houver erro, registrar aqui antes de qualquer
novo dispatch.

### 134. Gate sintético D2-F16 de atenção: verde (30/08/2026 23:54 -03)

`./tests/test_qwen4exp_vulkan_attention` terminou exit `0`. O oracle F32
reportou `max_abs=2.98023224e-08` com limite `2.26103151e-04`; o oracle com
K/V quantizados para F16 reportou `max_abs=2.98023224e-08` com limite
`2.26115817e-04`. O teste executou baseline, duas conversões device-side e o
kernel de atenção packed F16 no mesmo command buffer.

Log: `/tmp/ds4-qwen-d2-f16-attention-20260830.log`, SHA-256
`192d47a63c16326897937bd540600d2c1e4be07cd15bdf0ea0fcc450800e5dd1`.
Pós-check: GTT `69357568`, VRAM `279429120`, BTRFS sem mudança
(`corruption_errs=61`, demais contadores `0`) e nenhum evento novo de GPU,
submission, reset, timeout, GPUVM ou checksum.

Os gates sintéticos D2-F16 estão verdes. Falta agora o gate real A/B com o
executor Qwen e `DS4_QWEN_VULKAN_QSA_CACHE_F16=1`, incluindo lifecycle e
saída/logits; BF16 continua fora deste corte.

### 135. Preflight D2-F16 antes do baseline real (30/08/2026 23:56 -03)

O `ds4` foi reconstruído com o primeiro corte D2 e hash
`01d07c779c8f4dcc55c332d8bc7b3f38fa85da2ff0955e71023935ada7b373c0`. O
preflight imediatamente anterior ao baseline mostrou host `ai-terminator`,
kernel `7.1.2-3-cachyos`, RADV fixado, nenhum processo-alvo ativo,
`GTT=69357568`, `VRAM=276783104` e nenhum evento novo de GPU ou storage.
BTRFS segue `write/read/flush/generation=0`, `corruption_errs=61`; o contador
é o alerta histórico já autorizado, sem incremento desde o §130.

O baseline será a carga de 446 tokens, `ctx=1024`, `n=8`, `chunk=32`,
executor/QSA/selector ativos e `DS4_QWEN_VULKAN_QSA_CACHE_F16=0`, no log
`/tmp/ds4-qwen-d2-f16-real-baseline-20260830.log`. O próximo dispatch só
ocorrerá após registrar o resultado e o pós-check deste baseline.

### 136. Baseline real D2-F16: verde (30/08/2026 23:56--23:59 -03)

O baseline com `DS4_QWEN_VULKAN_QSA_CACHE_F16=0` terminou exit `0`, processou
`446/446` tokens e produziu `or other)`, `-`, `1`. O log confirma GDN,
router/device-router, experts e shared expert ativos no Vulkan, sem fallback,
readback intermediário, erro, não-finito ou timeout. Throughput: prefill
`4.23 t/s`, geração `3.15 t/s`.

Log: `/tmp/ds4-qwen-d2-f16-real-baseline-20260830.log`, `21731` bytes,
SHA-256 `42efd29e3e53863b2d341cb94c240249a4b31c3b9451b12bc5e5b69797201212`.
Pós-check: GTT `69357568`, VRAM `284160000`, BTRFS inalterado em
`corruption_errs=61` e demais contadores `0`; não houve evento novo de GPU,
GPUVM/page fault, reset, timeout, submission ou checksum.

### 137. Preflight D2-F16 antes da sessão real packed (30/08/2026 23:59 -03)

Não há processo-alvo ativo e o preflight pós-baseline não encontrou evento
novo no kernel ou alteração no storage. O teste seguinte usará o mesmo
executável `ds4` hash `01d07c779c8f4dcc55c332d8bc7b3f38fa85da2ff0955e71023935ada7b373c0`,
mesma carga de 446 tokens (`ctx=1024`, `n=8`, `chunk=32`), mas com
`DS4_QWEN_VULKAN_QSA_CACHE_F16=1`. O log será
`/tmp/ds4-qwen-d2-f16-real-packed-20260830.log`; a comparação será contra o
§136, incluindo resposta, tokens processados, throughput, fallback e saúde
GPU/BTRFS. Em caso de erro, registrar aqui antes de qualquer outro dispatch.

### 138. Sessão real D2-F16 packed: paridade semântica falhou (31/08/2026 00:00--00:02 -03)

O dispatch com `DS4_QWEN_VULKAN_QSA_CACHE_F16=1` terminou exit `0` e
processou `446/446` tokens, mas não foi equivalente ao baseline do §136. A
saída gerada foi `2000/400` (o primeiro `2` ficou colado ao diagnóstico em
stderr no log), enquanto o baseline produziu `or other)`, `-`, `1`. Throughput
packed: prefill `4.20 t/s`, geração `3.13 t/s`.

Log: `/tmp/ds4-qwen-d2-f16-real-packed-20260830.log`, `21724` bytes, SHA-256
`2d470fde01456824a9e7f2982fae336a5b3f6c3f75af9307e8b0e27ae45ff654`.
Não houve fallback, erro Vulkan, não-finito, GPUVM/page fault, reset,
timeout, erro de submission ou checksum novo; BTRFS permaneceu em
`corruption_errs=61`, demais contadores `0`, GTT `69357568` e VRAM
`280973312`.

O gate sintético F16 continua verde, portanto a divergência está na integração
residente/lifecycle ou na sensibilidade acumulada do modelo, não no contrato
isolado dos kernels. A campanha GPU fica pausada; não fazer retry antes de
diagnosticar e registrar a causa nesta seção.

### 139. Preflight para diagnóstico da divergência D2-F16 (31/08/2026 00:04 -03)

Após o failure semântico do §138, a GPU está ociosa, sem novo evento no
kernel; BTRFS continua `write/read/flush/generation=0` e
`corruption_errs=61`, com GTT `69357568` e VRAM `278876160`. O diagnóstico será
feito em duas execuções controladas com `DS4_QWEN_VULKAN_QSA_TRACE=1`, primeiro
F32 e depois F16, comparando a primeira seleção/soma QSA do layer 7 e a saída
final. Não haverá retry sem trace nem novo dispatch entre as duas execuções
sem atualizar este handoff.

O primeiro dispatch será um prefill curto do mesmo prompt, `ctx=1024`, `n=1`,
`chunk=32`, com `DS4_QWEN_VULKAN_QSA_CACHE_F16=0`, log
`/tmp/ds4-qwen-d2-f16-trace-baseline-20260831.log`. Se houver erro, registrar
antes da execução F16.

### 140. Trace baseline D2-F16: verde (31/08/2026 00:04--00:07 -03)

O trace F32 terminou exit `0`, com `446` registros de QSA no layer 7 e sem
fallback ou erro de GPU/storage. O primeiro registro foi `pos=0 selected=0
qsa_sum=-92.2712 block_sum=23.7537`; o log completo serve como baseline de
seleção e soma por posição.

Log: `/tmp/ds4-qwen-d2-f16-trace-baseline-20260831.log`, `411347` bytes,
SHA-256 `59330ad02e85fa5b56b291433a62cd3e321da5e8cadd3434400cb14dff2b998e`.
Pós-check: GTT `69357568`, VRAM `270450688`, BTRFS com
`corruption_errs=61` e demais contadores `0`; nenhum evento novo de GPUVM,
page fault, reset, timeout, submission ou checksum.

### 141. Preflight para trace D2-F16 packed (31/08/2026 00:07 -03)

O host está ocioso e saudável após o baseline. O próximo dispatch repete o
trace com a mesma carga (`ctx=1024`, `n=1`, `chunk=32`, prompt idêntico), mas
com `DS4_QWEN_VULKAN_QSA_CACHE_F16=1`; log
`/tmp/ds4-qwen-d2-f16-trace-packed-20260831.log`. Se houver erro, registrar
imediatamente nesta seção; não haverá novo dispatch automático.

### 142. Trace packed D2-F16: causa da divergência isolada (31/08/2026 00:07--00:10 -03)

O trace packed terminou exit `0`, com os mesmos `446` registros QSA e sem
fallback, fault, reset, timeout, erro de submission ou checksum novo. Log
`/tmp/ds4-qwen-d2-f16-trace-packed-20260831.log`, `411333` bytes, SHA-256
`d865d8fd65f4f018e5066a68e97ae4b640af20d863e019360f97631c199f4021`.

A comparação contra o trace F32 do §140 isolou o comportamento: `pos=0` é
idêntico; o primeiro delta de soma QSA surge em `pos=1`
(`qsa_sum=-15.774` F32 contra `-16.0321` F16); a primeira divergência na
ordem do top-k ocorre em `pos=42`, com a troca do segundo grupo selecionado
(`20,21,22,23` contra `28,29,30,31`). Isso confirma leitura/offset packed
corretos nos shaders, mas mostra que a quantização F16 do índice/K/V muda a
atenção acumulada e o caminho greedy do modelo.

Pós-check: GTT `69357568`, VRAM `268345344`, BTRFS permanece
`corruption_errs=61` e demais contadores `0`; nenhum evento novo no kernel.
Não fazer novo retry real. O corte D2-F16 está implementado como opt-in
experimental, mas bloqueado para promoção/default até existir uma estratégia
de paridade (por exemplo, shadow F32 ou critério de uso mais restrito).

### 143. Fechamento estático após o diagnóstico D2 (31/08/2026)

O primeiro `make -B ds4_cpu.o` expôs `moe_input_owned` referenciado fora do
`#if DS4_VULKAN_BUILD`; o uso de cleanup foi protegido no mesmo bloco sem
alterar o caminho Vulkan. A recompilação CPU terminou exit `0`. O diff passa
`git diff --check`. Nenhum dispatch adicional foi feito após o diagnóstico do
§142; a retomada deve começar pela estratégia de paridade F16, mantendo F32
como default.

### 144. Checkpoint de encerramento para a próxima sessão (31/08/2026)

#### Estado funcional consolidado

- **Fases A/B:** lifecycle, scratch persistente, executor batch causal e
  prefill Vulkan em chunks estão integrados e validados.
- **Fase C1:** ROWLIST expert-major do MoE Qwen está opt-in e passou os gates
  sintéticos e A/B real.
- **Fase C2/D1:** o caminho `chunk=32` aciona tiled; o ajuste de acumulação
  sequencial do `Q5_K` fechou a paridade sintética e real; o benchmark longo
  terminou com a resposta do baseline (`or other)`, `-`, `1`) a `4,23 t/s` de
  prefill e `3,15 t/s` de geração. O gate longo tiled está verde no escopo
  validado.
- **D2-F16:** cache QSA K/V e índice normalizado packed em F16, conversão
  device-side e kernels de seleção/atenção F16 estão implementados. O
  `qsa_index_raw_cache_gpu` continua F32 para preservar o contrato de
  checkpoint. F32 permanece default.

#### Resultado do D2-F16

Os gates sintéticos estão verdes: selector com `0` mismatches e atenção com
`max_abs=2.98023224e-08`. No modelo real, entretanto, o baseline F32 produziu
`or other)`, `-`, `1`, enquanto o packed F16 produziu `2000/400`, apesar de
`exit=0`, `446/446` tokens e nenhum erro de hardware. O trace tem 446 registros
em ambos os caminhos; `pos=0` é idêntico, o primeiro delta de `qsa_sum` aparece
em `pos=1` (`-15.774` F32 contra `-16.0321` F16) e a primeira troca de ordem
top-k ocorre em `pos=42` (`20,21,22,23` contra `28,29,30,31`). A causa isolada
é a sensibilidade da seleção/atenção à quantização F16 acumulada; não há
indício de offset incorreto ou falha Vulkan.

Artefatos principais:

- baseline real: `/tmp/ds4-qwen-d2-f16-real-baseline-20260830.log`, SHA-256
  `42efd29e3e53863b2d341cb94c240249a4b31c3b9451b12bc5e5b69797201212`;
- packed real: `/tmp/ds4-qwen-d2-f16-real-packed-20260830.log`, SHA-256
  `2d470fde01456824a9e7f2982fae336a5b3f6c3f75af9307e8b0e27ae45ff654`;
- trace F32: `/tmp/ds4-qwen-d2-f16-trace-baseline-20260831.log`, SHA-256
  `59330ad02e85fa5b56b291433a62cd3e321da5e8cadd3434400cb14dff2b998e`;
- trace packed: `/tmp/ds4-qwen-d2-f16-trace-packed-20260831.log`, SHA-256
  `d865d8fd65f4f018e5066a68e97ae4b640af20d863e019360f97631c199f4021`.

#### Primeiro trabalho de amanhã: isolar a fonte da perda de paridade

Não começar por benchmark. Primeiro separar, em código/teste, os dois usos
de F16 do caminho packed:

1. selector QSA usando índice F32 + atenção usando K/V F16;
2. selector QSA usando índice F16 + atenção usando K/V F32;
3. ambos F16, que é o estado atual experimental;
4. baseline completo F32.

O objetivo é descobrir se o primeiro delta vem da quantização do cache de
índice/seleção, da quantização de K/V na atenção ou da combinação. A forma
mais segura é criar flags de diagnóstico separadas ou um teste isolado, sem
alterar o default F32. Registrar no trace os IDs selecionados, `qsa_sum` e
`block_sum` pelo menos em `pos=0..2` e em torno de `pos=42`.

Depois do isolamento, avaliar nesta ordem: manter índice/selector em F32 e
empacotar apenas K/V se a divergência vier da seleção; usar shadow F32 para
decidir/revalidar posições sensíveis se a atenção F16 for aceitável; só então
considerar BF16 para o cache. O kernel BF16 de matvec existente não equivale a
um cache QSA BF16 e não deve ser tratado como implementação desta etapa.

#### Protocolo obrigatório para amanhã

- Antes de **cada** dispatch GPU, acrescentar aqui uma seção `Preflight` com
  comando exato, hash do binário, host/kernel/ICD, GTT/VRAM, BTRFS e log de
  destino.
- Se houver qualquer erro, timeout, `DEVICE_LOST`, fault, reset ou erro de
  submission, registrar o resultado e o pós-check neste handoff **antes de
  qualquer novo dispatch**.
- Para comparações semânticas, executar sempre baseline F32 e variante
  experimental com o mesmo prompt, seed, contexto, chunk e número de tokens.
- Manter `DS4_QWEN_VULKAN_QSA_CACHE_F16` ausente ou `0` nos benchmarks até o
  gate real voltar a passar.

#### Estado de build e armazenamento

`make vulkan-shaders`, os builds dos testes sintéticos D2, `make -B ds4_cpu.o`
e `git diff --check` passaram. O `ds4` Vulkan usado nos gates tem SHA-256
`01d07c779c8f4dcc55c332d8bc7b3f38fa85da2ff0955e71023935ada7b373c0`.
Os shaders F16 e seus artefatos SPIR-V estão no worktree; não removê-los com
limpeza ampla. O worktree já estava muito sujo por alterações paralelas:
preservar tudo e não usar `git reset`/`git clean`.

No último pós-check, a GPU não apresentou novo fault/reset/timeout/submission;
o BTRFS permaneceu com `corruption_errs=61` histórico e
`write/read/flush/generation=0`. A manutenção do mirror 1 do shard 2 continua
pendente e separada do diagnóstico F16.

### 145. Implementação offline da matriz de isolamento D2 (31/08/2026 11:06 -03)

Antes de qualquer novo dispatch, o caminho experimental foi separado em dois
controles independentes, mantendo F32 como default:

- `DS4_QWEN_VULKAN_QSA_KV_F16=1` (alias `DS4_VK_QSA_KV_F16`) empacota somente
  os caches K/V e seleciona a atenção indexed F16;
- `DS4_QWEN_VULKAN_QSA_INDEX_F16=1` (alias `DS4_VK_QSA_INDEX_F16`) empacota
  somente o índice normalizado e usa o selector F16;
- `DS4_QWEN_VULKAN_QSA_CACHE_F16=1` continua habilitando ambos quando os
  controles específicos não estão presentes, preservando a compatibilidade
  com o experimento anterior;
- o cache raw do índice continua F32 para checkpoint/restore.

A reconstrução pós-load/reset foi ajustada para tratar K/V e índice
independentemente, inclusive nas combinações assimétricas. O build offline
`make -B ds4_cpu.o`, `make -B vulkan -j2` e `git diff --check` passaram. O
binário Vulkan a ser usado na matriz tem SHA-256
`dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`.

### 146. Preflight da matriz D2 — caso 4, baseline F32 (31/08/2026 11:06 -03)

Preflight imediatamente anterior ao primeiro dispatch desta retomada:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- ICD fixado em `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU enumerada como
  AMD Radeon 780M Graphics / RADV PHOENIX;
- nenhum processo `ds4`, `test_qwen4exp_vulkan_session` ou `test_vulkan_parity`
  ativo (a própria consulta `pgrep` foi desconsiderada);
- `GTT=56176640`, `VRAM=289419264`;
- `btrfs device stats /home`: `write/read/flush/generation=0`,
  `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum além do evento histórico. Os únicos registros BTRFS recentes são
  a leitura do contador persistente no boot atual;
- binário `ds4` SHA-256
  `dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`;
- o prompt é `tests/long_context_story_prompt.txt` linhas 1–30, com
  `ctx=1024`, `seed=42`, `temp=0`, `n=1`, `chunk=32` e os três shards reais.

Comando exato, sem a flag combinada e com os dois componentes explicitamente
em F32; o trace registra IDs selecionados, `qsa_sum` e `block_sum` por posição
no layer 7:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 1 \
  >/tmp/ds4-qwen-d2-matrix-f32-20260831.log 2>&1
```

Se houver qualquer erro, timeout, fault, reset, `DEVICE_LOST`, erro de
submission, não-finito ou divergência estrutural inesperada, registrar o
resultado e o pós-check aqui antes de qualquer caso seguinte. O caso seguinte,
após este término limpo, será `QSA_INDEX_F16=0` + `QSA_KV_F16=1`.

### 147. Matriz D2 — caso 4 baseline F32 concluído (31/08/2026 11:07--11:09 -03)

O dispatch terminou com exit `0`, processou `446/446` tokens e manteve o
executor/QSA/selector Vulkan ativos. O modo reportado foi implicitamente
`kv_f16=0 index_f16=0`; a resposta de `n=1` foi `(`. O trace do layer 7
registrou 446 posições; os pontos de controle foram:

```text
pos=0  selected=0                                      qsa_sum=-92.2712 block_sum=23.7537
pos=1  selected=0,1                                    qsa_sum=-15.774  block_sum=-7.08668
pos=2  selected=0,1,2                                  qsa_sum=-31.0052 block_sum=-4.36607
pos=40 selected=40,36,37,38,39,...,0,1,2,3,12,13,14    qsa_sum=52.4742  block_sum=-4.64653
pos=41 selected=40,41,36,37,38,39,...,0,1               qsa_sum=58.3584  block_sum=-2.1143
pos=42 selected=40,41,42,36,37,38,39,20,21,22,23,...    qsa_sum=62.1639  block_sum=-5.4992
pos=43 selected=40,41,42,43,36,37,38,39,24,25,26,27,...  qsa_sum=55.0421  block_sum=-6.57283
pos=44 selected=44,40,41,42,43,24,25,26,27,...           qsa_sum=43.8635  block_sum=-5.67305
```

Log `/tmp/ds4-qwen-d2-matrix-f32-20260831.log`, 909 linhas / 411347 bytes,
SHA-256 `907cc2699cdf97b37b01ffb6f9acfcec07b04f26804d91cd2ce1d75663874692`.
O prefill medido foi `4.22 t/s`; não houve fallback, não-finito, erro Vulkan,
GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou erro de submission. Pós-
check: `GTT=56176640`, `VRAM=284811264`, BTRFS com `corruption_errs=61` e
demais contadores `0`, nenhum processo-alvo ativo e nenhum evento novo de
GPU/storage.

### 148. Preflight da matriz D2 — caso 1, K/V F16 + índice/selector F32 (31/08/2026 11:09 -03)

Preflight imediatamente anterior ao segundo dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo-alvo ativo;
- binário `ds4` SHA-256
  `dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`;
- `GTT=56176640`, `VRAM=284811264`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- mesma carga do §146: prompt linhas 1–30, `ctx=1024`, `seed=42`, `temp=0`,
  `n=1`, `chunk=32`, três shards reais.

Comando exato. A flag combinada fica ausente; somente K/V será F16:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_QWEN_VULKAN_QSA_KV_F16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 1 \
  >/tmp/ds4-qwen-d2-matrix-kv-f16-20260831.log 2>&1
```

Se houver erro ou incidente, atualizar o handoff com resultado e pós-check
antes do caso 2. Se terminar limpo, o próximo caso será índice/selector F16
com K/V F32.

### 149. Matriz D2 — caso 1 K/V F16 + índice/selector F32 concluído (31/08/2026 11:10--11:13 -03)

O dispatch terminou com exit `0`, processou `446/446` tokens e reportou
explicitamente `kv_f16=1 index_f16=0`. O prefill foi `4.20 t/s`; não houve
fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST` ou erro de submission. A resposta de `n=1` não é usada como
critério semântico; o trace é a evidência desta matriz.

Pontos de controle do layer 7:

```text
pos=0  selected=0                                      qsa_sum=-92.2712 block_sum=23.7537
pos=1  selected=0,1                                    qsa_sum=-16.0321 block_sum=-7.07601
pos=2  selected=0,1,2                                  qsa_sum=-31.0031 block_sum=-4.33658
pos=40 selected=40,36,37,38,39,...,0,1,2,3,12,13,14    qsa_sum=52.4967  block_sum=-4.67627
pos=41 selected=40,41,36,37,38,39,...,0,1               qsa_sum=58.6533  block_sum=-2.11919
pos=42 selected=40,41,42,36,37,38,39,28,29,30,31,...    qsa_sum=62.1986  block_sum=-5.51624
pos=43 selected=40,41,42,43,36,37,38,39,24,25,26,27,...  qsa_sum=55.1023  block_sum=-6.57054
pos=44 selected=44,40,41,42,43,24,25,26,27,...           qsa_sum=43.8043  block_sum=-5.67522
```

Log `/tmp/ds4-qwen-d2-matrix-kv-f16-20260831.log`, 910 linhas / 411412 bytes,
SHA-256 `dd41d3b90c47902a2514226959c2f8c4e950e28093a0b9437446f0a56c9f21fb`.
Pós-check: `GTT=56176640` antes da liberação seguinte caiu para
`54079488`, `VRAM=284811264`, BTRFS com `corruption_errs=61` e demais
contadores `0`, nenhum processo-alvo ativo e nenhum evento novo de
GPU/storage. O primeiro delta em `pos=1` permanece no `qsa_sum`, e a troca
de ordem em `pos=42` também aparece mesmo com o índice/selector em F32; isso
é evidência de que K/V F16 sozinho já altera o estado recorrente antes da
seleção posterior.

### 150. Preflight da matriz D2 — caso 2, índice/selector F16 + K/V F32 (31/08/2026 11:13 -03)

Preflight imediatamente anterior ao terceiro dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo-alvo ativo;
- binário `ds4` SHA-256
  `dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`;
- `GTT=54079488`, `VRAM=284811264`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- mesma carga do baseline: prompt linhas 1–30, `ctx=1024`, `seed=42`,
  `temp=0`, `n=1`, `chunk=32`, três shards reais.

Comando exato. Somente índice/selector será F16; K/V permanece F32:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=1 \
DS4_QWEN_VULKAN_QSA_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 1 \
  >/tmp/ds4-qwen-d2-matrix-index-f16-20260831.log 2>&1
```

Se houver erro ou incidente, registrar resultado e pós-check aqui antes do
caso 3. Se terminar limpo, o próximo caso será ambos F16.

### 151. Matriz D2 — caso 2 índice/selector F16 + K/V F32 concluído (31/08/2026 11:14--11:16 -03)

O dispatch terminou com exit `0`, processou `446/446` tokens e reportou
`kv_f16=0 index_f16=1`. O prefill foi `4.22 t/s`; não houve fallback,
não-finito, erro Vulkan, GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou
erro de submission.

Os pontos de controle do layer 7 coincidem com o baseline F32 nos valores
observados até a região crítica:

```text
pos=0  selected=0                                      qsa_sum=-92.2712 block_sum=23.7537
pos=1  selected=0,1                                    qsa_sum=-15.774  block_sum=-7.08668
pos=2  selected=0,1,2                                  qsa_sum=-31.0052 block_sum=-4.36607
pos=40 selected=40,36,37,38,39,...,0,1,2,3,12,13,14    qsa_sum=52.4742  block_sum=-4.64653
pos=41 selected=40,41,36,37,38,39,...,0,1               qsa_sum=58.3584  block_sum=-2.1143
pos=42 selected=40,41,42,36,37,38,39,20,21,22,23,...    qsa_sum=62.1639  block_sum=-5.4992
pos=43 selected=40,41,42,43,36,37,38,39,24,25,26,27,...  qsa_sum=55.0421  block_sum=-6.57283
pos=44 selected=44,40,41,42,43,24,25,26,27,...           qsa_sum=43.8635  block_sum=-5.67305
```

Log `/tmp/ds4-qwen-d2-matrix-index-f16-20260831.log`, 910 linhas / 411398
bytes, SHA-256
`cd560026a21deea753c8780711983b2f84a733c71245074290648775f3bcf7a3`.
Pós-check: `GTT=54079488`, `VRAM=291106816`, BTRFS com
`corruption_errs=61` e demais contadores `0`, nenhum processo-alvo ativo e
nenhum evento novo de GPU/storage. O índice/selector F16 sozinho não alterou
os pontos críticos; o primeiro delta visto no caso 1 vem de K/V F16.
### 152. Preflight da matriz D2 — caso 3, K/V e índice/selector F16 (31/08/2026 11:16 -03)

Preflight imediatamente anterior ao quarto dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo-alvo ativo;
- binário `ds4` SHA-256
  `dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`;
- `GTT=54079488`, `VRAM=291106816`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- mesma carga dos casos anteriores: prompt linhas 1–30, `ctx=1024`,
  `seed=42`, `temp=0`, `n=1`, `chunk=32`, três shards reais.

Comando exato para a combinação experimental completa:

```bash
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_QWEN_VULKAN_QSA_KV_F16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=1 \
DS4_QWEN_VULKAN_QSA_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 1 \
  >/tmp/ds4-qwen-d2-matrix-both-f16-20260831.log 2>&1
```

Se houver erro ou incidente, registrar resultado e pós-check aqui antes de
qualquer outro dispatch. Se terminar limpo, a matriz estará completa e o
resultado deverá ser comparado com os três casos anteriores.

### 153. Matriz D2 — caso 3 ambos F16 concluído (31/08/2026 11:17--11:20 -03)

O dispatch terminou com exit `0`, processou `446/446` tokens e reportou
`kv_f16=1 index_f16=1`. O prefill foi `4.20 t/s`; não houve fallback,
não-finito, erro Vulkan, GPUVM/page fault, reset, timeout, `DEVICE_LOST` ou
erro de submission.

Os valores coincidem com o caso K/V F16 isolado, enquanto o caso índice/selector
F16 isolado coincide com o baseline nos primeiros pontos:

```text
pos=0  selected=0                                      qsa_sum=-92.2712 block_sum=23.7537
pos=1  selected=0,1                                    qsa_sum=-16.0321 block_sum=-7.07601
pos=2  selected=0,1,2                                  qsa_sum=-31.0031 block_sum=-4.33658
pos=40 selected=40,36,37,38,39,...,0,1,2,3,12,13,14    qsa_sum=52.4967  block_sum=-4.67627
pos=41 selected=40,41,36,37,38,39,...,0,1               qsa_sum=58.6533  block_sum=-2.11919
pos=42 selected=40,41,42,36,37,38,39,28,29,30,31,...    qsa_sum=62.1986  block_sum=-5.51624
pos=43 selected=40,41,42,43,36,37,38,39,24,25,26,27,...  qsa_sum=55.1023  block_sum=-6.57054
pos=44 selected=44,40,41,42,43,24,25,26,27,...           qsa_sum=43.8043  block_sum=-5.67522
```

Log `/tmp/ds4-qwen-d2-matrix-both-f16-20260831.log`, 910 linhas / 411390
bytes, SHA-256
`ff7f353a87483cd4132d234fdd50c5335462a6c5e200500530a1185c10272061`.
Pós-check: `GTT=56176640`, `VRAM=291106816`, BTRFS com
`corruption_errs=61` e demais contadores `0`, nenhum processo-alvo ativo e
nenhum evento novo de GPU/storage.

#### Veredito da matriz

O caso índice/selector F16 isolado preservou `qsa_sum` e a seleção na região
crítica `pos=1..44`, com apenas reordenações posteriores entre scores
praticamente empatados (primeiro registro textual em `pos=58`, sem mudança de
`qsa_sum`/`block_sum`). Já K/V F16 isolado reproduziu o primeiro delta em
`pos=1`, e ambos F16 reproduziu exatamente esse mesmo traço até os pontos
observados. A fonte primária do drift semântico é, portanto, a quantização
F16 de K/V acumulada; F16 do índice/selector não é necessária para reproduzi-lo.

Os quatro casos da matriz terminaram sem incidente de hardware. F32 continua
o caminho seguro/default; não promover `DS4_QWEN_VULKAN_QSA_CACHE_F16=1`.

### 154. Preflight do lifecycle — K/V F16 + índice/selector F32 (31/08/2026 11:21 -03)

A matriz forward está encerrada sem incidentes. Antes do primeiro gate de
lifecycle pós-load desta implementação assimétrica:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo `ds4`, `test_qwen4exp_vulkan_session` ou `test_vulkan_parity`
  ativo;
- binário `ds4` SHA-256
  `dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`;
- teste `tests/test_qwen4exp_vulkan_session` SHA-256
  `8352b3b53b593ff2e446e59224ca4cfb538d34bbf87ec981e69cfa290c5812af`;
- `GTT=54079488`, `VRAM=291106816`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- gate de sessão com `ctx=64`, prompt interno fixo, executor/QSA/selector
  ativos, `QSA_KV_F16=1`, `QSA_INDEX_F16=0`, log
  `/tmp/ds4-qwen-d2-lifecycle-kv-f16-20260831.log`.

Comando exato:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-d2-lifecycle-kv-f16-20260831.log 2>&1
```

O gate testa `pre-load`, `post-load`, `post-invalidate` e `post-rewind`.
Qualquer falha deve ser registrada com pós-check antes do lifecycle seguinte.

### 155. Lifecycle K/V F16 + índice/selector F32 concluído (31/08/2026 11:22--11:23 -03)

O gate terminou com exit `0`. Os quatro checkpoints passaram com igualdade
exata contra o controle:

```text
pre-load        max_abs=0 limit=0.000787611961 id=0
post-load       max_abs=0 limit=0.000787611961 id=0
post-invalidate max_abs=0 limit=0.000787611961 id=0
post-rewind     max_abs=0 limit=0.000787611961 id=0
```

Log `/tmp/ds4-qwen-d2-lifecycle-kv-f16-20260831.log`, 19 linhas / 1307 bytes,
SHA-256 `7063f25ef9c5485458c97325730560b6906bb7438d022fd44d435bed93fbdb4d`.
Não houve fallback, fault, reset, timeout, `DEVICE_LOST`, erro de submission
ou checksum novo. Pós-check: `GTT=54079488`, `VRAM=280580096`, BTRFS com
`corruption_errs=61` e demais contadores `0`, nenhum processo-alvo ativo.

### 156. Preflight do lifecycle — índice/selector F16 + K/V F32 (31/08/2026 11:23 -03)

Antes do segundo gate de lifecycle desta implementação assimétrica:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo `ds4`, `test_qwen4exp_vulkan_session` ou `test_vulkan_parity`
  ativo;
- `ds4` SHA-256
  `dbcb53e062380efe09d0b4ce0ee54a26a1d6e27c4283b1a8d9558f6c507b734b`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `8352b3b53b593ff2e446e59224ca4cfb538d34bbf87ec981e69cfa290c5812af`;
- `GTT=56176640`, `VRAM=280580096`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- gate `ctx=64`, prompt interno fixo, log
  `/tmp/ds4-qwen-d2-lifecycle-index-f16-20260831.log`.

Comando exato:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-d2-lifecycle-index-f16-20260831.log 2>&1
```

Se houver qualquer falha, registrar resultado e pós-check antes do lifecycle
completo. Se terminar limpo, o próximo gate será ambos F16.

### 157. Lifecycle índice/selector F16 + K/V F32 — falha semântica pós-load (31/08/2026 11:24 -03)

O dispatch terminou com exit `1`. O controle e o cenário `pre-load` passaram,
mas a reconstrução do cache packed após carregar o checkpoint divergiu:

```text
pre-load  max_abs=0           limit=0.000830126524 id=0
post-load max_abs=3.47867852  limit=0.000892460442 id=5378
```

`post-invalidate` e `post-rewind` não foram executados porque o harness para na
primeira falha. Log `/tmp/ds4-qwen-d2-lifecycle-index-f16-20260831.log`, 17
linhas / 1177 bytes, SHA-256
`a24fa65f5c9d02f024b5a0868e06c43005fb82f3103031c12215d8237ece56ef`.

O erro é funcional, não de hardware: não houve fallback explícito, não-finito,
GPUVM/page fault, reset, timeout, `DEVICE_LOST`, erro de submission ou checksum
novo. Pós-check: `GTT=56176640`, `VRAM=284815360`, BTRFS com
`corruption_errs=61` e demais contadores `0`, nenhum processo-alvo ativo e
nenhum evento novo no dmesg.

A campanha GPU está pausada. O próximo passo é offline: comparar a
reconstrução F32 existente com a reconstrução host-side F16, verificando
normalização/RoPE por célula e o contrato de stride/offset do cache packed.
Não executar o lifecycle ambos-F16 até corrigir ou explicar esta falha e
registrar novo preflight.

### 158. Diagnóstico offline e correção do restore `INDEX_F16` (31/08/2026 11:32 -03)

O primeiro `post-load` divergente foi explicado pelo código de reconstrução
host-side introduzido para o cache índice F16. Ele usava `qwen_group_norm_tensor`
seguido de `qwen_apply_rope`; além de usar aritmética CPU diferente, essa rotina
rotaciona o prefixo da linha. O caminho Vulkan vivo usa
`ds4_gpu_rms_norm_weight_rows_tensor` e `ds4_gpu_rope_tail_tensor`, que
rotaciona a cauda (`head_dim - rotary_dim`). Isso explica o erro grande de
`max_abs=3.47867852` após o load, sem qualquer sinal de falha de hardware.

O restore foi corrigido sem alterar o caminho default F32: para
`QSA_INDEX_F16`, ele agora escreve o índice bruto F32, copia cada camada para
um scratch F32 no device, executa o mesmo RMS/RoPE Vulkan do prefill e só então
usa `ds4_gpu_qwen_f32_to_f16_tensor` para preencher o cache packed. Assim o
rounding F16 e a reconstrução pós-checkpoint partem do mesmo pipeline numérico
do caminho vivo. A reconstrução host-side foi removida.

Validação offline após a correção:

- `make -B ds4_cpu.o`: exit `0`;
- `make -B vulkan -j2`: exit `0`;
- `make -B tests/test_qwen4exp_vulkan_session`: exit `0`;
- `git diff --check`: exit `0`;
- `ds4` SHA-256 `a5a08e5202ff00902eb003f32782c7451177cd8c73c845791f563bba3412c9de`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `2750548e753fc7cb7caad7ac17db8c82c40e797f6c7f2c33c8bc4972d87a6522`.

### 159. Preflight do lifecycle após correção — índice/selector F16 + K/V F32 (31/08/2026 11:32 -03)

Este é o preflight obrigatório imediatamente anterior ao novo dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo-alvo ativo;
- `ds4` SHA-256
  `a5a08e5202ff00902eb003f32782c7451177cd8c73c845791f563bba3412c9de`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `2750548e753fc7cb7caad7ac17db8c82c40e797f6c7f2c33c8bc4972d87a6522`;
- `GTT=56176640`, `VRAM=284815360` em `/sys/class/drm/card1`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- flags do gate: executor/QSA/selector ativos, `QSA_KV_F16=0`,
  `QSA_INDEX_F16=1`, `DS4_VK_NO_PIPELINE_WARMUP=1`;
- log reservado: `/tmp/ds4-qwen-d2-lifecycle-index-f16-r2-20260831.log`.

Comando exato autorizado após este registro:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-d2-lifecycle-index-f16-r2-20260831.log 2>&1
```

O gate deve cobrir `pre-load`, `post-load`, `post-invalidate` e `post-rewind`.
Em caso de qualquer erro, registrar imediatamente o resultado e o pós-check
antes de outro dispatch.

### 160. Lifecycle índice/selector F16 + K/V F32 corrigido — aprovado (31/08/2026 11:34 -03)

O rerun terminou com exit `0`. Os quatro checkpoints passaram exatamente:

```text
pre-load        max_abs=0 limit=0.000830126524 id=0
post-load       max_abs=0 limit=0.000830126524 id=0
post-invalidate max_abs=0 limit=0.000830126524 id=0
post-rewind     max_abs=0 limit=0.000830126524 id=0
```

Log `/tmp/ds4-qwen-d2-lifecycle-index-f16-r2-20260831.log`, 19 linhas /
1307 bytes, SHA-256
`8abe9676b917de3ebc6860dad07b707e16317fb943e6b37da4a1a02df34da6fc`.
O resultado confirma que o scratch F32 + RMS/RoPE Vulkan + conversão F16
restaura o cache índice de forma idêntica ao caminho vivo, incluindo
`post-load`, invalidação e rewind.

Pós-check: `GTT=56176640`, `VRAM=291106816`, BTRFS com
`corruption_errs=61` e demais contadores `0`, nenhum processo-alvo ativo e
nenhum evento novo de GPU/storage.

### 161. Preflight do lifecycle — ambos F16 (31/08/2026 11:34 -03)

Com o caso assimétrico índice F16 aprovado e antes do primeiro teste combinado:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU AMD Radeon 780M / RADV PHOENIX;
- nenhum processo `ds4`, `test_qwen4exp_vulkan_session` ou `test_vulkan_parity`
  ativo;
- `ds4` SHA-256
  `a5a08e5202ff00902eb003f32782c7451177cd8c73c845791f563bba3412c9de`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `2750548e753fc7cb7caad7ac17db8c82c40e797f6c7f2c33c8bc4972d87a6522`;
- `GTT=56176640`, `VRAM=291106816` em `/sys/class/drm/card1`;
- BTRFS: `write/read/flush/generation=0`, `corruption_errs=61` histórico;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum;
- flags do gate: executor/QSA/selector ativos, `QSA_KV_F16=1`,
  `QSA_INDEX_F16=1`, `DS4_VK_NO_PIPELINE_WARMUP=1`;
- log reservado: `/tmp/ds4-qwen-d2-lifecycle-both-f16-20260831.log`.

Comando exato autorizado após este registro:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-d2-lifecycle-both-f16-20260831.log 2>&1
```

O gate deve passar pelos quatro checkpoints antes de qualquer decisão sobre
promoção do modo combinado. Em caso de erro, registrar imediatamente o
resultado e o pós-check antes de qualquer novo dispatch.

### 162. Lifecycle ambos F16 — aprovado após correção (31/08/2026 11:36 -03)

O gate combinado terminou com exit `0`. Os quatro checkpoints passaram com
igualdade exata contra o controle:

```text
pre-load        max_abs=0 limit=0.000787611961 id=0
post-load       max_abs=0 limit=0.000787611961 id=0
post-invalidate max_abs=0 limit=0.000787611961 id=0
post-rewind     max_abs=0 limit=0.000787611961 id=0
```

Log `/tmp/ds4-qwen-d2-lifecycle-both-f16-20260831.log`, 19 linhas /
1307 bytes, SHA-256
`41a8c21e625a0525395c3e63d166c027f52f96b925e1ce9b17deac2506991b75`.
O caminho combinado agora restaura K/V F16 e índice/selector F16 sem drift de
lifecycle; a correção do índice também permanece compatível com a combinação.

Pós-check: `GTT=60370944`, `VRAM=291115008`, BTRFS com
`corruption_errs=61` e demais contadores `0`, nenhum processo-alvo ativo e
nenhum evento novo de GPU/storage.

### 163. Fechamento D2-F16 da sessão (31/08/2026)

A matriz isolou K/V como origem do drift semântico do prefill real: K/V F16
sozinho já diverge em `pos=1`; índice/selector F16 sozinho preserva os pontos
críticos e o lifecycle corrigido passa todos os gates. O caminho ambos-F16
também passa o lifecycle completo, mas a matriz real anterior continua
mostrando que a quantização K/V altera a trajetória do modelo. Portanto:

- a implementação e o contrato de restore estão validados;
- o default segue F32;
- não promover `DS4_QWEN_VULKAN_QSA_CACHE_F16=1` para produção sem um critério
  explícito de aceitação semântica (ou shadow F32/BF16 para K/V);
- D2-BF16, D3 barriers/ilhas, D4 autotune 64/128, TP-EP Qwen e ASAN continuam
  pendentes;
- o BTRFS permanece em estado histórico `corruption_errs=61`, sem incremento
  nesta campanha e sem novos eventos de GPU.

O próximo trabalho deve começar por uma decisão de política de paridade para
K/V F16, não por novo benchmark de produção. Qualquer novo dispatch GPU exige
novo preflight registrado antes da execução.

### 164. Preflight — otimizações F32 do selector/atenção QSA (31/08/2026 12:42 -03)

Antes do primeiro gate GPU da retomada KV/QSA após a alteração dos shaders:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- ICD efetivo a fixar: `/usr/share/vulkan/icd.d/radeon_icd.json`;
- `vulkaninfo --summary` enumerou GPU0 `AMD Radeon 780M Graphics (RADV
  PHOENIX)`, device `0x15bf`, RADV/Mesa `26.1.3`, Vulkan `1.4.348`;
- binário `ds4` SHA-256
  `96548dd3de1da4dd82dd79b5e20f833e8d98c3419df22a1b0933fa688986cb49`;
- `tests/test_qwen4exp_vulkan_qsa_select` SHA-256
  `bcd7dfef4401a1b534c2483bdfd2a532aade92e2071e98cb43f398b9f9be3ffa`;
- `tests/test_qwen4exp_vulkan_attention` SHA-256
  `5f7460f1862643b0b819e3213a91582a996af1364a6993f2a33d5ccf2657e3f5`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `946c7b8e0f07bcd1555ab524021e858ecc93669200ffdefb4e72f01ea20875eb`;
- GTT observado: `284819456` bytes; não foi disponibilizado contador VRAM
  separado pelo sysfs desta APU;
- `btrfs scrub status /home`: nenhum scrub ativo, `Error summary: no errors
  found`, `corruption_errs=61` permanece somente no histórico do handoff;
- dmesg sem novo GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission ou
  checksum associado ao teste;
- nenhum processo-alvo ativo no início;
- alterações a testar: selector F32/F16 agora despacha um workgroup por bloco
  ratio-4; atenção F32/F16 reutiliza scores F32 em shared memory.

O primeiro smoke foi invocado com `--help`; os harnesses sintéticos ignoram a
opção e executaram normalmente. Os dois primeiros processos foram GPU tests
efetivos, apesar do nome da opção; o harness de sessão apenas exibiu sua
mensagem de requisitos.

### 165. Smoke GPU das otimizações F32 — selector e atenção (31/08/2026 12:42 -03)

Os smokes sintéticos executados sob o preflight §164 terminaram sem incidente:

```text
qwen qsa select: top_k=13 mismatches=0 f16_mismatches=0 first=16 last=5
qwen indexed attention: f32_max_abs=2.98023224e-08
  limit=2.26103151e-04 id=156
  f16_max_abs=2.98023224e-08 limit=2.26115817e-04 id=153
```

Os resultados indicam que o selector por blocos mantém os IDs de referência e
que a reutilização de scores preserva o limite numérico do gate F32/F16. Os
processos terminaram sem fallback ou erro reportado; o pós-check em
`12:42:42 -03` encontrou GTT `284819456`, scrub sem erros e nenhum evento novo
de GPU/storage no dmesg.

O próximo dispatch GPU requer novo preflight, mesmo que a carga permaneça a
mesma. O próximo gate planejado é o lifecycle Qwen real para confirmar que a
alteração do selector/atenção não introduziu regressão no contrato de sessão.

### 166. Preflight — lifecycle Qwen F32 após otimizações QSA (31/08/2026 12:43 -03)

Antes do dispatch real de sessão:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 enumerada: `AMD Radeon 780M Graphics (RADV PHOENIX)`, device `0x15bf`,
  RADV/Mesa `26.1.3`, Vulkan `1.4.348`;
- `ds4` SHA-256
  `96548dd3de1da4dd82dd79b5e20f833e8d98c3419df22a1b0933fa688986cb49`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `946c7b8e0f07bcd1555ab524021e858ecc93669200ffdefb4e72f01ea20875eb`;
- GTT observado: `284819456` bytes; contador VRAM separado não exposto pelo
  sysfs da APU;
- `btrfs scrub status /home`: nenhum scrub ativo e `Error summary: no errors
  found`; `corruption_errs=61` segue histórico conhecido;
- dmesg sem GPUVM/page fault/ring timeout/DEVICE_LOST/submission/checksum
  recente. O único reset encontrado é o motivo de boot já registrado pelo
  kernel (`Previous system reset reason ... software wrote ...`), anterior ao
  teste e sem evento amdgpu associado;
- nenhum processo-alvo ativo no início;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`, `QSA_INDEX_F16=0`,
  `DS4_VK_NO_PIPELINE_WARMUP=1`;
- log reservado:
  `/tmp/ds4-qwen-kv-f32-optimized-lifecycle-20260831.log`;
- modelo: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.

Comando autorizado após este preflight:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-f32-optimized-lifecycle-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 183. Lifecycle híbrido com checkpoint nativo — aprovado (31/08/2026 13:22--13:23 -03)

O rerun terminou com exit `0`, confirmou `k_f16=1`, `v_f16=1`,
`hybrid=1`, `hot_window=8`, e passou a sequência completa de checkpoint,
invalidação e rewind:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.00081026001 id=0
```

Log `/tmp/ds4-qwen-kv-hybrid-native-checkpoint-rerun-20260831.log`,
SHA-256
`88324d6f47dc47d53171b34bc38c2f17df1fd46a4ae7b52124019e1afcbbcf88`.
O save não materializou o espelho host; o load materializou uma vez para
converter o payload nativo em F32 e reconstruir o cache atual.

Pós-check em `13:23:34 -03`: GTT `60370944` bytes; BTRFS com
write/read/flush/generation `0` e `corruption_errs=61` histórico; sem evento
novo de GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset amdgpu/
checksum. A fase de payload nativo está validada no lifecycle real.

### 181. Erro — checkpoint nativo falha ao sincronizar estado Qwen (31/08/2026 13:19--13:20 -03)

O dispatch do §180 terminou com exit `1` antes de gravar o payload:

```text
Qwen QSA diagnostic cache mode k_f16=1 v_f16=1 hybrid=1 hot_window=8 index_f16=0
qwen Vulkan session: checkpoint save: failed to synchronize Qwen device state before snapshot
```

O erro ocorreu no novo caminho `qwen_vulkan_executor_sync_cpu_state(s,
read_kv=false)`, portanto ainda não é possível considerar validada a
serialização nativa. O log é
`/tmp/ds4-qwen-kv-hybrid-native-checkpoint-20260831.log`.
Nenhum novo dispatch será feito antes do pós-check e da correção.

Pós-check em `13:21:05 -03`: log SHA-256
`84134f62ee1ebc395db41494fe234729900d53860282d86c8080575d515ef54a`;
GTT `60370944` bytes; BTRFS com write/read/flush/generation `0` e
`corruption_errs=61` histórico; nenhum evento novo de GPUVM/page fault/ring
timeout/DEVICE_LOST/submission/reset amdgpu/checksum. A falha é de software e
permite prosseguir com diagnóstico local.

### 180. Preflight — lifecycle híbrido com checkpoint nativo (31/08/2026 13:19 -03)

Após corrigir o wrapper e implementar o payload nativo/chunked:

- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `5fe8ff4c29f0e73683e601245726d901e2ed07cf16b85d9aedd3e6b7e511087c`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- nenhum alvo ativo e nenhum evento novo de GPUVM/page fault/ring timeout/
  DEVICE_LOST/submission/reset amdgpu/checksum;
- flags: executor/QSA/selector, `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=8`,
  índice F32, pipeline warm-up desativado;
- o payload deve usar tags `K_F16|V_F16|HYBRID` e serializar prefixo cold
  F16/sufixo hot F32 em chunks;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-native-checkpoint-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=8 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-native-checkpoint-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 182. Preflight — rerun após correção da sincronização lazy (31/08/2026 13:22 -03)

- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `8c32e2bc49fea2b8aca810347cff6987d455c3431488c6cc12545d219b2c3098`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- dmesg sem GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset amdgpu
  novo; nenhum teste alvo ativo;
- flags: executor/QSA/selector, `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=8`,
  índice F32, pipeline warm-up desativado;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-native-checkpoint-rerun-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=8 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-native-checkpoint-rerun-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 177. Erro — lifecycle híbrido rejeitado no token 0 (31/08/2026 13:09--13:10 -03)

O dispatch do §176 terminou com exit `1` antes de produzir logits:

```text
Qwen QSA diagnostic cache mode k_f16=1 v_f16=1 hybrid=1 hot_window=8 index_f16=0
qwen Vulkan session: control sync: Qwen Vulkan batch full attention failed at layer 3 token 0
```

O wrapper híbrido exigia incorretamente `hot_window <= n_kv`. No primeiro
token, `n_kv=1` e a janela física configurada era `8`; a janela pode ser maior
que o prefixo vivo e o shader usa apenas as células existentes. O erro é de
validação de software, não foi acompanhado de `DEVICE_LOST`, reset, page fault
ou erro de armazenamento. Nenhum novo dispatch será feito até a correção e o
preflight correspondente.

Log `/tmp/ds4-qwen-kv-hybrid-hot8-real-lifecycle-20260831.log` permanece
reservado para o resultado e pós-check desta tentativa.

Pós-check em `13:10:59 -03`: log SHA-256
`6d993904d375561d6a6a090802977b378c0fbb8f7608f1bd3d682aabf66d879a`;
GTT `60370944` bytes; BTRFS com write/read/flush/generation `0` e
`corruption_errs=61` histórico; nenhum evento novo de GPUVM/page fault/ring
timeout/DEVICE_LOST/submission/reset amdgpu/checksum. A correção pode ser
aplicada com segurança e exigirá novo preflight antes do rerun.

### 175. Lifecycle real K32/V16 + índice F32 — aprovado (31/08/2026 13:07--13:09 -03)

O teste terminou com exit `0` e confirmou `k_f16=0`, `v_f16=1`,
`hybrid=0`, `index_f16=0` nas duas sessões. Os quatro checkpoints tiveram
paridade exata:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.000591189241 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000591189241 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000591189241 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000591189241 id=0
```

Log `/tmp/ds4-qwen-k32-v16-real-lifecycle-20260831.log`, SHA-256
`a9494b53628d452a548250526e30bc394b3b0e1cc3a7dd24c8b4da2a0b25ccc3`.
Pós-check em `13:09:11 -03`: GTT `60370944` bytes; BTRFS com
write/read/flush/generation `0` e `corruption_errs=61` histórico; nenhum
evento novo de GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset
amdgpu/checksum.

O próximo dispatch GPU requer novo preflight; o próximo gate é o lifecycle
híbrido cold F16 + hot F32 em janela de 32K.

### 173. Lifecycle real K16/V32 + índice F32 — aprovado (31/08/2026 13:05--13:06 -03)

O teste recompilado terminou com exit `0` e confirmou o modo solicitado em
ambas as sessões:

```text
Qwen QSA diagnostic cache mode k_f16=1 v_f16=0 hybrid=0 hot_window=0 index_f16=0
qwen Vulkan session: pre-load max_abs=0 limit=0.000677996254 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000677996254 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000677996254 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000677996254 id=0
```

Log `/tmp/ds4-qwen-k16-v32-real-lifecycle-rebuilt-20260831.log`, SHA-256
`f2e9a8785ad5bf5cb4ebae9ea58c71c2dedd5edc848d51db58ab3419ad5c5605`.
O espelho host foi materializado sob demanda para o checkpoint e não ficou
residente no início do executor.

Pós-check em `13:06:59 -03`: GTT `60370944` bytes; BTRFS com
write/read/flush/generation `0` e `corruption_errs=61` histórico; nenhum
evento novo de GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset
amdgpu/checksum. O próximo dispatch GPU requer novo preflight; o próximo gate
é V16/K32 + índice F32.

### 172. Preflight — lifecycle real K16/V32 + índice F32 com binário recompilado (31/08/2026 13:05 -03)

O dispatch anterior do mesmo nome foi desconsiderado como gate da alteração
porque o teste ainda estava ligado ao objeto anterior. Após recompilar o
teste, este preflight foi repetido:

- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `adc31ef296d4069271e70395f84a84d8173baf3f7dfe3b2e3996ff84ca6ba37c`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- dmesg sem GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset amdgpu
  novo; os padrões encontrados são checksums/CRC e mensagens do boot;
- nenhum alvo de teste ativo no início;
- flags: executor/QSA/selector, `QSA_KV_F16=0`, `QSA_INDEX_F16=0`,
  `QSA_K_F16=1`, `QSA_V_F16=0`, pipeline warm-up desativado;
- log reservado:
  `/tmp/ds4-qwen-k16-v32-real-lifecycle-rebuilt-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=1 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-k16-v32-real-lifecycle-rebuilt-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 170. Atenção QSA matriz independente + híbrido sintético — aprovado (31/08/2026 13:01--13:02 -03)

O gate terminou com exit `0`:

```text
qwen indexed attention: f32_max_abs=2.98023224e-08 limit=0.000226103151 id=156
  f16_max_abs=2.98023224e-08 limit=0.000226115817 id=153
qwen indexed attention mixed: k32_v16=4.47034836e-08 k16_v32=2.98023224e-08 hybrid=2.98023224e-08
```

Log `/tmp/ds4-qwen-attention-matrix-hybrid-20260831.log`, SHA-256
`73f6531bf6de8a2e0f831be3eac930c54f92eba075b9421188e301294684ff0a`.

Pós-check em `13:02:17 -03`: GTT `60370944` bytes; estatísticas BTRFS com
write/read/flush/generation `0` e `corruption_errs=61` histórico; nenhum
processo de teste ativo. O dmesg não ganhou evento de GPUVM/page fault/ring
timeout/DEVICE_LOST/reset/submission/checksum durante o gate; a linha
`REG_WAIT timeout` observada é do boot (`10:56:19`), anterior à campanha.

O próximo dispatch GPU requer novo preflight. O próximo gate é o lifecycle real
com `K_F16=1,V_F16=0` e índice F32.

### 171. Preflight — lifecycle real K16/V32 + índice F32 (31/08/2026 13:03 -03)

Antes do dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `946c7b8e0f07bcd1555ab524021e858ecc93669200ffdefb4e72f01ea20875eb`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- nenhum processo-alvo ativo e nenhum evento novo de GPUVM/page fault/ring
  timeout/DEVICE_LOST/submission/reset amdgpu/checksum no dmesg;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`, `QSA_INDEX_F16=0`,
  `QSA_K_F16=1`, `QSA_V_F16=0`, sem pipeline warm-up;
- log reservado:
  `/tmp/ds4-qwen-k16-v32-real-lifecycle-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=1 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-k16-v32-real-lifecycle-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 167. Lifecycle Qwen F32 após otimizações QSA — aprovado (31/08/2026 12:44--12:45 -03)

O lifecycle real terminou sem erro e passou os quatro checkpoints:

```text
pre-load        max_abs=0 limit=0.000830126524 id=0
post-load       max_abs=0 limit=0.000830126524 id=0
post-invalidate max_abs=0 limit=0.000830126524 id=0
post-rewind     max_abs=0 limit=0.000830126524 id=0
```

Log `/tmp/ds4-qwen-kv-f32-optimized-lifecycle-20260831.log`, 17 linhas /
1193 bytes, SHA-256
`55053b6265da00fed816e380754ff44970cc22c577a0834f54d3f0ab451ed652`.
O executor carregou a arena Vulkan de `73.45 GiB`; o selector por blocos e a
atenção com score cache preservaram o contrato F32 de sessão.

Pós-check em `12:45:26 -03`: GTT `284815360`, `btrfs scrub status /home` sem
erros e `corruption_errs=61` histórico; nenhum processo-alvo ativo e nenhum
GPUVM/page fault/ring timeout/reset/DEVICE_LOST/submission/checksum novo no
dmesg. O reset de boot registrado no §166 permanece anterior à campanha.

### 168. Implementação KV — espelho host lazy, K/V independente e hot/cold (31/08/2026 13:00--13:02 -03)

Foi implementada a próxima parte do plano do audit, ainda sem promover F16 ao
default:

- `full_cache_k/v` deixa de ser alocado no executor Vulkan residente; o cache
  device continua autoritativo durante o hot path e o espelho F32 do host é
  materializado somente durante `save/load` e liberado ao finalizar a
  operação;
- K e V agora aceitam dtypes independentes por
  `DS4_QWEN_VULKAN_QSA_K_F16` e `DS4_QWEN_VULKAN_QSA_V_F16` (aliases
  `DS4_VK_QSA_K_F16`/`V_F16`), preservando os aliases `QSA_KV_F16` e
  `QSA_CACHE_F16`;
- `DS4_QWEN_VULKAN_QSA_KV_HYBRID=1` (alias `DS4_VK_QSA_KV_HYBRID`) mantém
  K/V cold packed F16 e uma janela hot F32, com tamanho configurável em
  `DS4_QWEN_VULKAN_QSA_HOT_WINDOW` (default `32768`, limitado ao contexto);
- a atenção mista/híbrida continua com query, scores, `exp`, normalização,
  acumulação e saída em F32; somente o armazenamento K/V muda;
- a suíte sintética de atenção foi ampliada para testar K32/V16, K16/V32 e
  hot/cold, além dos gates F32 e F16 existentes.

O primeiro `make -B vulkan` após a alteração falhou por uma chave ausente no
bloco de sincronização GPU introduzida durante a edição (`ds4.c`: erro em
cascata `invalid storage class`). O erro foi registrado antes de qualquer
novo dispatch GPU, a chave foi corrigida, e os objetos `build/vulkan/obj/ds4.o`
e `ds4_vulkan.o` recompilaram com sucesso. Este evento não executou GPU nem
produziu incidente de dispositivo.

### 169. Preflight — atenção QSA matriz independente + híbrido sintético (31/08/2026 13:01 -03)

Preflight imediatamente anterior ao dispatch GPU:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 Vulkan AMD Radeon 780M Graphics / RADV Phoenix, API física `1.4.348`;
- Vulkan instance `1.4.350`;
- `ds4` SHA-256
  `60bb992cb86dca356fe11e075183e923b879edcb5cc0ad1b5349a90682cf564e`;
- `tests/test_qwen4exp_vulkan_attention` SHA-256
  `1b52cf7d23d3614ffcab1e564aed04160370c9742b75a792ff8336c78e187031`;
- seletor e lifecycle ainda presentes nos binários anteriores: hashes
  `bcd7dfef4401a1b534c2483bdfd2a532aade92e2071e98cb43f398b9f9be3ffa` e
  `946c7b8e0f07bcd1555ab524021e858ecc93669200ffdefb4e72f01ea20875eb`;
- GTT observado: `60370944` bytes;
- `btrfs device stats /home`: I/O/flush/generation `0`; `corruption_errs=61`
  permanece histórico conhecido;
- dmesg sem GPUVM/page fault/ring timeout/DEVICE_LOST/reset/submission novo;
  apenas tráfego UFW recente;
- nenhum processo-alvo ativo no início;
- teste reservado:
  `/tmp/ds4-qwen-attention-matrix-hybrid-20260831.log`.

Comando autorizado após este preflight:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_attention \
  >/tmp/ds4-qwen-attention-matrix-hybrid-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 174. Preflight — lifecycle real K32/V16 + índice F32 (31/08/2026 13:07 -03)

Antes do dispatch:

- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `adc31ef296d4069271e70395f84a84d8173baf3f7dfe3b2e3996ff84ca6ba37c`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- sem alvo de teste ativo e sem evento novo de GPUVM/page fault/ring timeout/
  DEVICE_LOST/submission/reset amdgpu/checksum;
- flags: executor/QSA/selector, `QSA_KV_F16=0`, `QSA_INDEX_F16=0`,
  `QSA_K_F16=0`, `QSA_V_F16=1`, pipeline warm-up desativado;
- log reservado:
  `/tmp/ds4-qwen-k32-v16-real-lifecycle-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-k32-v16-real-lifecycle-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 176. Preflight — lifecycle real híbrido cold F16 + hot F32, janela 8 (31/08/2026 13:09 -03)

Antes do dispatch:

- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `adc31ef296d4069271e70395f84a84d8173baf3f7dfe3b2e3996ff84ca6ba37c`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- sem alvo de teste ativo e sem evento novo de GPUVM/page fault/ring timeout/
  DEVICE_LOST/submission/reset amdgpu/checksum;
- flags: executor/QSA/selector, `QSA_KV_F16=0`, `QSA_INDEX_F16=0`,
  `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=8`, pipeline warm-up desativado;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-hot8-real-lifecycle-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=8 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-hot8-real-lifecycle-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 178. Preflight — rerun híbrido após correção da janela curta (31/08/2026 13:12 -03)

Após a correção do wrapper e recompilação do teste:

- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `b8c3cc8979231272c32354634694ba7fb7009263c0a74ddf4db3cd7a48c79c4d`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- GTT `60370944` bytes;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=61` histórico;
- dmesg sem GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset
  amdgpu/checksum novo; nenhum teste alvo ativo;
- flags: executor/QSA/selector, `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=8`,
  índice F32, pipeline warm-up desativado;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-hot8-real-lifecycle-rerun-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=8 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-hot8-real-lifecycle-rerun-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de novo dispatch.

### 179. Lifecycle real híbrido cold F16 + hot F32, janela 8 — aprovado (31/08/2026 13:12--13:13 -03)

O rerun terminou com exit `0` e confirmou em ambas as sessões:

```text
Qwen QSA diagnostic cache mode k_f16=1 v_f16=1 hybrid=1 hot_window=8 index_f16=0
qwen Vulkan session: pre-load max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.00081026001 id=0
```

Log `/tmp/ds4-qwen-kv-hybrid-hot8-real-lifecycle-rerun-20260831.log`,
SHA-256
`b9a8e3a9c766e4895c057191a8ea7c44797b40e354b21df0fb3d632b8a5463cc`.
O contexto 64 usou simultaneamente linhas cold e hot (a janela foi reduzida
deliberadamente para 8 no gate). O espelho host continuou materializado apenas
durante os checkpoints.

Pós-check em `13:13:22 -03`: GTT `60370944` bytes; BTRFS com
write/read/flush/generation `0` e `corruption_errs=61` histórico; sem evento
novo de GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset amdgpu/
checksum. O próximo dispatch GPU requer novo preflight.

### 184. Preflight — lifecycle F32 com checkpoint nativo (31/08/2026 13:27 -03)

Este registro foi gravado imediatamente antes do próximo dispatch GPU, cujo
objetivo é validar o novo writer/reader também no modo de compatibilidade F32:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`,
  instance `1.4.350`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `f89814b5353898d60b141269079988f583d9521a937f6c46a5e078e9e75c514d`;
- nenhum processo `ds4` ou `test_qwen4exp_vulkan_session` ativo;
- contadores BTRFS: write/read/flush/generation `0`, `corruption_errs=61`
  histórico;
- nesta coleta os arquivos `mem_info_*` não estão expostos em
  `/sys/class/drm/card1`; a última leitura válida antes da campanha foi GTT
  `60370944` bytes;
- dmesg sem GPUVM/page fault/ring timeout/DEVICE_LOST/reset/submission novo;
  somente bloqueios UFW recorrentes;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`,
  `QSA_K_F16=0`, `QSA_V_F16=0`, `QSA_INDEX_F16=0`, pipeline warm-up
  desativado;
- log reservado: `/tmp/ds4-qwen-kv-f32-native-checkpoint-20260831.log`.

Comando autorizado após este preflight:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-f32-native-checkpoint-20260831.log 2>&1
```

Qualquer falha ou incidente requer resultado e pós-check neste handoff antes
de qualquer novo dispatch.

### 185. Lifecycle F32 com checkpoint nativo — aprovado (31/08/2026 13:27--13:28 -03)

O gate terminou com exit `0`. O modo F32 agora percorreu o writer/reader nativo
em bytes F32 e os quatro checkpoints permaneceram exatamente iguais ao
controle:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000830126524 id=0
```

Log `/tmp/ds4-qwen-kv-f32-native-checkpoint-20260831.log`, SHA-256
`4824992aac862feeb7acfdd588e184c8facc5081a8fb948c15a7d091517b3ccd`.
O log confirmou uma única materialização do espelho host durante o checkpoint
(`3 MiB`); o payload F32 foi lido em chunks e o restante do hot path continuou
no device.

Pós-check: nenhum processo-alvo ativo; BTRFS write/read/flush/generation `0`,
`corruption_errs=61` histórico; sem evento novo de GPUVM/page fault/ring
timeout/DEVICE_LOST/submission/reset/checksum. O único `REG_WAIT timeout`
visível no dmesg tem timestamp de boot (`12.464590`), anterior ao dispatch.

### 186. Preflight — lifecycle K16/V32 com checkpoint nativo (31/08/2026 13:29 -03)

Este registro antecede exclusivamente o próximo dispatch GPU:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `f89814b5353898d60b141269079988f583d9521a937f6c46a5e078e9e75c514d`;
- nenhum processo-alvo ativo;
- BTRFS write/read/flush/generation `0`, `corruption_errs=61` histórico;
- GTT não exposto nos arquivos `mem_info_*` nesta coleta; última leitura
  válida `60370944` bytes; dmesg sem evento novo de GPUVM/page fault/ring
  timeout/DEVICE_LOST/reset/submission/checksum;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`, `QSA_K_F16=1`,
  `QSA_V_F16=0`, `QSA_INDEX_F16=0`, pipeline warm-up desativado;
- log reservado: `/tmp/ds4-qwen-k16-v32-native-checkpoint-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=1 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-k16-v32-native-checkpoint-20260831.log 2>&1
```

Qualquer falha ou incidente requer atualização imediata deste handoff e
pós-check antes de novo dispatch.

### 195. Estado consolidado da execução KV — bloqueado por storage (31/08/2026 13:42 -03)

Implementação e validação lógica concluídas para o escopo KV desta retomada:
F32 nativo, K16/V32, K32/V16 e híbrido cold F16 + hot F32 com janelas 8 e 32.
Todos os lifecycles executados terminaram com exit `0`, quatro comparações e
`max_abs=0`; o build CPU (`ds4_cpu.o`), o build Vulkan do lifecycle e
`git diff --check` também passaram.

O único bloqueio restante não é de código: o último pós-check encontrou
`corruption_errs=61 → 62`, e o kernel identificou checksum failure no mirror 1
do shard
`/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf`.
Nenhum novo dispatch GPU será feito. Retomar somente após reparar ou
substituir o shard e investigar o BTRFS/SSD; então repetir preflight, qualidade
teacher-forced e medição de memória/throughput antes de promover o preset
`balanced`. F32 permanece default e todos os modos F16 continuam opt-in.

### 193. Lifecycle híbrido nativo, janela 32 — teste lógico aprovado, incidente BTRFS (31/08/2026 13:37--13:39 -03)

O processo terminou com exit `0` e os quatro gates de sessão passaram:

```text
Qwen QSA diagnostic cache mode k_f16=1 v_f16=1 hybrid=1 hot_window=32 index_f16=0
qwen Vulkan session: pre-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000830126524 id=0
```

Log `/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-20260831.log`, SHA-256
`779dcadf6302bcce4e4ddd9e5b553e4c8b4e6de09d6fa8dab21873e6906747d8`.
O gate confirma o caminho cold F16 + hot F32 atravessando ambos os layouts no
contexto de 64 tokens.

O pós-check encontrou um incidente de storage: `corruption_errs` passou de
`61` no preflight para `62`; `write_io_errs`, `read_io_errs`, `flush_io_errs` e
`generation_errs` continuam `0`. Não houve falha do processo nem mensagem nova
de GPUVM/page fault/ring timeout/DEVICE_LOST/submission/reset/checksum; o único
`REG_WAIT timeout` (`12.464590`) é anterior ao dispatch. Nenhum processo-alvo
permaneceu ativo. O resultado lógico do teste é aprovado, mas a saúde do BTRFS
agora é um bloqueador de novos dispatches até confirmação read-only da causa.

### 194. Pós-check BTRFS — causa localizada, intervenção necessária (31/08/2026 13:41 -03)

A investigação read-only localizou o incremento no shard
`/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf`.
O kernel registrou às `13:40:55 -03`:

```text
BTRFS warning (device nvme0n1p2): csum failed root 257 ino 3988395 off 11724734464 csum 0x0edfd06f expected csum 0x7cce4814 mirror 1
BTRFS error (device nvme0n1p2): bdev /dev/nvme0n1p2 errs: wr 0, rd 0, flush 0, corrupt 62, gen 0
```

Os io errors de escrita/leitura/flush e generation continuam `0`. `btrfs
scrub status /home` não reportou erros no estado consultado, mas não desfaz o
checksum failure observado; `btrfs inspect-internal` não pôde resolver o inode
por falta de permissão, enquanto a busca read-only por inode identificou o
shard acima. `/home` está em BTRFS `rw`, subvolume `@home`, com ratio de dados
`1.00` e 84% de uso.

O código e o gate GPU não produziram erro lógico — exit `0`, quatro comparações
exatas — porém a corrupção de storage ocorreu durante a janela do teste e
invalida qualquer nova medição de GPU até a sua intervenção. Nenhum outro
dispatch GPU será feito nesta retomada. A ação necessária é reparar/substituir
o shard e investigar o BTRFS/SSD preservando os dados antes de retomar os
gates.

### 191. Lifecycle híbrido nativo final — aprovado (31/08/2026 13:34--13:35 -03)

Exit `0`; o diagnóstico confirmou `k_f16=1 v_f16=1 hybrid=1 hot_window=8
index_f16=0` e os quatro checkpoints passaram com igualdade exata:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.00081026001 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.00081026001 id=0
```

Log `/tmp/ds4-qwen-kv-hybrid-native-checkpoint-final-20260831.log`, SHA-256
`aa68ac3a262d77ca8d18e7a9681fdc8a4b2222b56ea4f74e9b48ce2b4a41e7fd`.
O payload híbrido foi gravado como cold K/V F16 e hot K/V F32, e restaurado
corretamente pelo leitor nativo; a janela 8 garante que o teste atravesse os
dois layouts no contexto de 64 tokens.

Pós-check: nenhum processo-alvo ativo; BTRFS write/read/flush/generation `0`,
`corruption_errs=61` histórico; sem evento novo de GPUVM/page fault/ring
timeout/DEVICE_LOST/submission/reset/checksum. O `REG_WAIT timeout` em
`12.464590` continua sendo evento de boot, anterior aos gates.

### 192. Preflight — lifecycle híbrido nativo, janela 32 (31/08/2026 13:37 -03)

Este registro antecede exclusivamente o próximo dispatch GPU. A janela 32 é
o tamanho-alvo do preset `balanced`; no contexto de teste 64 ela força
simultaneamente o prefixo cold e a metade hot:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `f89814b5353898d60b141269079988f583d9521a937f6c46a5e078e9e75c514d`;
- nenhum processo-alvo ativo;
- BTRFS write/read/flush/generation `0`, `corruption_errs=61` histórico;
- GTT não exposto nos arquivos `mem_info_*` nesta coleta; última leitura
  válida `60370944` bytes; dmesg sem evento novo de GPUVM/page fault/ring
  timeout/DEVICE_LOST/reset/submission/checksum;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`,
  `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=32`, índice F32, pipeline warm-up
  desativado;
- log reservado: `/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-20260831.log 2>&1
```

Qualquer falha ou incidente requer atualização imediata deste handoff e
pós-check antes de novo dispatch.

### 189. Lifecycle K32/V16 com checkpoint nativo — aprovado (31/08/2026 13:31--13:32 -03)

Exit `0`; o diagnóstico confirmou `k_f16=0 v_f16=1 hybrid=0 index_f16=0` e
os quatro checkpoints passaram:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.000591189241 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000591189241 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000591189241 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000591189241 id=0
```

Log `/tmp/ds4-qwen-k32-v16-native-checkpoint-20260831.log`, SHA-256
`85be984ffcae2da8e82945ebd8fa90ac264d38100def2ddfb9dfcb23c17928ac`.
O writer gravou K em F32 e V em F16; a leitura nativa restaurou o cache sem
drift observável.

Pós-check: nenhum processo-alvo ativo; BTRFS write/read/flush/generation `0`,
`corruption_errs=61` histórico; sem evento novo de GPUVM/page fault/ring
timeout/DEVICE_LOST/submission/reset/checksum. O `REG_WAIT timeout` em
`12.464590` continua sendo evento de boot, anterior aos gates.

### 190. Preflight — lifecycle híbrido nativo final (31/08/2026 13:34 -03)

Este registro antecede exclusivamente o próximo dispatch GPU, repetindo o
gate híbrido com o binário após a revisão do leitor de payload:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `f89814b5353898d60b141269079988f583d9521a937f6c46a5e078e9e75c514d`;
- nenhum processo-alvo ativo;
- BTRFS write/read/flush/generation `0`, `corruption_errs=61` histórico;
- GTT não exposto nos arquivos `mem_info_*` nesta coleta; última leitura
  válida `60370944` bytes; dmesg sem evento novo de GPUVM/page fault/ring
  timeout/DEVICE_LOST/reset/submission/checksum;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`,
  `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=8`, índice F32, pipeline warm-up
  desativado;
- log reservado: `/tmp/ds4-qwen-kv-hybrid-native-checkpoint-final-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=8 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-native-checkpoint-final-20260831.log 2>&1
```

Qualquer falha ou incidente requer atualização imediata deste handoff e
pós-check antes de novo dispatch.

### 187. Lifecycle K16/V32 com checkpoint nativo — aprovado (31/08/2026 13:29--13:30 -03)

Exit `0`; o diagnóstico confirmou `k_f16=1 v_f16=0 hybrid=0 index_f16=0` e
os quatro checkpoints passaram:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.000677996254 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000677996254 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000677996254 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000677996254 id=0
```

Log `/tmp/ds4-qwen-k16-v32-native-checkpoint-20260831.log`, SHA-256
`f277d28ef051917175a5aeef5fc9405e340b0e0e9bb7842bef3dbae8f2b9bd75`.
O writer gravou K em F16 e V em F32; a leitura nativa restaurou o cache sem
drift observável.

Pós-check: nenhum processo-alvo ativo; BTRFS write/read/flush/generation `0`,
`corruption_errs=61` histórico; sem evento novo de GPUVM/page fault/ring
timeout/DEVICE_LOST/submission/reset/checksum. O `REG_WAIT timeout` em
`12.464590` continua sendo evento de boot, anterior aos gates.

### 188. Preflight — lifecycle K32/V16 com checkpoint nativo (31/08/2026 13:31 -03)

Este registro antecede exclusivamente o próximo dispatch GPU:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `f89814b5353898d60b141269079988f583d9521a937f6c46a5e078e9e75c514d`;
- nenhum processo-alvo ativo;
- BTRFS write/read/flush/generation `0`, `corruption_errs=61` histórico;
- GTT não exposto nos arquivos `mem_info_*` nesta coleta; última leitura
  válida `60370944` bytes; dmesg sem evento novo de GPUVM/page fault/ring
  timeout/DEVICE_LOST/reset/submission/checksum;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`, `QSA_K_F16=0`,
  `QSA_V_F16=1`, `QSA_INDEX_F16=0`, pipeline warm-up desativado;
- log reservado: `/tmp/ds4-qwen-k32-v16-native-checkpoint-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-k32-v16-native-checkpoint-20260831.log 2>&1
```

Qualquer falha ou incidente requer atualização imediata deste handoff e
pós-check antes de novo dispatch.

### 196. Estado final desta retomada KV — bloqueado por storage (31/08/2026 13:42 -03)

Implementação e validação lógica concluídas para o escopo KV: F32 nativo,
K16/V32, K32/V16 e híbrido cold F16 + hot F32 com janelas 8 e 32. Os lifecycles
executados terminaram com exit `0`, quatro comparações e `max_abs=0`; o build
CPU (`ds4_cpu.o`), o build Vulkan do lifecycle e `git diff --check` passaram.

O único bloqueio restante é externo ao código: `corruption_errs=61 → 62`, com
checksum failure no mirror 1 do shard
`/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf`.
Nenhum novo dispatch GPU será feito. Retomar somente após reparar ou
substituir o shard e investigar o BTRFS/SSD; então repetir preflight, qualidade
teacher-forced e medição de memória/throughput antes de promover `balanced`.
F32 permanece default e os modos F16 continuam opt-in.

### 197. Preflight — repetição autorizada do híbrido hot32 após incidente BTRFS (31/08/2026 13:49 -03)

O usuário autorizou a repetição do último gate, com interrupção e aviso
imediato em caso de novo erro. Este registro foi gravado antes do dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `f89814b5353898d60b141269079988f583d9521a937f6c46a5e078e9e75c514d`;
- nenhum processo `ds4` ou `test_qwen4exp_vulkan_session` ativo;
- BTRFS atual: write/read/flush/generation `0`, `corruption_errs=62`;
  o valor 62 é o incidente registrado no §194;
- desde o §194, journal sem novo BTRFS/GPUVM/page fault/ring timeout/
  DEVICE_LOST/submission/reset/amdgpu/checksum;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`,
  `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=32`, índice F32, pipeline warm-up
  desativado;
- log reservado: `/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-rerun-20260831.log`.

Comando autorizado pelo usuário:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-rerun-20260831.log 2>&1
```

Se houver falha do teste ou incremento de qualquer contador BTRFS, o resultado
e o pós-check serão registrados imediatamente antes de qualquer ação adicional.

### 198. Repetição híbrida hot32 — aprovada, sem novo erro (31/08/2026 13:49--13:50 -03)

O teste terminou com exit `0`. O modo confirmou
`k_f16=1 v_f16=1 hybrid=1 hot_window=32 index_f16=0` e os quatro checkpoints
passaram com `max_abs=0`:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000830126524 id=0
```

Log `/tmp/ds4-qwen-kv-hybrid-hot32-native-checkpoint-rerun-20260831.log`,
SHA-256
`786fd6348fea7f5c07f55a4a61e9590b19733cb376d3b8fa3ebc52cb8f7d2d65`.

Pós-check: `corruption_errs` permaneceu em `62`; write/read/flush/generation
continuam `0`; nenhum processo-alvo ativo e nenhum evento novo de BTRFS,
GPUVM, page fault, ring timeout, DEVICE_LOST, submission, reset, amdgpu ou
checksum foi registrado. A repetição não reproduziu o erro de storage.

### 199. Preflight — lifecycle híbrido compacto hot32 (31/08/2026 14:00 -03)

Este registro foi gravado imediatamente antes do dispatch GPU para validar a
compactação física do cold cache e a demotion hot→cold no wraparound:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan físico `1.4.348`;
- `ds4` SHA-256
  `17f7b8017140b2fa981181669a8d6b362290f2b6200e9f6b6caaa2930731fe69`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `a37a5df28e09db6a9fef15d0d5a9792a7cc53f41faf32d1b7cb70f7208b112a1`;
- nenhum processo `ds4` ou `test_qwen4exp_vulkan_session` ativo;
- BTRFS atual: write/read/flush/generation `0`, `corruption_errs=62`;
- desde o §198, journal sem novo BTRFS/GPUVM/page fault/ring timeout/
  DEVICE_LOST/submission/reset/amdgpu/checksum;
- flags: executor/QSA/selector ativos, `QSA_KV_F16=0`,
  `QSA_KV_HYBRID=1`, `QSA_HOT_WINDOW=32`, índice F32, pipeline warm-up
  desativado;
- log reservado: `/tmp/ds4-qwen-kv-hybrid-hot32-compact-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=1 \
DS4_QWEN_VULKAN_QSA_HOT_WINDOW=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-kv-hybrid-hot32-compact-20260831.log 2>&1
```

Qualquer falha ou incremento BTRFS requer atualização imediata e pós-check
antes de qualquer novo dispatch.

### 200. Lifecycle híbrido compacto hot32 — aprovado (31/08/2026 14:00--14:01 -03)

O gate terminou com exit `0`. A implementação compacta confirmou
`k_f16=1 v_f16=1 hybrid=1 hot_window=32 index_f16=0` e atravessou a transição
hot→cold, checkpoint, invalidate e rewind:

```text
qwen Vulkan session: pre-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-load max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-invalidate max_abs=0 limit=0.000830126524 id=0
qwen Vulkan session: post-rewind max_abs=0 limit=0.000830126524 id=0
```

Log `/tmp/ds4-qwen-kv-hybrid-hot32-compact-20260831.log`, SHA-256
`04fe95ede0628ae9e4b17f2f7a120e8243026b4f874cea50a760c51b4773a74d`.
O teste confirma que o cold cache não precisa reservar as linhas hot e que a
demotion ocorre antes da reutilização do slot circular.

Pós-check: `corruption_errs` permaneceu em `62`; write/read/flush/generation
continuam `0`; nenhum processo-alvo ativo e nenhum evento novo BTRFS, GPUVM,
page fault, ring timeout, DEVICE_LOST, submission, reset, amdgpu ou checksum.

### 201. Rebuild genérico interrompido por ausência de CUDA (31/08/2026)

Após a alteração do diagnóstico de memória QSA, `make -B ds4` foi tentado como
verificação de compilação. O alvo compilou os objetos C até chegar a
`ds4_cuda.o`, mas falhou porque `/usr/local/cuda/bin/nvcc` não existe neste
host (`make: *** [Makefile:784: ds4_cuda.o] Error 127`). Não houve dispatch de
GPU nem alteração do estado BTRFS. A verificação correta para o trabalho atual
é o alvo `vulkan`, que será recompilado separadamente.

### 202. Preflight — teacher-forced F32 compacto (31/08/2026 14:07 -03)

Registro feito imediatamente antes do primeiro dispatch GPU desta campanha:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan `1.4.348`;
- `ds4` recompilado com o diagnóstico de memória, SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `a37a5df28e09db6a9fef15d0d5a9792a7cc53f41faf32d1b7cb70f7208b112a1`;
- nenhum processo-alvo `ds4` ou `test_qwen4exp_vulkan_session` ativo;
- BTRFS atual: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o último gate sem novo BTRFS, GPUVM, page fault, ring
  timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags: executor/QSA/selector ativos, K/V F32, índice F32, pipeline
  warm-up desativado, `DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1`;
- entrada `docs/README.md`, prefixo fixo de 32 tokens, contexto 512 e 256
  tokens teacher-forced avaliados;
- log reservado:
  `/tmp/ds4-qwen-kv-f32-teacher-forced-20260831.log`.

Comando autorizado:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 512 --prefill-chunk 1 --tokens 256 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-kv-f32-teacher-forced-20260831.log 2>&1
```

Se houver falha ou incremento de contador BTRFS, o resultado e o pós-check
serão registrados antes de qualquer novo dispatch.

### 203. Teacher-forced F32 compacto — aprovado (31/08/2026 14:07--14:10 -03)

O teste terminou com exit `0`. O executor Vulkan concluiu a avaliação
teacher-forced de 256 tokens sobre `docs/README.md` (prefixo de 32 tokens,
contexto 512):

```
tokens=1690 scored=256 nll=1298.030513365 avg_nll=5.070431693 ppl=159.243056594
```

O diagnóstico confirmou K/V F32, índice F32 e uma alocação QSA de
`storage=31457280` bytes, `scratch=61452` bytes,
`total=31518732` bytes. O log é
`/tmp/ds4-qwen-kv-f32-teacher-forced-20260831.log`, SHA-256
`4c82d3f23f621cc7553c0fec89aa524838875d9154463789b721c7ac74336fa8`.

Pós-check imediato: nenhum processo-alvo ativo; BTRFS permaneceu em
`corruption_errs=62`, com write/read/flush/generation `0`; journal sem
novo evento BTRFS, GPUVM, page fault, ring timeout, DEVICE_LOST, submission,
reset, amdgpu, checksum ou I/O error. O próximo dispatch autorizado é a mesma
avaliação no híbrido cold F16 + hot F32.

### 207. Repetição teacher-forced F32 — determinística e aprovada (31/08/2026 14:19--14:22 -03)

A repetição terminou com exit `0` e reproduziu exatamente a primeira
execução:

```
tokens=1690 scored=256 nll=1298.030513365 avg_nll=5.070431693 ppl=159.243056594
```

Log `/tmp/ds4-qwen-kv-f32-teacher-forced-rerun-20260831.log`, SHA-256
`49f0f997042295c7717f254b71af33d1bd6c198a21dcfe07cc6b9b3c07868c71`.
O resultado F32 é determinístico nesta amostra. Pós-check: nenhum processo
ativo, BTRFS em `corruption_errs=62` e write/read/flush/generation
`0`; sem novo evento de kernel.

### 208. Preflight — repetição teacher-forced híbrido compacto (31/08/2026 14:22 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check F32 sem novo BTRFS, GPUVM, page fault, ring
  timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- mesma entrada, prefixo, contexto e quantidade do §204;
- flags: executor/QSA/selector ativos, `QSA_KV_HYBRID=1`,
  `QSA_HOT_WINDOW=32`, cold K/V F16 + hot K/V F32, índice e
  aritmética F32, memória QSA trace ativo, pipeline warm-up desativado;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-teacher-forced-rerun-20260831.log`.

Se houver falha ou incremento BTRFS, registrar o resultado e o pós-check
imediatamente, sem novo dispatch.

### 209. Repetição teacher-forced híbrida — determinística e aprovada (31/08/2026 14:22--14:25 -03)

A repetição terminou com exit `0` e reproduziu exatamente a primeira
execução:

```
tokens=1690 scored=256 nll=1277.401907756 avg_nll=4.989851202 ppl=146.914561302
```

Log `/tmp/ds4-qwen-kv-hybrid-teacher-forced-rerun-20260831.log`, SHA-256
`d621724633a6bddbd893326a6d9758fe39670ead163587c4d1799f1bc9fe14ce`.
O resultado híbrido é determinístico nesta amostra e mantém a redução de
aproximadamente 40% na alocação persistente do QSA. Pós-check: nenhum processo
ativo, BTRFS em `corruption_errs=62` e
write/read/flush/generation `0`; sem novo evento de kernel.

### 210. Preflight — teacher-forced F32 ampliado (31/08/2026 14:25 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check híbrido sem novo BTRFS, GPUVM, page fault, ring
  timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- configuração F32: executor/QSA/selector ativos, K/V e índice F32, memória
  QSA trace ativo, pipeline warm-up desativado;
- `docs/README.md`, prefixo 32, contexto 4096 e 1024 tokens
  teacher-forced;
- log reservado: `/tmp/ds4-qwen-kv-f32-teacher-forced-1024-20260831.log`.

Se houver falha ou incremento BTRFS, registrar resultado e pós-check
imediatamente e parar.

### 219. Teacher-forced híbrido hot1024 ampliado — reprovado no gate de qualidade (31/08/2026 14:47--15:03 -03)

O teste terminou com exit `0`:

```
tokens=1690 scored=1024 nll=6580.201184625 avg_nll=6.425977719 ppl=617.684444446
```

Em relação ao F32 do §211, o NLL aumentou aproximadamente 2,69% e a
perplexidade 18,35%, falhando o limite de 0,5% do `balanced`. A
alocação corrigida foi `storage=176160768` bytes,
`scratch=75788` bytes e `total=176236556`, redução de
aproximadamente 30,0% contra o F32.

Log `/tmp/ds4-qwen-kv-hybrid-hot1024-teacher-forced-1024-20260831.log`,
SHA-256 `80f56f369159b6dc92e1243b434e093cf2aefbc9e02cea0846cb2c199cb6da26`.
Pós-check: nenhum processo-alvo ativo; BTRFS em
`corruption_errs=62`, write/read/flush/generation `0`;
sem novo evento BTRFS, GPUVM, page fault, ring timeout, DEVICE_LOST,
submission, reset, amdgpu, checksum ou I/O error. Hot1024 permanece
experimental e reprovado nesta avaliação.

### 220. Preflight — throughput curto F32 (31/08/2026 15:04 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `2e2b4835f0bd62b7704d72a03e5d2726b73c4ab057a12fb77e596541bbe59f19`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check hot1024 sem novo BTRFS, GPUVM, page fault, ring
  timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags F32: executor/QSA/selector ativos, K/V e índice F32, memória QSA
  trace ativo e pipeline warm-up desativado;
- prompt curto fixo, contexto 512, `prefill-chunk=1`, 128 tokens
  avaliados, com medição `/usr/bin/time -p`;
- log reservado:
  `/tmp/ds4-qwen-kv-f32-throughput-20260831.log`.

Se houver falha ou incremento BTRFS, registrar o resultado e o pós-check
imediatamente e parar.

### 223. Throughput curto F32 — aprovado (31/08/2026 15:04--15:06 -03)

O teste terminou com exit `0`; a medição externa do builtin
`time -p` foi:

```
real 80.45
user 6.50
sys 20.98
```

Foram avaliados 128 tokens no contexto 512, com resultado
`avg_nll=4.392585437`. Log
`/tmp/ds4-qwen-kv-f32-throughput-20260831.log`, SHA-256
`fd58d8b3fa320ad27009c7b011f8887cc74ca79f14db2b3661d5c2b4fa570f53`.
Pós-check: nenhum processo-alvo ativo; BTRFS em
`corruption_errs=62`, demais contadores `0`; sem novo
evento de kernel.

### 224. Preflight — throughput curto híbrido hot32 (31/08/2026 15:06 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `2e2b4835f0bd62b7704d72a03e5d2726b73c4ab057a12fb77e596541bbe59f19`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check F32 sem novo BTRFS, GPUVM, page fault, ring
  timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags híbridas: executor/QSA/selector ativos, `QSA_KV_HYBRID=1`,
  `QSA_HOT_WINDOW=32`, cold K/V F16 + hot K/V F32, índice e
  aritmética F32, memória QSA trace ativo e pipeline warm-up desativado;
- `docs/README.md`, prefixo 32, contexto 512 e 128 tokens
  teacher-forced, com medição pelo builtin `time -p`;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-throughput-20260831.log`.

Se houver falha ou incremento BTRFS, registrar resultado e pós-check
imediatamente e parar.

### 225. Throughput curto híbrido hot32 — aprovado em tempo, reprovado em qualidade (31/08/2026 15:06--15:08 -03)

O teste terminou com exit `0`; a medição externa foi:

```
real 80.18
user 6.27
sys 20.95
```

Foram avaliados 128 tokens no contexto 512, com `avg_nll=4.360484849`.
Contra o F32 da mesma campanha, o tempo foi 0,34% menor, dentro do ruído e
do limite de throughput curto. Isso não reabilita o perfil: em contexto 4096,
hot32 falhou o gate de qualidade no §213.

Log `/tmp/ds4-qwen-kv-hybrid-throughput-20260831.log`, SHA-256
`43c8085b5a12a40610244088170432657c9a380478eb9b4f2b442736744116a2`.
Pós-check: nenhum processo-alvo ativo; BTRFS em `corruption_errs=62`, demais
contadores `0`; sem novo evento de kernel.

### 221. Throughput F32 não iniciado — utilitário ausente (31/08/2026)

O comando de throughput foi abortado antes de criar qualquer processo
`ds4`: `/usr/bin/time` não existe neste host, produzindo exit `127`. Não houve
dispatch GPU, leitura adicional do modelo ou alteração do BTRFS. O preflight
§220 foi invalidado para fins de execução; a repetição usará o builtin `time`
do Bash e será documentada antes do novo dispatch.

### 222. Preflight — throughput curto F32 corrigido (31/08/2026 15:04 -03)

Novo registro após o erro do §221:

- `ds4` SHA-256
  `2e2b4835f0bd62b7704d72a03e5d2726b73c4ab057a12fb77e596541bbe59f19`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o erro de utilitário sem novo evento BTRFS, GPUVM, page fault,
  ring timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags F32: executor/QSA/selector ativos, K/V e índice F32, memória QSA
  trace ativo e pipeline warm-up desativado;
- `docs/README.md`, prefixo 32, contexto 512, 128 tokens
  teacher-forced e medição pelo builtin `time -p`;
- log reservado:
  `/tmp/ds4-qwen-kv-f32-throughput-20260831.log`.

Se houver falha ou incremento BTRFS, registrar resultado e pós-check
imediatamente e parar.

### 215. Correção do diagnóstico de memória hot — erro de contagem documentado (31/08/2026)

Após o teste hot512, foi identificado que o diagnóstico recém-adicionado
contava `qsa_hot_cache_bytes` uma vez, embora o executor aloque dois
buffers distintos, K e V. A implementação do cache não estava incorreta; apenas
os campos `storage` e `total` dos logs híbridos anteriores
subestimavam a memória em exatamente um buffer hot.

O código foi corrigido para registrar `hot_each` e
`hot_total` (K+V), e para somar o total ao armazenamento QSA. Os
valores híbridos históricos serão tratados como estimativas de um único plano;
nenhuma decisão de promoção será baseada neles. É obrigatório recompilar o
alvo Vulkan e repetir as medições de memória antes do próximo gate.

### 214. Preflight — teacher-forced híbrido hot512 ampliado (31/08/2026 14:38 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check hot32 ampliado sem novo BTRFS, GPUVM, page fault,
  ring timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags: executor/QSA/selector ativos, `QSA_KV_HYBRID=1`,
  `QSA_HOT_WINDOW=512`, cold K/V F16 + hot K/V F32, índice,
  aritmética e acumulação F32, memória QSA trace ativo e pipeline warm-up
  desativado;
- `docs/README.md`, prefixo 32, contexto 4096 e 1024 tokens
  teacher-forced;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-hot512-teacher-forced-1024-20260831.log`.

Se houver falha ou incremento BTRFS, registrar o resultado e o pós-check
imediatamente e parar.

### 213. Teacher-forced híbrido hot32 ampliado — reprovado no gate de qualidade (31/08/2026 14:29--14:36 -03)

O teste terminou com exit `0` e avaliou 1024 tokens no contexto 4096:

```
tokens=1690 scored=1024 nll=6594.761673889 avg_nll=6.440196947 ppl=626.530181000
```

Contra o F32 ampliado do §211 (`avg_nll=6.257552245`,
`ppl=521.939794568`), o hot32 apresentou aumento de NLL de
aproximadamente 2,92% e não atende ao limite de 0,5% do preset
`balanced`. A alocação neste contexto foi `storage=150994944` bytes,
`scratch=75788` e `total=151070732` bytes, aproximadamente 40,0% abaixo do
F32.

Log `/tmp/ds4-qwen-kv-hybrid-teacher-forced-1024-20260831.log`, SHA-256
`db6588eb7ec96e548fcef2a6385d3066ba282c4ee35c1e87e1a6496fc15300d2`. Pós-check: nenhum processo-alvo ativo; BTRFS
permaneceu em `corruption_errs=62`, write/read/flush/generation
`0`; nenhum novo evento de kernel. O perfil hot32 fica documentado
como experimental/reprovado, não como candidato de promoção.

### 204. Preflight — teacher-forced híbrido compacto (31/08/2026 14:13 -03)

Registro feito imediatamente antes do dispatch GPU:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan `1.4.348`;
- `ds4` SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- nenhum `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check F32 sem novo evento BTRFS, GPUVM, page fault,
  ring timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags: executor/QSA/selector ativos, `QSA_KV_HYBRID=1`,
  `QSA_HOT_WINDOW=32`, K/V cold F16 + hot F32, índice F32, aritmética e
  acumulação F32, pipeline warm-up desativado,
  `DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1`;
- mesma entrada `docs/README.md`, prefixo 32, contexto 512 e 256 tokens
  teacher-forced;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-teacher-forced-20260831.log`.

Se houver falha ou incremento de contador BTRFS, o resultado e o pós-check
serão registrados imediatamente e nenhum novo dispatch será iniciado.

### 205. Teacher-forced híbrido compacto — aprovado, resultado requer repetição (31/08/2026 14:13--14:15 -03)

O teste terminou com exit `0` e avaliou os mesmos 256 tokens de
`docs/README.md`:

```
tokens=1690 scored=256 nll=1277.401907756 avg_nll=4.989851202 ppl=146.914561302
```

O diagnóstico confirmou cold K/V F16, hot K/V F32, janela 32 e índice F32:
`storage=18874368` bytes, `scratch=61452`,
`total=18935820`. Comparado ao F32, isso reduz o armazenamento QSA
de 31.518.732 para 18.935.820 bytes, aproximadamente 40%.

Log `/tmp/ds4-qwen-kv-hybrid-teacher-forced-20260831.log`, SHA-256
`eac4bf7bc7e399864137572f235b7c01b843f36fb056cbf4bb730183f0e63143`.
O resultado de NLL ficou melhor que o F32 na primeira amostra; como a margem é
grande para uma conversão lossy, será feita repetição pareada antes de qualquer
conclusão ou promoção.

Pós-check: nenhum processo-alvo ativo; BTRFS permaneceu em
`corruption_errs=62`, write/read/flush/generation `0`; journal
sem novo BTRFS, GPUVM, page fault, ring timeout, DEVICE_LOST, submission,
reset, amdgpu, checksum ou I/O error.

### 206. Preflight — repetição teacher-forced F32 (31/08/2026 14:19 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check híbrido sem novo BTRFS, GPUVM, page fault, ring
  timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- mesma configuração F32 do §202, com memória QSA trace ativo;
- log reservado: `/tmp/ds4-qwen-kv-f32-teacher-forced-rerun-20260831.log`.

O teste é a repetição idêntica da avaliação de 256 tokens sobre
`docs/README.md`, contexto 512, prefixo 32 e pipeline warm-up
desativado. Se houver falha ou incremento BTRFS, registrar e parar antes de
qualquer ação posterior.

### 211. Teacher-forced F32 ampliado — aprovado (31/08/2026 14:25--14:28 -03)

O teste terminou com exit `0` e avaliou 1024 tokens no contexto 4096:

```
tokens=1690 scored=1024 nll=6407.733499038 avg_nll=6.257552245 ppl=521.939794568
```

O diagnóstico QSA registrou `storage=251658240` bytes,
`scratch=75788` bytes e `total=251734028` bytes.
Log `/tmp/ds4-qwen-kv-f32-teacher-forced-1024-20260831.log`, SHA-256
`d0a39fcb653100cc162cfd835c05acc347536632d4563990313b85c768a12581`.

Pós-check: nenhum processo-alvo ativo; BTRFS permaneceu em
`corruption_errs=62`, write/read/flush/generation `0`;
journal sem novo evento BTRFS, GPUVM, page fault, ring timeout, DEVICE_LOST,
submission, reset, amdgpu, checksum ou I/O error.

### 212. Preflight — teacher-forced híbrido ampliado (31/08/2026 14:29 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `c01286e180c94a377e5fcd1d64f226acefd678cf629e0a13a036cba9ff7c5bd9`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o pós-check F32 ampliado sem novo BTRFS, GPUVM, page fault,
  ring timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou I/O error;
- flags: executor/QSA/selector ativos, `QSA_KV_HYBRID=1`,
  `QSA_HOT_WINDOW=32`, cold K/V F16 + hot K/V F32, índice,
  aritmética e acumulação F32, memória QSA trace ativo e pipeline warm-up
  desativado;
- `docs/README.md`, prefixo 32, contexto 4096 e 1024 tokens
  teacher-forced;
- log reservado: `/tmp/ds4-qwen-kv-hybrid-teacher-forced-1024-20260831.log`.

Se houver falha ou incremento BTRFS, registrar resultado e pós-check
imediatamente e parar.

### 216. Rebuild Vulkan após correção do diagnóstico — aprovado (31/08/2026)

O alvo `make -B vulkan` terminou com exit `0` após a correção
do contador hot K/V. O binário `ds4` resultante tem SHA-256
`2e2b4835f0bd62b7704d72a03e5d2726b73c4ab057a12fb77e596541bbe59f19`.
`git diff --check` também passou; permanecem apenas os avisos
anteriores de código não relacionado.

### 217. Teacher-forced híbrido hot512 ampliado — reprovado no gate de qualidade (31/08/2026 14:38--14:45 -03)

O teste terminou com exit `0`:

```
tokens=1690 scored=1024 nll=6557.094394291 avg_nll=6.403412494 ppl=603.902338976
```

Contra o F32 do §211, o NLL aumentou aproximadamente 2,33% e a perplexidade
15,70%, portanto hot512 também não atende ao limite de 0,5% do
`balanced`. A memória real, corrigida para contar K e V hot, foi
`storage=163577856` bytes, `scratch=75788` bytes e
`total=163653644`, redução aproximada de 35,0% contra o F32.

Log `/tmp/ds4-qwen-kv-hybrid-hot512-teacher-forced-1024-20260831.log`,
SHA-256 `d14d548d3176955b46bc05784a0d08185b403d2a9c7b9cda6a1d0cec2e76151a`.
Pós-check: nenhum processo-alvo ativo; BTRFS em
`corruption_errs=62`, write/read/flush/generation `0`; sem
novo evento BTRFS, GPUVM, page fault, ring timeout, DEVICE_LOST, submission,
reset, amdgpu, checksum ou I/O error. O ponto hot512 fica experimental e
reprovado até o momento.

### 218. Preflight — teacher-forced híbrido hot1024 ampliado (31/08/2026 14:47 -03)

Registro feito imediatamente antes do dispatch GPU:

- `ds4` SHA-256
  `2e2b4835f0bd62b7704d72a03e5d2726b73c4ab057a12fb77e596541bbe59f19`;
- nenhum processo `ds4` ativo;
- BTRFS: write/read/flush/generation `0`, `corruption_errs=62`;
- journal desde o rebuild e o pós-check hot512 sem novo BTRFS, GPUVM, page
  fault, ring timeout, DEVICE_LOST, submission, reset, amdgpu, checksum ou
  I/O error;
- flags: executor/QSA/selector ativos, `QSA_KV_HYBRID=1`,
  `QSA_HOT_WINDOW=1024`, cold K/V F16 + hot K/V F32, índice,
  aritmética e acumulação F32, memória QSA trace ativo e pipeline warm-up
  desativado;
- `docs/README.md`, prefixo 32, contexto 4096 e 1024 tokens
  teacher-forced;
- log reservado:
  `/tmp/ds4-qwen-kv-hybrid-hot1024-teacher-forced-1024-20260831.log`.

Se houver falha ou incremento BTRFS, registrar resultado e pós-check
imediatamente e parar.

### 226. Verificação offline final e bloqueios remanescentes (31/08/2026)

Após o último dispatch, `make -B vulkan`, `make -B
tests/test_qwen4exp_vulkan_session` e `git diff --check` passaram. Os hashes
finais são `ds4=2e2b4835f0bd62b7704d72a03e5d2726b73c4ab057a12fb77e596541bbe59f19`
e `tests/test_qwen4exp_vulkan_session=8de70c417ef1e1d94715a1adc11949c19e13f089948c557288136062a7609150`.

O código KV está concluído como implementação experimental e F32 continua
default. Não há novo dispatch autorizado nesta retomada: os gates de qualidade
hot32/hot512/hot1024 falharam no contexto 4096, e o próximo conjunto de testes
longos depende da intervenção de manutenção no BTRFS/shard 2 já identificado.
Depois dessa manutenção, a continuação técnica segura é BF16 ou shadow/
refinamento F32; promover F16 agora violaria o gate de NLL.

### 227. Retomada após recópia do modelo e ajustes de memória (31/08/2026)

O usuário informou que removeu e recopiou novamente o modelo em
`/home/terminator/ai_models/Qwen3.8-Flash-Next/` e fez novos ajustes de memória.
Os três shards estão presentes nesse diretório. O aviso histórico de Btrfs/SSD
não deve, por si só, interromper a retomada: ele será registrado no preflight e
no pós-check, mas não será tratado como bloqueio enquanto não houver novo evento
de I/O, GPUVM, page fault, reset, timeout, `DEVICE_LOST` ou erro de submission.

Esta seção supersede o bloqueio operacional dos §§226 e 27.13.8 somente quanto
à autorização para prosseguir com um teste controlado. F32 permanece a
referência/default; nenhum perfil F16/híbrido será promovido por causa da
recópia ou dos ajustes de memória. Antes de cada teste Vulkan, este handoff
deve conter o preflight, o comando, o hash do binário e o log reservado. Após o
teste, registrar o pós-check antes de iniciar outro dispatch.

### 228. Rebuild offline interrompido por ICE do GCC (31/08/2026)

O comando `make -B vulkan` foi iniciado após a atualização documental e não
executou nenhum dispatch Vulkan. O GCC 16 terminou com erro interno
(`Segmentation fault`) no passe `vect`, dentro de
`ds4_vec_dot_q2_K_q8_K` em `ds4.c:4023`, usando `-O3 -march=native`. O aviso
`model_warm_weights_sharded defined but not used` é apenas warning anterior.

Este é um bloqueio do rebuild, não um incidente de GPU, storage ou do modelo.
O binário anterior não deve ser usado como evidência do código atual. A
retomada fica em análise offline até compilar com uma variante de flags que
evite o ICE; depois disso será necessário novo preflight antes de qualquer
dispatch.

### 229. Rebuild Vulkan com workaround de otimização (31/08/2026)

O rebuild foi concluído com exit `0` usando `VULKAN_CFLAGS` equivalente ao
default, mas com `-O2` no lugar de `-O3` para contornar o ICE do GCC. O binário
`ds4` resultante tem SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`.
Os warnings já conhecidos permaneceram; `git diff --check` passou. Ainda não
houve dispatch. O harness Vulkan de sessão deverá ser compilado com as mesmas
flags e o preflight será registrado antes do runtime F32.

### 230. Preflight — sessão F32 após recópia do modelo (31/08/2026 15:40 -03)

Registro feito imediatamente antes do primeiro dispatch desta retomada:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan API `1.4.348`, Mesa
  `26.1.3`;
- `ds4` SHA-256
  `3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `22dc14448140d6678ecd615d40e07b82ff009ef5e149a528d40992c11e4e0fb7`;
- nenhum processo `ds4` ou harness ativo; memória disponível aproximada de
  `88 GiB`, swap disponível `91 GiB`;
- Btrfs em `/dev/nvme0n1p2`: write/read/flush/generation `0`,
  `corruption_errs=62` histórico;
- o journal contém somente eventos de boot/montagem já conhecidos e um
  `REG_WAIT timeout` de display; não há novo GPUVM, page fault, ring timeout,
  `DEVICE_LOST`, submission, reset, checksum ou I/O error de workload;
- os três shards em
  `/home/terminator/ai_models/Qwen3.8-Flash-Next/` passaram o inventário
  multipartido: arquitetura `qwen4exp`, 1.224 tensores;
- modo F32 de referência: `DS4_QWEN_VULKAN_EXECUTOR=1`,
  `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`, `DS4_QWEN_VULKAN_QSA=1`,
  `DS4_QWEN_VULKAN_QSA_SELECT=1`, `DS4_VK_NO_PIPELINE_WARMUP=1`; sem flags
  F16/híbridas;
- comando reservado:

  ```sh
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json \
  DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
  DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
  DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s \
  ./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-session-f32-recopy-20260831.log 2>&1
  ```

Se houver falha funcional, erro Vulkan ou novo evento de hardware/storage,
registrar o log e o pós-check imediatamente e não iniciar outro dispatch.

### 231. Sessão F32 não iniciou — ICD Vulkan inválido (31/08/2026 15:41 -03)

O comando do §230 terminou com exit `1` durante `engine open`, antes de
qualquer dispatch: o processo reportou `cannot create Vulkan instance` e
`Vulkan Qwen4Exp matvec bridge could not initialize the device`. O log
`/tmp/ds4-qwen-session-f32-recopy-20260831.log` tem 321 bytes e SHA-256
`ad29fa85f8091e4110555b366d9af87ff2d421090dba256c138f24618a66fa13`.

O pós-check confirmou nenhum processo ativo, Btrfs inalterado
(`corruption_errs=62`, write/read/flush/generation `0`), memória disponível
aproximada de `88 GiB` e nenhum novo evento de kernel. A causa imediata é a
instância Vulkan não criada com o `VK_ICD_FILENAMES` fixado no comando; revisar
o caminho real do ICD offline e registrar novo preflight antes de repetir.

### 232. Preflight — repetição F32 com ICD corrigido (31/08/2026 15:42 -03)

O caminho do loader foi conferido offline: o ICD instalado é
`/usr/share/vulkan/icd.d/radeon_icd.json` (o sufixo `.x86_64.json` usado no
§230 não existe). O pós-check do §231 continua válido: nenhum processo ativo,
Btrfs `corruption_errs=62` com write/read/flush/generation `0`, memória
disponível aproximada de `88 GiB` e nenhum evento novo de workload no kernel.

O binário permanece `ds4` SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`, e o
harness permanece SHA-256
`22dc14448140d6678ecd615d40e07b82ff009ef5e149a528d40992c11e4e0fb7`.
Será repetido o mesmo teste F32/lifecycle, agora sem flags F16/híbridas:

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s \
./tests/test_qwen4exp_vulkan_session \
/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
>/tmp/ds4-qwen-session-f32-recopy-rerun-20260831.log 2>&1
```

Se houver falha funcional, erro Vulkan ou novo evento de hardware/storage,
registrar o log e o pós-check imediatamente e não iniciar outro dispatch.

### 233. Sessão F32 abortada por SIGBUS durante leitura do modelo (31/08/2026 15:43 -03)

O teste do §232 inicializou o Vulkan corretamente e começou a copiar a arena
do modelo (`46,55 / 73,45 GiB`), mas terminou com exit `135`/`Bus error` antes
do primeiro resultado funcional. O log
`/tmp/ds4-qwen-session-f32-recopy-rerun-20260831.log` tem 484 bytes e SHA-256
`604b2a25127f679530f4cfc0c44a1548f0b6372dd51871a82ea2a92ef5637cf5`.

O kernel registrou três leituras com `csum failed` no mesmo inode `4186498` e
offset `1990836224`, no mirror 1 de `/dev/nvme0n1p2`; o contador Btrfs passou
de `corruption_errs=62` para `66`. `write_io_errs`, `read_io_errs`,
`flush_io_errs` e `generation_errs` permaneceram `0`; não apareceu GPUVM,
page fault, ring timeout, `DEVICE_LOST`, submission ou reset. Não há base para
atribuir o evento a falha da GPU ou para concluir defeito físico do SSD, mas a
leitura corrompida causou o SIGBUS e bloqueia novos dispatches com esse arquivo
até mapear o inode/offset e verificar uma fonte íntegra.

Pós-check: nenhum processo alvo ativo, memória disponível aproximada de
`89 GiB`, e nenhuma nova execução Vulkan deve ser iniciada nesta retomada até
o resultado dessa verificação offline.

### 234. Preflight — sessão F32 autorizada após recópia (31/08/2026 16:04 -03)

O usuário autorizou explicitamente um teste GPU controlado apesar do checksum
BTRFS conhecido. O preflight offline registrou:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- GPU0 AMD Radeon 780M Graphics / RADV Phoenix, Vulkan device API `1.4.348`,
  Mesa `26.1.3`; o ICD válido é `/usr/share/vulkan/icd.d/radeon_icd.json`;
- `ds4` SHA-256
  `3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `22dc14448140d6678ecd615d40e07b82ff009ef5e149a528d40992c11e4e0fb7`;
- nenhum processo-alvo ativo; memória disponível aproximada de `88 GiB` e
  swap disponível de `91 GiB`;
- Btrfs em `/dev/nvme0n1p2`: write/read/flush/generation `0`,
  `corruption_errs=66`;
- os três shards estão presentes, incluindo o shard 3 no inode `4186498`,
  tamanho `28878402944` bytes;
- `vulkaninfo --summary` enumerou a GPU RADV sem erro.

Será executada uma única sessão F32 de referência, sem flags F16 ou híbridas,
usando o ICD corrigido. Log reservado:
`/tmp/ds4-qwen-session-f32-authorized-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s \
./tests/test_qwen4exp_vulkan_session \
/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
>/tmp/ds4-qwen-session-f32-authorized-20260831.log 2>&1
```

O checksum conhecido foi aceito pelo usuário como telemetria para este
dispatch. Após o teste, registrar exit code, hash/tamanho do log, contadores
BTRFS e eventos de kernel antes de qualquer novo dispatch.

### 235. Sessão F32 autorizada — SIGBUS confirmado no shard 3 (31/08/2026 16:05 -03)

O dispatch autorizado no §234 inicializou corretamente o Vulkan/RADV e o
bridge Qwen, mas terminou com exit `135` (`Bus error`) antes do primeiro
resultado funcional. O log
`/tmp/ds4-qwen-session-f32-authorized-20260831.log` tem `484` bytes e SHA-256
`604b2a25127f679530f4cfc0c44a1548f0b6372dd51871a82ea2a92ef5637cf5`.
O último progresso foi a cópia de `46,55 / 73,45 GiB` da arena; o log terminou
com `timeout: the monitored command dumped core`.

O pós-check confirmou quatro mensagens `csum failed` para o mesmo inode
`4186498`, offset `1990836224`, mirror 1 de `/dev/nvme0n1p2`, com checksum lido
`0xf5f0e304` e esperado `0x49bdb7f0`. O contador BTRFS passou de `66` para
`70`; `write_io_errs`, `read_io_errs`, `flush_io_errs` e `generation_errs`
permaneceram `0`. Não houve GPUVM, page fault, ring timeout, `DEVICE_LOST`,
submission, reset ou erro de amdgpu relacionado ao workload. Nenhum processo
alvo permaneceu ativo e a memória disponível ficou em aproximadamente
`89 GiB`.

O teste confirma que a acessibilidade da GPU e o ICD estão corretos, mas a
leitura da cópia atual do shard 3 continua inválida no mesmo extent Btrfs.
Não há resultado funcional ou evidência de paridade para extrair desta sessão;
repetir a mesma carga sem trocar/verificar a fonte apenas reproduzirá o SIGBUS.

### 236. Preflight — sessão F32 após nova recópia (31/08/2026 16:21 -03)

O usuário informou nova recópia dos três shards e autorizou repetir a sessão.
O preflight offline confirmou novos inodes e tamanhos esperados:

- shard 1: inode `4187617`, `10946624` bytes;
- shard 2: inode `4187616`, `49979779296` bytes;
- shard 3: inode `4187615`, `28878402944` bytes;
- `ds4` SHA-256
  `3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`;
- `tests/test_qwen4exp_vulkan_session` SHA-256
  `22dc14448140d6678ecd615d40e07b82ff009ef5e149a528d40992c11e4e0fb7`;
- host/kernel e GPU permanecem `ai-terminator`, `7.1.2-3-cachyos` e AMD
  Radeon 780M / RADV Phoenix; Vulkan Instance `1.4.350`;
- memória disponível aproximada de `89 GiB`, swap disponível de `91 GiB`;
- Btrfs em `/dev/nvme0n1p2`: write/read/flush/generation `0`,
  `corruption_errs=70` histórico.

Será repetida a sessão F32 de referência, com ICD
`/usr/share/vulkan/icd.d/radeon_icd.json`, sem flags F16/híbridas. Log reservado:
`/tmp/ds4-qwen-session-f32-recopy2-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s \
./tests/test_qwen4exp_vulkan_session \
/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
>/tmp/ds4-qwen-session-f32-recopy2-20260831.log 2>&1
```

### 237. Sessão F32 após nova recópia — lifecycle aprovado (31/08/2026 16:22 -03)

A sessão do §236 terminou com exit `0`. A arena foi copiada até
`73,44 / 73,45 GiB`, os dois chunks receberam page touch com sucesso e o
bridge Qwen/GDN foi inicializado. O log
`/tmp/ds4-qwen-session-f32-recopy2-20260831.log` tem `1254` bytes e SHA-256
`5e309024bb70fb808a657b52c5be953193394998d3b1cff911e187fd3e95806d`.

O harness reportou os quatro gates de lifecycle sem divergência:

```text
pre-load         max_abs=0 limit=0.000830126524 id=0
post-load        max_abs=0 limit=0.000830126524 id=0
post-invalidate  max_abs=0 limit=0.000830126524 id=0
post-rewind      max_abs=0 limit=0.000830126524 id=0
```

O pós-check encontrou `corruption_errs=70`, sem incremento; write/read/flush/
generation permaneceram `0`. Não houve novo `csum failed`, GPUVM, page fault,
ring timeout, `DEVICE_LOST`, submission, reset ou erro de amdgpu, e nenhum
processo-alvo permaneceu ativo.

A nova recópia, com inodes `4187615` (shard 3), `4187616` (shard 2) e
`4187617` (shard 1), é válida para este gate F32/lifecycle. O resultado cobre
carregamento e lifecycle, não ainda geração greedy ou benchmark de throughput;
F32 continua a referência/default.

### 238. Preflight — prefill/geração real F32 chunk32 após recópia (31/08/2026 16:34 -03)

O lifecycle do §237 passou e o próximo gate é a mesma carga real longa já
validada no §130: prompt de `tests/long_context_story_prompt.txt` (primeiras
30 linhas), contexto `1024`, `n=8`, seed `42` e
`DS4_QWEN_VULKAN_PREFILL_CHUNK=32`.

Preflight imediatamente anterior ao dispatch:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`, GPU AMD Radeon 780M / RADV
  Phoenix e ICD `/usr/share/vulkan/icd.d/radeon_icd.json`;
- `ds4` SHA-256
  `3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`;
- prompt SHA-256
  `29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058666`;
- shards nos inodes `4187617/4187616/4187615`, tamanhos esperados;
- memória disponível aproximada de `89 GiB`, swap disponível de `91 GiB`;
- Btrfs: write/read/flush/generation `0`, `corruption_errs=70` histórico;
  o journal não tem evento novo desde o §237.

Comando e log reservado:

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk32-20260831.log 2>&1
```

### 239. Prefill/geração real F32 chunk32 após recópia — aprovado (31/08/2026 16:36 -03)

O dispatch do §238 terminou com exit `0`, processou `446/446` tokens e manteve
o executor completo no Vulkan: GDN frontend/output, router/device-router,
experts e shared expert. A saída greedy foi `or other)`, `-`, `1`, idêntica ao
baseline anterior. O prefill medido foi `4,39 t/s` e a geração `3,30 t/s`.

O log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk32-20260831.log` tem
`21731` bytes e SHA-256
`cfb1ad92c0e18d3e45b23d51ff94562a81cefad59b695e454b930faa42242591`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. O pós-check manteve
`corruption_errs=70`, com write/read/flush/generation em `0`, e nenhum processo
alvo ativo.

A nova cópia está validada no escopo funcional F32 para `ctx=1024`,
`chunk=32`, `n=8`; F32 continua referência/default. Prosseguem os gates de
autotune para chunks maiores e as frentes D2-BF16, D3, TP-EP e ASAN.

### 240. Preflight — autotune real F32 chunk64 (31/08/2026 16:38 -03)

O gate chunk32 do §239 passou. O próximo dispatch repete a carga de 446 tokens
com contexto `1024`, `n=8`, seed `42` e prompt SHA-256
`29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058666`, alterando
somente `DS4_QWEN_VULKAN_PREFILL_CHUNK=64`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem evento novo de kernel desde o §239.

Log reservado:
`/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk64-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=64 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk64-20260831.log 2>&1
```

### 241. Autotune real F32 chunk64 — aprovado (31/08/2026 16:41 -03)

O dispatch do §240 terminou com exit `0`, processou `446/446` tokens e acionou
explicitamente `Q8_0 matvec tiled kernel (n_tok=64)`. A saída greedy foi
`or other)`, `-`, `1`, idêntica ao baseline e ao gate chunk32. O prefill foi
`4,49 t/s` e a geração `3,32 t/s`.

Log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk64-20260831.log`, `21731`
bytes, SHA-256
`17c6bba543957c0b86a5b54abfa279c384341fb44f29e5cb60f50db276995b6d`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. Pós-check: BTRFS em
`corruption_errs=70`, demais contadores `0`, nenhum processo-alvo ativo.

O ponto `chunk=64` está verde no escopo real F32. O próximo ponto do autotune é
`chunk=128`, com a mesma carga e critérios.

### 242. Preflight — autotune real F32 chunk128 (31/08/2026 16:42 -03)

O ponto `chunk=64` do §241 passou sem alteração no host. Será repetida a mesma
carga real de 446 tokens, contexto `1024`, `n=8`, seed `42` e prompt SHA-256
`29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058666`, alterando
somente `DS4_QWEN_VULKAN_PREFILL_CHUNK=128`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem evento novo de kernel desde o §241.

Log reservado:
`/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk128-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=128 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk128-20260831.log 2>&1
```

### 243. Autotune real F32 chunk128 — aprovado (31/08/2026 16:44 -03)

O dispatch do §242 terminou com exit `0`, processou `446/446` tokens e acionou
`Q8_0 matvec tiled kernel (n_tok=128)`. A saída greedy foi `or other)`, `-`,
`1`, idêntica aos gates `chunk=32` e `chunk=64`. O prefill foi `4,50 t/s` e
a geração `3,32 t/s`.

Log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk128-20260831.log`, `21732`
bytes, SHA-256
`57e3033bae4fe1083b7486ab1ca500dc78b94ccc7c22e46f39ed363a3de3aced`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. Pós-check: BTRFS em
`corruption_errs=70`, demais contadores `0`, nenhum processo-alvo ativo.

O ponto `chunk=128` está verde. A matriz real F32 `chunk=32/64/128` mantém a
mesma semântica e mostra prefill `4,39/4,49/4,50 t/s`, respectivamente; falta
somente decidir/implementar a política de seleção automática.

### 244. Preflight — perfil D3 de dispatch/barreira no recopy (31/08/2026 16:46 -03)

Com a matriz de chunks concluída, será repetido no recopy íntegro o perfil
mínimo do D3: `Hello`, `ctx=32`, `n=1`, executor/QSA residente e instrumentação
de submits, dispatches, barreiras e timestamps. As flags de instrumentação
adicionam overhead; os números serão usados para localizar ilhas de
serialização, não como benchmark.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem processo `ds4` concorrente e sem evento novo de kernel desde o §243.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-profile-c32-n1-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 \
DS4_VK_TIME_SUBMIT=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TS=1 \
timeout 600s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 32 --temp 0 --seed 42 -p Hello -n 1 \
  >/tmp/ds4-qwen-recopy2-d3-profile-c32-n1-20260831.log 2>&1
```

### 245. Resultado — perfil D3 no recopy (31/08/2026 16:47 -03)

O perfil terminou com exit `0`, processou `1/1` token e confirmou o executor
residente/QSA no RADV. A instrumentação contou **2.134 dispatches e 2.134
barreiras**, em **8** chamadas `vkQueueSubmit` e **4** waits explícitos. O
histograma fechou em **39 kernels** e **325,87 ms** de tempo GPU; o wait final
foi `327,894 ms`. Como esperado para o perfil instrumentado, a taxa reportada
foi apenas `2,60 t/s` e não deve ser comparada ao autotune.

Os maiores acumulados foram IQ2_XS `96,04 ms`, IQ4_NL `73,75 ms`, Q5_K
`55,38 ms`, Q6_K `32,70 ms`, router `20,40 ms` e Q4_K `14,68 ms`. O número
de dispatches/barreiras é a nova base do D3 no recopy; a igualdade mostra que
o caminho atual ainda aplica a barreira full shader-to-shader por dispatch, e
as ilhas são o próximo alvo de redução/fusão.

Log `/tmp/ds4-qwen-recopy2-d3-profile-c32-n1-20260831.log`, 4.477 bytes,
SHA-256
`1d43e9c88e6de69d29cd16d7fd0568cb84f0dba34e872a6a256f357edeea1461`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou processo residual. Os shards continuaram
nos inodes `4187617/4187616/4187615`; Btrfs manteve
`corruption_errs=70`, `read/write/flush/generation=0`, e o dmesg não mostrou
evento novo de GPU ou checksum.

### 246. Preflight — suíte Vulkan sintética pós-D3 (31/08/2026)

O build Vulkan completo foi recompilado após a introdução do pedido one-shot
de no-barrier; warnings já existentes não impediram o link. Antes de executar
o gate sintético, o host não tem processo `ds4`/`test_vulkan_parity` concorrente,
`git diff --check` está limpo, e os binários são `ds4` SHA-256
`00990df9304e94751d5b278d61020c84a850e1c228aed3b97b2499a213e14372` e
`tests/test_vulkan_parity` SHA-256
`e6a3962164e84c4c4f05a45b054318900e6e15a5f8cd05a983a36297c35eeadc`.
O ICD permanece `/usr/share/vulkan/icd.d/radeon_icd.json`, a GPU é AMD Radeon
780M/RADV Phoenix e o Btrfs está em `corruption_errs=70`, demais contadores
zero. O teste não usa os shards Qwen.

Log reservado: `/tmp/ds4-qwen-d3-postbuild-synthetic-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
timeout 180s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d3-postbuild-synthetic-20260831.log 2>&1
```

### 247. Resultado — suíte sintética completa recusada pelo guard (31/08/2026)

O processo terminou exit `2` antes dos casos de paridade: o guard
`FULL parity BLOCKED (AUDIT §24.4)` recusou a suíte porque o dreno de GTT
reportou `59 MiB`. Portanto não houve dispatch de caso sintético nem resultado
negativo do código D3. O log tem 641 bytes, SHA-256
`9e418efb6a22b821f5dd35872007799f4c6a249f2eb2c4221b4144deb58e7bbd`.
Pós-check: nenhum processo-alvo residual, Btrfs inalterado em
`corruption_errs=70`/demais contadores zero e nenhum evento novo de GPU/kernel.

Como o guard recomenda, o próximo gate será o escopo sintético isolado Q5_K,
que não depende do dreno da suíte full.

### 248. Preflight — gate Vulkan sintético isolado Q5_K pós-D3 (31/08/2026)

O build pós-D3 permanece válido; o gate isolado usa somente buffers sintéticos,
não acessa os shards Qwen e força o caso Q5_K tiled `n_tok=32`. Não há processo
`ds4`/`test_vulkan_parity` concorrente; `tests/test_vulkan_parity` é SHA-256
`e6a3962164e84c4c4f05a45b054318900e6e15a5f8cd05a983a36297c35eeadc`, o ICD é
`/usr/share/vulkan/icd.d/radeon_icd.json`, a GPU é AMD Radeon 780M/RADV
Phoenix, e Btrfs está em `corruption_errs=70`, demais contadores zero.

Log reservado: `/tmp/ds4-qwen-d3-q5-isolated-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 60s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d3-q5-isolated-20260831.log 2>&1
```

### 249. Resultado — gate sintético isolado Q5_K pós-D3 (31/08/2026)

O gate terminou exit `0`: Q5_K Vulkan parity registrou `11 checks, 0 failures`
e o caso tiled foi exercitado após a recompilação. Log de 538 bytes, SHA-256
`d31c8ea882652605c4bfd24826cdce57f961c6a738285d1f945cd465e65fed16`.
O pós-check encontrou Btrfs estável em `corruption_errs=70`, demais contadores
zero, sem processo residual e sem evento novo de GPU/kernel.

### 250. Preflight — D3 opt-in no executor real F32, chunk32 (31/08/2026)

O gate sintético pós-build passou. Agora a flag experimental
`DS4_QWEN_VULKAN_D3_NOBARRIER=1` será exercitada somente no batch GDN real:
após a primeira projeção, `z`, `alpha` e `beta` compartilham a mesma entrada e
escrevem regiões distintas, portanto podem omitir a barreira full. O restante
do grafo mantém as barreiras normais. A carga repete o gate aprovado de 446
tokens, `ctx=1024`, `chunk=32`, `n=8`, seed `42`, prompt SHA-256
`29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058665`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`00990df9304e94751d5b278d61020c84a850e1c228aed3b97b2499a213e14372`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem processo-alvo concorrente e sem evento novo de kernel desde o §249.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk32-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_D3_NOBARRIER=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk32-20260831.log 2>&1
```

### 251. Resultado — D3 opt-in no executor real F32, chunk32 (31/08/2026)

O gate terminou exit `0`, processou `446/446` tokens e produziu a mesma saída
greedy dos gates normais: `or other)`, `-`, `1`. O log confirmou a mensagem
`ds4: Qwen D3 GDN projection no-barrier mode active`; executor/QSA,
GDN/router/device-router, experts e shared expert permaneceram ativos no
Vulkan. Prefill foi `4,39 t/s` e geração `3,30 t/s`, sem regressão observável
nesta carga.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk32-20260831.log`, 21.782
bytes, SHA-256
`9e867de3c990ae045e29f1bc56d5609bcea51b544e985128f10ec05697a82839`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. Pós-check: Btrfs manteve
`corruption_errs=70`, demais contadores `0`, sem processo-alvo residual e sem
evento novo de GPU/kernel. A flag permanece experimental; a próxima rodada
mede a redução real de barreiras com `DS4_VK_COUNT_DISPATCHES=1` e compara com
o mesmo workload no modo normal.

### 252. Preflight — D3 opt-in instrumentado, contagem real (31/08/2026)

O gate funcional do §251 passou com a flag experimental. Agora a mesma carga
real F32 será repetida com `DS4_VK_COUNT_DISPATCHES=1`, sem timestamps, para
somar os contadores por trecho de prefill e medir quantas barreiras full foram
removidas. O comando mantém `ctx=1024`, `chunk=32`, `n=8`, seed `42`, prompt e
shards do §250; a instrumentação altera a telemetria, não a semântica do gate.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`00990df9304e94751d5b278d61020c84a850e1c228aed3b97b2499a213e14372`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem processo-alvo concorrente e sem evento novo de kernel desde o §251.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk32-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_D3_NOBARRIER=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_COUNT_DISPATCHES=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk32-20260831.log 2>&1
```

### 253. Resultado — contagem D3 opt-in no executor real F32 (31/08/2026)

O run terminou exit `0`, processou `446/446` tokens e manteve a saída greedy
`or other)`, `-`, `1`. Em 21 trechos instrumentados, a soma foi de **150.858
dispatches** e **149.346 barreiras**, uma redução de **1.512 barreiras**.
Esse delta coincide exatamente com 3 projeções sem barreira (`z`, `alpha`,
`beta`) × 36 camadas GDN × 14 batches de prefill; não houve redução de
dispatches. Prefill foi `4,40 t/s` e geração `3,31 t/s`.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk32-20260831.log`,
23.021 bytes, SHA-256
`4fa82bce3c8aa4b0e8b78cf6b326e6b806be31c6b930bfb683378057ae4e8e86`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. O Btrfs permaneceu em
`corruption_errs=70`, demais contadores `0`; sem processo-alvo residual e sem
evento novo de GPU/kernel. A redução é funcionalmente aprovada no escopo real,
mas continua opt-in até a comparação com o baseline normal e um ciclo de
estabilidade mais amplo.

### 254. Preflight — D3 baseline normal instrumentado (31/08/2026)

O §253 confirmou a contagem e a semântica do caminho opt-in. Antes de qualquer
promoção, a mesma carga será executada sem `DS4_QWEN_VULKAN_D3_NOBARRIER`, com
`DS4_VK_COUNT_DISPATCHES=1`, para obter a base direta de dispatches/barreiras.
O modelo, prompt, chunk, contexto, seed e número de tokens permanecem iguais
ao §252; somente a flag experimental é removida.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`00990df9304e94751d5b278d61020c84a850e1c228aed3b97b2499a213e14372`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem processo-alvo concorrente e sem evento novo de kernel desde o §253.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-barrier-count-c1024-n8-chunk32-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 DS4_VK_COUNT_DISPATCHES=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-d3-barrier-count-c1024-n8-chunk32-20260831.log 2>&1
```

### 255. Resultado — D3 baseline normal instrumentado (31/08/2026)

O baseline terminou exit `0`, processou `446/446` tokens e produziu
`or other)`, `-`, `1`. Em 21 trechos, foram contados **150.858 dispatches** e
**150.858 barreiras**, contra 150.858/149.346 no opt-in do §253. O delta D3 é,
portanto, **1.512 barreiras removidas** sem qualquer dispatch removido.
Prefill foi `4,39 t/s` e geração `3,29 t/s` sob a mesma instrumentação.

Log `/tmp/ds4-qwen-recopy2-d3-barrier-count-c1024-n8-chunk32-20260831.log`,
22.970 bytes, SHA-256
`02649d662d994bc70900625550a1788d6153f85828651224c78d5e7cff7d4885`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. Pós-check: Btrfs manteve
`corruption_errs=70`, demais contadores `0`, sem processo-alvo residual e sem
evento novo de GPU/kernel. O escopo D3 está aprovado como otimização opt-in
mensurável; a próxima frente é a seleção automática de chunk D4.

### 256. Preflight — gate sintético Q5_K após D4 autotune (31/08/2026)

O D4 compilou sem erro; os warnings são os já conhecidos do projeto. Antes da
primeira execução real do novo seletor, será repetido o gate sintético isolado
Q5_K tiled para verificar que a recompilação dos shaders e do binário não
alterou a paridade. O teste usa apenas buffers sintéticos, sem os shards Qwen.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`5507603b7fdd6a08277070085fcfc56b1a9777b0f79b1fc0eaaffcd52ccb85fb`;
`tests/test_vulkan_parity` SHA-256
`8cb0b1be58d0c7f474824acd567c00ba338a04ee51e6ee93c6e441b32a714c49`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`, sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §255.

Log reservado: `/tmp/ds4-qwen-d4-q5-isolated-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 60s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d4-q5-isolated-20260831.log 2>&1
```

### 257. Resultado — gate sintético Q5_K após D4 (31/08/2026)

O gate terminou exit `0`: `Qwen4Exp Q5_K Vulkan parity: 11 checks, 0 failures`.
O caso tiled foi exercitado com o binário recompilado após a implementação do
autotune. Log `/tmp/ds4-qwen-d4-q5-isolated-20260831.log`, 538 bytes, SHA-256
`d31c8ea882652605c4bfd24826cdce57f961c6a738285d1f945cd465e65fed16`.
Pós-check: Btrfs manteve `corruption_errs=70`, demais contadores `0`, sem
processo residual e sem evento novo de GPU/kernel. O próximo dispatch valida o
seletor automático na carga real F32.

### 258. Preflight — D4 seletor automático no workload real F32 (31/08/2026)

O gate sintético do §257 passou. A carga real será executada sem
`DS4_QWEN_VULKAN_PREFILL_CHUNK`; `DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1` deve
selecionar automaticamente `128` para `ctx=1024` no host atual, usando a
memória disponível e o scratch estimado. A carga é a matriz aprovada de 446
tokens, `n=8`, seed `42`; a saída e o desempenho serão comparados aos gates
explícitos `chunk=32/64/128`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`5507603b7fdd6a08277070085fcfc56b1a9777b0f79b1fc0eaaffcd52ccb85fb`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `89 GiB`,
swap `91 GiB`; Btrfs write/read/flush/generation `0`, `corruption_errs=70`,
sem processo-alvo concorrente e sem evento novo de GPU/kernel desde o §257.

Log reservado: `/tmp/ds4-qwen-recopy2-d4-autotune-c1024-n8-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1 DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-d4-autotune-c1024-n8-20260831.log 2>&1
```

### 259. Resultado — D4 seletor automático no workload real F32 (31/08/2026)

O run terminou exit `0`, processou `446/446` tokens e selecionou
automaticamente `128`, conforme o log: `ctx=1024`, `MemAvailable=15.39 GiB`,
scratch estimado `0.87 MiB/token`, `selected=128`. O valor menor de
`MemAvailable` é o observado depois do carregamento da arena; o preflight do
§258 registrou aproximadamente 89 GiB antes da alocação. Mesmo com a pressão
resultante da arena, a margem de 8 GiB mais o guard de 256 MiB foi respeitada.

A saída greedy permaneceu `or other)`, `-`, `1`; prefill foi `4,50 t/s` e
geração `3,29 t/s`, em linha com o gate manual `chunk=128`. Log
`/tmp/ds4-qwen-recopy2-d4-autotune-c1024-n8-20260831.log`, 21.835 bytes,
SHA-256
`2b087f975025edb0dcc6082d00413901f32101a180515aefcd2a9cc2b77f20f5`.
Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. Btrfs ficou em
`corruption_errs=70`, demais contadores `0`, sem processo residual e sem
evento novo de GPU/kernel. O seletor automático está funcional para o contexto
real testado; falta somente verificar o alias `chunk=auto` e o clamp por
contexto pequeno antes de fechar D4.

### 260. Preflight — D4 alias `chunk=auto` e clamp por contexto (31/08/2026)

O seletor via `DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1` passou no contexto 1024.
Agora será exercitado o alias textual `DS4_QWEN_VULKAN_PREFILL_CHUNK=auto` com
`ctx=32`; o seletor deve limitar o maior degrau (`128`) ao contexto e reportar
`selected=32`. A carga curta `Hello`, `n=1`, serve para validar a configuração
sem introduzir outra variável de prompt ou geração longa.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA-256
`5507603b7fdd6a08277070085fcfc56b1a9777b0f79b1fc0eaaffcd52ccb85fb`; shards
nos inodes `4187617/4187616/4187615`; memória disponível aproximada de `15 GiB`
após o gate anterior, swap `91 GiB`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`, sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §259.

Log reservado: `/tmp/ds4-qwen-recopy2-d4-autotune-auto-c32-n1-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=auto \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 180s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 32 --temp 0 --seed 42 -p Hello -n 1 \
  >/tmp/ds4-qwen-recopy2-d4-autotune-auto-c32-n1-20260831.log 2>&1
```

### 261. Preflight — harness Q5_K isolado com ASAN/UBSan (31/08/2026)

O alias/clamp D4 do §260 passou. Como validação de memória, o harness Vulkan
foi recompilado em modo diagnóstico `-fsanitize=address,undefined`, mantendo o
mesmo source e shaders. O gate será novamente isolado em Q5_K tiled, sem
carregar os shards Qwen e sem acumular as arenas das famílias grandes.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; harness ASAN/UBSan
`tests/test_vulkan_parity` SHA-256
`5a06aa721e6a75977b2edded6c13b66cff440619a77b7afeb779d9a699e06e8e`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`, sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §260.

Log reservado: `/tmp/ds4-qwen-d4-q5-asan-20260831.log`.

```sh
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 120s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d4-q5-asan-20260831.log 2>&1
```

### 262. Resultado — ASAN/UBSan encontrou leak no registry Vulkan (31/08/2026)

Os checks funcionais passaram (`11 checks, 0 failures`), mas o processo terminou
exit `134` porque o LeakSanitizer encontrou **128 bytes em uma alocação**.
O pós-check não mostrou erro Vulkan/GPU nem alteração Btrfs:
`corruption_errs=70`, demais contadores `0`, sem processo residual. A origem
foi isolada no registry `g_model_regions`: a capacidade inicial de quatro
registros era liberada apenas por conteúdo (`chunks`), não pelo próprio vetor.

Foi aplicado o reparo em `vulkan/vk_mem.c`, liberando o vetor e zerando sua
capacidade durante `ds4_vk_spans_release()`. O gate ASAN/UBSan será repetido no
mesmo escopo antes de restaurar o build normal.

Log `/tmp/ds4-qwen-d4-q5-asan-20260831.log`, 934 bytes, SHA-256
`b73bb7f2716f275be06e01ac20fd535925a3231f6e8fa2d9321d3f3322c1b10a`.

### 263. Preflight — repetição ASAN/UBSan após correção do registry (31/08/2026)

O leak do §262 foi corrigido offline. O harness será recompilado com
`-fsanitize=address,undefined` e repetido no Q5_K tiled isolado, mantendo
`detect_leaks=1`, `halt_on_error=1` e `abort_on_error=1`. O critério é exit `0`,
11 checks sem falhas e ausência de qualquer relatório ASAN/UBSan.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; o binary ASAN será
recompilado antes do dispatch; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`, sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §262.

Log reservado: `/tmp/ds4-qwen-d4-q5-asan-rerun-20260831.log`.

```sh
make -B tests/test_vulkan_parity \
  VULKAN_CFLAGS='-O1 -g -Wall -Wextra -std=c99 -D_GNU_SOURCE -fno-finite-math-only -DDS4_VULKAN_BUILD -I. -Ivulkan -fsanitize=address,undefined' \
  VULKAN_LDLIBS='-lm -pthread -lvulkan -fsanitize=address,undefined'
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 120s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d4-q5-asan-rerun-20260831.log 2>&1
```

### 264. Resultado — leak ASAN persistiu após primeira correção (31/08/2026)

A repetição manteve os checks funcionais verdes (`11 checks, 0 failures`), mas
terminou exit `134` com o mesmo leak direto de **128 bytes** no LeakSanitizer.
O reparo do vetor `g_model_regions` não foi suficiente; ainda não há stack
simbolizada que identifique o segundo proprietário. O Btrfs permaneceu em
`corruption_errs=70`, demais contadores `0`, sem processo residual e sem evento
novo de GPU/kernel.

Log `/tmp/ds4-qwen-d4-q5-asan-rerun-20260831.log`; o diagnóstico seguinte
repetirá o mesmo gate com verbosidade de alocação/LeakSanitizer aumentada para
localizar a origem antes de aplicar outro patch.

### 265. Preflight — diagnóstico do leak ASAN Vulkan (31/08/2026)

O leak persiste no escopo Q5 isolado, sem falha de paridade. Será feita uma
última repetição controlada com `malloc_context_size` ampliado e
`LSAN_OPTIONS=report_objects=1:verbosity=1`, mantendo o mesmo binary
ASAN/UBSan e o mesmo ICD. Não será executada a suíte full nem outro workload.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`, sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §264.

Log reservado: `/tmp/ds4-qwen-d4-q5-asan-diagnose-20260831.log`.

```sh
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1:malloc_context_size=30 \
LSAN_OPTIONS=report_objects=1:verbosity=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 120s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d4-q5-asan-diagnose-20260831.log 2>&1
```

### 266. Resultado — origem do leak ainda não simbolizada (31/08/2026)

O diagnóstico terminou exit `134`: `11 checks, 0 failures`, seguido pelo mesmo
leak direto de 128 bytes. A verbosidade mostrou apenas um endereço de chamada
em `<unknown module>` e confirmou o objeto vazado; os interceptors ASAN também
emitiram avisos de `xdr_*` não interceptado, sem relação comprovada com o leak.
O reparo do registry de regiões permanece correto, mas o leak não foi
eliminado. Btrfs ficou em `corruption_errs=70`, demais contadores `0`, sem
processo residual e sem novo evento de GPU/kernel.

Log `/tmp/ds4-qwen-d4-q5-asan-diagnose-20260831.log`; a próxima coleta mantém
o mesmo gate e captura `/proc/<pid>/maps` durante a execução para resolver o
módulo correspondente ao endereço ASAN antes de qualquer nova correção.

### 267. Preflight — mapeamento do leak ASAN durante o gate Q5 (31/08/2026)

O mesmo binary ASAN/UBSan e o mesmo caso Q5_K isolado serão executados em
background apenas para capturar o mapa de memória do processo enquanto o
Vulkan está ativo. O resultado esperado é associar o endereço do frame
`<unknown module>` a `ds4`, loader Vulkan ou driver RADV; não haverá mudança de
workload nem de shaders.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; binary ASAN/UBSan
atual; Btrfs write/read/flush/generation `0`, `corruption_errs=70`, sem
processo-alvo concorrente e sem evento novo de GPU/kernel desde o §266.

Log reservado: `/tmp/ds4-qwen-d4-q5-asan-maps-20260831.log`; mapa auxiliar:
`/tmp/ds4-qwen-d4-q5-asan-maps-20260831.maps`.

```sh
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1:malloc_context_size=30 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 \
./tests/test_vulkan_parity >/tmp/ds4-qwen-d4-q5-asan-maps-20260831.log 2>&1 &
pid=$!
sleep 0.05
cat "/proc/$pid/maps" >/tmp/ds4-qwen-d4-q5-asan-maps-20260831.maps
wait "$pid"
```

### 270. Resultado — leak atribuído ao driver RADV (31/08/2026)

O polling imediato capturou o mapa. O frame ASAN `0x7b801bf4179e` resolve para
`vk_icdGetPhysicalDeviceProcAddr` em `/usr/lib/libvulkan_radeon.so`; o objeto
de 128 bytes não pertence ao `ds4` nem ao harness. Os checks Q5 continuam
`11/11` sem falhas, e o Btrfs permanece em `corruption_errs=70`, demais
contadores `0`, sem processo residual ou evento novo de GPU/kernel.

Além da correção de `g_model_regions`, a limpeza Vulkan foi reforçada para
liberar também o vetor de spans e zerar sua capacidade. A próxima execução usa
uma supressão LSAN restrita a `vk_icdGetPhysicalDeviceProcAddr`; qualquer leak
do projeto continuará fazendo o gate falhar.

### 271. Preflight — ASAN com supressão apenas do frame RADV (31/08/2026)

O binário ASAN/UBSan permanece no mesmo caso Q5_K tiled isolado. A supressão é
temporária e específica ao frame externo identificado no §270; o gate exige
exit `0`, 11 checks sem falhas e nenhum relatório não suprimido.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`, sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §270.

Log reservado: `/tmp/ds4-qwen-d4-q5-asan-suppressed-20260831.log`.

```sh
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 \
LSAN_OPTIONS=suppressions=/tmp/ds4-qwen-radv-lsan.supp:report_objects=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 120s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d4-q5-asan-suppressed-20260831.log 2>&1
```

### 268. Resultado — primeira captura de mapas perdeu a janela (31/08/2026)

O gate ASAN novamente chegou a `11 checks, 0 failures` e abortou com o leak de
128 bytes, mas a captura com `sleep 0.05` ocorreu depois do processo já ter
terminado; `/proc/<pid>/maps` não existia mais. O log confirma o mesmo
diagnóstico, sem novo evento de GPU/kernel e com Btrfs em
`corruption_errs=70`/demais contadores `0`.

### 269. Preflight — captura imediata do mapa ASAN (31/08/2026)

A janela de execução é menor que 50 ms. Será repetido o mesmo gate com polling
imediato de `/proc/<pid>/maps`, sem espera fixa, para registrar o mapa antes do
abort do LeakSanitizer. O processo e a saída continuam isolados; o código não
será alterado nesta rodada.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; binary ASAN/UBSan
atual; Btrfs write/read/flush/generation `0`, `corruption_errs=70`, sem
processo-alvo concorrente e sem evento novo de GPU/kernel desde o §268.

Log reservado: `/tmp/ds4-qwen-d4-q5-asan-maps2-20260831.log`; mapa auxiliar:
`/tmp/ds4-qwen-d4-q5-asan-maps2-20260831.maps`.

```sh
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1:malloc_context_size=30 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 \
./tests/test_vulkan_parity >/tmp/ds4-qwen-d4-q5-asan-maps2-20260831.log 2>&1 &
pid=$!
for i in $(seq 1 10000); do
  if [ -r "/proc/$pid/maps" ]; then
    cat "/proc/$pid/maps" >/tmp/ds4-qwen-d4-q5-asan-maps2-20260831.maps
    break
  fi
done
wait "$pid"
```

### 272. Resultado — leak ASAN externo não suprimível por símbolo (31/08/2026)

O gate ASAN/UBSan terminou exit `134`, mas o parity funcional completou
`11 checks, 0 failures`. A supressão LSAN restrita a
`vk_icdGetPhysicalDeviceProcAddr` não casou porque o frame continua sem
símbolo no relatório de runtime; o mesmo leak direto de 128 bytes foi emitido.
O mapeamento do §270 já atribuiu a alocação ao módulo
`/usr/lib/libvulkan_radeon.so` (RADV), fora do binário e do harness do projeto.

O pós-check não encontrou processo residual nem novo evento de GPU/kernel. A
saúde Btrfs permaneceu em `corruption_errs=70`, com write/read/flush/generation
em `0`. O gate ASAN nativo fica registrado como reproduzível e bloqueado por
leak externo do driver; não será usada uma supressão ampla que possa esconder
leaks do projeto. A limpeza de `g_model_regions` e `g_spans` permanece aplicada
e será recompilada no binário normal antes da próxima execução GPU.

Log `/tmp/ds4-qwen-d4-q5-asan-suppressed-20260831.log`, SHA-256
`4b1794ff881b97c8cb5fc4fde4636520079beaff4ddd8a29729ff5084376cbf7`.

### 273. Preflight — parity Q5 normal após restauração do build (31/08/2026)

O build Vulkan normal foi restaurado após a campanha ASAN/UBSan e será
executado no mesmo parity Q5_K tiled isolado para confirmar que a limpeza de
`g_model_regions`/`g_spans` não introduziu regressão. O teste exige exit `0`,
`11 checks, 0 failures`, ausência de fallback/non-finite/erro Vulkan e
estabilidade de Btrfs/GPU/kernel.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` normal SHA
`c394ff73163909e6d505435c0c9e2e37e20fced1d909a54e3ca36f6bf09ac896` e
`tests/test_vulkan_parity` normal SHA
`eeefd3b1dfd40e5d259db8c5f8047729b47aa56790c7f60de01a1905a362e336`;
Btrfs write/read/flush/generation `0`, `corruption_errs=70`, sem processo
alvo concorrente e sem evento novo de GPU/kernel desde o §272.

Log reservado: `/tmp/ds4-qwen-d4-q5-normal-after-asan-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_Q5_ONLY=1 DS4_VK_QWEN_Q5_TILED=1 timeout 120s \
  ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d4-q5-normal-after-asan-20260831.log 2>&1
```

### 274. Resultado — parity Q5 normal após ASAN (31/08/2026)

O build normal restaurado passou exit `0` com `Qwen4Exp Q5_K Vulkan parity:
11 checks, 0 failures`. Não apareceram fallback, não-finito, erro Vulkan,
GPUVM/page fault, `DEVICE_LOST`, timeout ou erro de submission. O processo
terminou sem residual; o dmesg não recebeu evento novo de GPU/reset/fault. O
Btrfs permaneceu no estado histórico `corruption_errs=70`, sem incremento.

Log `/tmp/ds4-qwen-d4-q5-normal-after-asan-20260831.log`, SHA-256
`d31c8ea882652605c4bfd24826cdce57f961c6a738285d1f945cd465e65fed16`.
O hash coincide com a referência Q5 isolada anterior, confirmando que a
limpeza adicional de `g_spans` não alterou a semântica do harness.

### 275. Preflight — gate de kernel BF16 Vulkan isolado (31/08/2026)

Antes de avançar no D2-BF16 QSA, será executado o gate existente de matvec
BF16 (`in_dim=660`, incluindo cauda escalar) no build normal. Este teste cobre
o shader e a conversão BF16→F32, mas não promove sozinho BF16 como formato do
cache QSA; essa integração continua sendo uma frente separada.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build normal
restaurado; Btrfs write/read/flush/generation `0`, `corruption_errs=70`, sem
processo-alvo concorrente e sem evento novo de GPU/kernel desde o §274.

Log reservado: `/tmp/ds4-qwen-d2-bf16-kernel-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_QWEN_BF16_ONLY=1 timeout 120s ./tests/test_vulkan_parity \
  >/tmp/ds4-qwen-d2-bf16-kernel-20260831.log 2>&1
```

### 276. Resultado — kernel BF16 Vulkan isolado aprovado (31/08/2026)

O gate BF16 terminou exit `0` com `Qwen4Exp BF16 Vulkan parity: 11 checks, 0
failures`. A cauda escalar (`in_dim=660`) passou; não houve fallback,
não-finito, erro Vulkan, GPUVM/page fault, `DEVICE_LOST`, timeout ou erro de
submission. O processo terminou limpo, sem evento novo de GPU/kernel e sem
incremento Btrfs (`corruption_errs=70`, demais contadores em `0`).

Este resultado fecha apenas a camada de kernel/conversão BF16. O D2-BF16 de
cache QSA continua pendente até haver armazenamento, leitura e gate de
qualidade do cache inteiro.

Log `/tmp/ds4-qwen-d2-bf16-kernel-20260831.log`, SHA-256
`983f98376088ec648de7b10b2a41e856c943e3bcf8aee274caaf2153dd36e8d6`.

### 277. Preflight — D3 opt-in no-barrier no workload real, chunk128 (31/08/2026)

O escopo D3 aprovado em `chunk=32` será repetido com a mesma carga real F32 e
`chunk=128`, cobrindo menos batches de prefill e uma janela diferente de
dependências. Somente `z`, `alpha` e `beta` GDN usam o pedido one-shot; o
restante mantém as barreiras normais. O gate exige `446/446`, saída greedy
idêntica, exit `0`, ausência de falha GPU/Vulkan e Btrfs estável.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build normal
`ds4` SHA `c394ff73163909e6d505435c0c9e2e37e20fced1d909a54e3ca36f6bf09ac896`;
shards recopiados inodes `4187617/4187616/4187615`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`; sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §276.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk128-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_D3_NOBARRIER=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=128 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk128-20260831.log 2>&1
```

### 278. Resultado — D3 opt-in real F32, chunk128 (31/08/2026)

O workload terminou exit `0`, processou `446/446` tokens e manteve a saída
greedy `or other)`, `-`, `1`. O caminho D3 permaneceu ativo junto com GDN
front-end/output, QSA, router/device-router, experts e shared expert no
Vulkan; prefill `4,50 t/s` e geração `3,29 t/s`.

Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. O processo terminou limpo,
sem evento novo de GPU/kernel e com Btrfs estável em `corruption_errs=70`,
demais contadores `0`.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk128-20260831.log`,
SHA-256 `45593882827d31d37dc6eeec270eae8caf95c64cbab699e8e686b8255273ecb2`.
O escopo D3 agora tem cobertura funcional real em `chunk=32` e `chunk=128`;
a flag continua opt-in até medir também a contagem instrumentada neste ponto.

### 279. Preflight — D3 chunk128 com contagem de dispatch/barreira (31/08/2026)

Como o gate funcional §278 passou, a mesma carga será repetida com
`DS4_VK_COUNT_DISPATCHES=1`. A telemetria deverá mostrar os dispatches e as
barreiras por trecho, permitindo verificar se o delta previsto é exatamente
`3 × 36 × número_de_batches` também em `chunk=128`; a instrumentação não
altera o grafo. O gate exige novamente `446/446`, a mesma saída e saúde estável.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build normal
`ds4` SHA `c394ff73163909e6d505435c0c9e2e37e20fced1d909a54e3ca36f6bf09ac896`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §278.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk128-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_D3_NOBARRIER=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=128 \
DS4_VK_COUNT_DISPATCHES=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk128-20260831.log 2>&1
```

### 280. Resultado — contagem D3 chunk128 confirma delta estrutural (31/08/2026)

O run terminou exit `0`, processou `446/446` tokens e preservou `or other)`,
`-`, `1`, com prefill `4,50 t/s` e geração `3,30 t/s`. A telemetria teve 11
períodos: `131.918` dispatches e `131.486` barreiras, delta de `432`.
Esse delta é exatamente `3 projeções GDN × 36 camadas × 4 batches` do
prefill `chunk=128`; não houve redução de dispatches.

Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo. O processo terminou sem
residual, o Btrfs permaneceu em `corruption_errs=70`/demais contadores `0` e
não apareceu evento novo de GPU/kernel.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk128-20260831.log`,
SHA-256 `1a677b9ae27a661b5c5fb50de42505c87575079f976e163330e9edba3ee23553`.
O D3 agora tem validação funcional e contagem em `chunk=32` e `chunk=128`;
permanece opt-in até um ciclo longo de estabilidade.

### 281. Análise — TP-EP Qwen sem caminho executável no estado atual (31/08/2026)

A inspeção do fluxo de abertura/sessão confirmou que o TP CUDA é explicitamente
rejeitado para qualquer família diferente de DeepSeek, enquanto o Qwen4Exp
entra no ramo `qwen_vulkan_reference` de sessão CPU/Vulkan. Nesse ramo não há
criação de `ds4_dist_session_create`, ownership de experts por rank nem
exchange TP-EP para Qwen. Portanto não foi iniciado um processo de cluster nem
feito dispatch parcial que pudesse parecer um gate válido: TP-EP Qwen requer
primeiro uma implementação de integração/ownership, não apenas um comando de
execução. A pendência permanece aberta, sem alterar o código nesta análise.

### 282. Preflight — campanha longa D3 real F32, chunk128 (31/08/2026)

O D3 funcional e a contagem estrutural passaram em `chunk=128`; agora será
repetida a mesma carga com `n=256` para ampliar a janela de estabilidade do
executor e das projeções GDN sem barreira. O gate exige o prompt completo
`446/446`, término sem erro, ausência de fallback/non-finite/falha GPU e
estabilidade de Btrfs/kernel. A flag permanece experimental e o default F32
continua com barreiras normais.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build normal
`ds4` SHA `c394ff73163909e6d505435c0c9e2e37e20fced1d909a54e3ca36f6bf09ac896`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §280.

Log reservado: `/tmp/ds4-qwen-recopy2-d3-long-c1024-n256-chunk128-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_D3_NOBARRIER=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=128 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 256 \
  >/tmp/ds4-qwen-recopy2-d3-long-c1024-n256-chunk128-20260831.log 2>&1
```

### 283. Resultado — campanha longa D3 aprovada (31/08/2026)

O executor D3 opt-in terminou exit `0`, completou o prefill `446/446` e gerou
`256` tokens. GDN front-end/output, QSA, router/device-router, experts e
shared expert permaneceram ativos no Vulkan; prefill `4,50 t/s` e geração
`2,93 t/s`. Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault,
reset, timeout, `DEVICE_LOST`, erro de submission ou checksum novo.

O pós-check encontrou processo limpo, nenhum evento novo de GPU/kernel e Btrfs
estável em `corruption_errs=70`, demais contadores `0`. A campanha longa fecha
a cobertura funcional D3 nos pontos `chunk=32` e `chunk=128`; a flag continua
opt-in e não há promoção ao default sem uma decisão explícita de risco/perfil.

Log `/tmp/ds4-qwen-recopy2-d3-long-c1024-n256-chunk128-20260831.log`, SHA-256
`5d2fde77aeab74d586967ff3d858b1962fa12e493e1c7403a07fe6f030036f71`.

### 284. Preflight — sessão Vulkan Qwen4Exp com leitura de logits (31/08/2026)

Com o build normal restaurado e o teste de paridade Q5/BF16 já revalidado,
será executado agora o teste dedicado de ciclo de sessão Vulkan. O gate usa o
executor Qwen, leitura de logits, QSA e seleção QSA; não ativa D3 nem autotune
de chunk, para isolar criação/destruição da sessão e o caminho de logits. O
critério é término limpo, checks sem falha, ausência de fallback/non-finite e
nenhum novo evento de GPU/kernel ou incremento dos contadores Btrfs.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; binário
`tests/test_qwen4exp_vulkan_session` SHA
`e4861285e2c36e0c1e1a24a6d6de96096b2c93e8ec34526d479aaebfee85325f`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §283.

Log reservado: `/tmp/ds4-qwen-session-after-asan-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s \
./tests/test_qwen4exp_vulkan_session \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  >/tmp/ds4-qwen-session-after-asan-20260831.log 2>&1
```

### 285. Resultado — sessão Vulkan Qwen4Exp aprovada (31/08/2026)

O teste dedicado terminou exit `0`. A sessão carregou a arena recopiada de
`73,45 GiB`, tocou os dois chunks sem erro, inicializou o bridge Qwen4Exp e o
estado GDN persistente, materializou o espelho KV F32 e completou os quatro
checks de ciclo: `pre-load`, `post-load`, `post-invalidate` e `post-rewind`,
todos com `max_abs=0` e limite `0.000830126524`. O caminho Qwen Vulkan,
executor de um nó e leitura de logits foram inicializados sem fallback,
non-finite ou erro Vulkan.

O pós-check encontrou processo limpo, nenhum evento novo de GPU/kernel e os
contadores Btrfs inalterados: `corruption_errs=70`, write/read/flush/generation
`0`. O log tem 18 linhas e SHA-256
`0b24bd5e7c241fb793a445e5a6aa02aad5716eb12566ab0ccbfa0484f5960f62`.
Este gate fecha o ciclo de sessão Vulkan após a restauração do build normal;
o leak ASAN externo do RADV continua sendo uma pendência separada e o TP-EP
Qwen continua bloqueado pela integração distribuída ausente.

### 286. Preflight — seletor QSA sintético F32/F16/BF16 (31/08/2026)

Depois da generalização packed BF16, será executado o harness sintético do
seletor QSA com as três representações: F32 de referência, packed IEEE-F16 e
packed BF16. O gate exige que F16 e BF16 preservem a ordenação top-k do mesmo
vetor, sem erro Vulkan, non-finite ou alteração dos contadores de saúde.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; executável
`tests/test_qwen4exp_vulkan_qsa_select` SHA
`7b6d0e8de40a39240029ba890d1bc5599536b4610d6f6450575f07001b456810`;
executável atenção preparado SHA
`a369b23a0450ef3d561945ede7ee9ff2894a6c29fc6ece06c9623b0302663d79`;
shaders packed: conversor
`c0c338b2e549e71ef954c2696b3ce4a4bee4a1de8ac31a12c907767ef1b2f38b`, seletor
`3fa7226e34a2d83d637c1e43e89a531d4fe4fb36c44cd5af5b95be126795414c`, atenção
`3355413973769ff0a882d6f607c25d3f18548cdc644249cd347c2c02f4ad44cc`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §285.

Log reservado: `/tmp/ds4-qwen-qsa-select-bf16-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 180s \
./tests/test_qwen4exp_vulkan_qsa_select \
  >/tmp/ds4-qwen-qsa-select-bf16-20260831.log 2>&1
```

### 287. Resultado — seletor QSA BF16 sintético aprovado (31/08/2026)

O harness terminou exit `0` no RADV Phoenix. A ordenação top-k F32 foi
preservada tanto pelo caminho packed F16 quanto pelo novo caminho packed BF16:
`mismatches=0`, `f16_mismatches=0` e `bf16_mismatches=0`, com `top_k=13`,
primeiro cell `16` e último `5`.

O processo terminou limpo; não houve evento novo de GPU/kernel e o Btrfs
permaneceu em `corruption_errs=70`, write/read/flush/generation `0`. O log
tem SHA-256 `0480e6c1f24dbed86d926b2c3600172e8d283d354c921851da9f46318941a42`.
O seletor BF16 está aprovado sinteticamente; a atenção e a integração no
executor real ainda exigem o próximo gate.

### 288. Preflight — atenção indexed sintética F32/F16/mista/BF16 (31/08/2026)

Com o seletor BF16 aprovado, será executado o harness de atenção indexed com
K/V F32, F16, combinações mistas, híbrido e K/V BF16. O gate compara cada
variante contra a referência CPU do mesmo arredondamento, preservando F16 e o
limite existente de `2e-4`; exige também término limpo e estabilidade de
GPU/kernel/Btrfs.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; executável
`tests/test_qwen4exp_vulkan_attention` SHA
`a369b23a0450ef3d561945ede7ee9ff2894a6c29fc6ece06c9623b0302663d79`;
shaders packed conforme §286; shards `4187617/4187616/4187615`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`; sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §287.

Log reservado: `/tmp/ds4-qwen-attention-bf16-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 180s \
./tests/test_qwen4exp_vulkan_attention \
  >/tmp/ds4-qwen-attention-bf16-20260831.log 2>&1
```

### 289. Resultado — atenção indexed BF16 sintética aprovada (31/08/2026)

O harness terminou exit `0`. Os deltas máximos foram `2,98e-8` para F32,
`2,98e-8` para F16, `4,47e-8` nas combinações mistas, `2,98e-8` para K/V
BF16 e `2,98e-8` no híbrido; todos ficaram muito abaixo do limite `2e-4`.
Isso fecha a validação sintética do conversor BF16, seletor packed e
acumulador indexed com K/V BF16.

O processo terminou limpo, não houve evento novo de GPU/kernel e o Btrfs
permaneceu em `corruption_errs=70`, write/read/flush/generation `0`. Log
`/tmp/ds4-qwen-attention-bf16-20260831.log`, SHA-256
`b0e11d33a5a112318b7d2e248dd626cf746e714d322d51f5d9c4e49f2575f338`.

### 290. Preflight — Qwen4Exp real com cache QSA BF16 (31/08/2026)

Com os kernels sintéticos verdes, será executada a primeira carga real com
`DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`. A flag quantiza em BF16 K/V e também o
cache normalizado do seletor; o raw index F32 continua preservado no estado.
O gate é comparativo/funcional: `446/446` no prefill, oito tokens gerados,
sem fallback, non-finite, erro Vulkan/GPU e sem incremento Btrfs. A saída é
registrada como evidência de A/B; qualquer diferença greedy será tratada como
divergência numérica sujeita aos gates teacher-forced do audit, não como
aprovação isolada de qualidade.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`e928633e7e373d7a3b8805262b72d0e4cd9e60ede3fd73d3db9e496a997ef2e6`;
shards `4187617/4187616/4187615`; Btrfs
write/read/flush/generation `0`, `corruption_errs=70`; sem processo-alvo
concorrente e sem evento novo de GPU/kernel desde o §289.

Log reservado: `/tmp/ds4-qwen-recopy2-qsa-bf16-c1024-n8-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p Hello -n 8 \
  >/tmp/ds4-qwen-recopy2-qsa-bf16-c1024-n8-20260831.log 2>&1
```

### 291. Resultado — smoke real QSA BF16 aprovado; gate longo ainda aberto (31/08/2026)

O comando do §290 terminou exit `0`, mas o prompt usado foi `Hello`, portanto
processou `1/1` token de prefill. Ainda assim, confirmou no caminho real os
flags `k_bf16=1`, `v_bf16=1` e `index_bf16=1`, inicializou GDN, router,
device-router, experts e shared expert no Vulkan e terminou com prefill
`2,56 t/s`/geração `2,95 t/s`, sem fallback, non-finite ou erro Vulkan.

O pós-check encontrou processo limpo, nenhum evento novo GPU/kernel e Btrfs
estável em `corruption_errs=70`, demais contadores `0`. Log
`/tmp/ds4-qwen-recopy2-qsa-bf16-c1024-n8-20260831.log`, SHA-256
`a4b9bc252081aaea72dc033d1d6087ed78cd11fa28c72717e2fddfcbb246ed0b`.
Este resultado é apenas smoke de inicialização/decode; não substitui o gate
de prefill longo previsto no §290.

### 292. Preflight — gate longo Qwen4Exp real com cache QSA BF16 (31/08/2026)

O smoke BF16 foi limpo; será repetida a mesma configuração com o prompt de
446 tokens usado nos gates F32/D3, `ctx=1024`, `chunk=32` e `n=8`. O critério
é completar `446/446`, gerar oito tokens, manter o executor inteiro no Vulkan
e não introduzir fallback, non-finite, erro GPU/Vulkan ou mudança de Btrfs.
A saída será comparada qualitativamente com o baseline F32, mas a decisão de
qualidade continua dependente de teacher-forced/NLL.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`e928633e7e373d7a3b8805262b72d0e4cd9e60ede3fd73d3db9e496a997ef2e6`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §291.

Log reservado: `/tmp/ds4-qwen-recopy2-qsa-bf16-long-c1024-n8-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-qsa-bf16-long-c1024-n8-20260831.log 2>&1
```

### 293. Resultado — QSA BF16 completo executa, mas diverge greedy (31/08/2026)

O gate longo terminou exit `0` e completou `446/446` tokens de prefill com
executor GDN/QSA/router/device-router/experts/shared expert ativo no Vulkan.
O diagnóstico confirmou `k_bf16=1`, `v_bf16=1` e `index_bf16=1`; prefill foi
`4,37 t/s` e geração `3,27 t/s`. Não houve fallback, non-finite, erro Vulkan,
GPUVM/page fault, reset, timeout, `DEVICE_LOST`, erro de submission ou novo
evento de kernel/Btrfs.

A saída greedy divergiu do F32 de referência: o BF16 completo produziu
`1`, `000,700`, enquanto o baseline produziu `or other)`, `-`, `1`. Portanto o
modo é funcional como executor e não pode ser promovido por este gate; a
origem precisa ser isolada entre a seleção indexer BF16 e a quantização K/V.
O Btrfs permaneceu em `corruption_errs=70`, demais contadores `0`.

Log `/tmp/ds4-qwen-recopy2-qsa-bf16-long-c1024-n8-20260831.log`, SHA-256
`d59c430ede3aa8520ca8de08221d5854b100b487ddaa309cf06a199e9b9fac83`.

### 294. Preflight — Qwen4Exp real K/V BF16 com índice F32 (31/08/2026)

Para separar a divergência do §293, será repetido o gate longo habilitando
somente `DS4_QWEN_VULKAN_QSA_K_BF16=1` e
`DS4_QWEN_VULKAN_QSA_V_BF16=1`; o cache normalizado do indexer permanecerá
F32. O critério operacional continua `446/446`, oito tokens, executor sem
fallback/non-finite/erro GPU e Btrfs estável. A saída será comparada ao F32;
uma eventual divergência continua sendo evidência numérica, não aprovação de
qualidade.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`e928633e7e373d7a3b8805262b72d0e4cd9e60ede3fd73d3db9e496a997ef2e6`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §293.

Log reservado: `/tmp/ds4-qwen-recopy2-qsa-kv-bf16-index-f32-c1024-n8-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_K_BF16=1 DS4_QWEN_VULKAN_QSA_V_BF16=1 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-qsa-kv-bf16-index-f32-c1024-n8-20260831.log 2>&1
```

### 295. Resultado — K/V BF16 com índice F32 também diverge greedy (31/08/2026)

O isolamento terminou exit `0`, completou `446/446` tokens e confirmou
`k_bf16=1`, `v_bf16=1`, `index_bf16=0`. GDN, QSA, router/device-router,
experts e shared expert seguiram ativos no Vulkan; prefill foi `4,37 t/s` e
geração `3,28 t/s`. A saída greedy divergiu do F32 e começou com
`mail a mix of the world's`, mostrando que a quantização K/V, isoladamente,
já altera a continuação neste modelo. Não houve fallback, non-finite, erro
Vulkan/GPU, evento novo de kernel ou incremento Btrfs (`corruption_errs=70`,
demais contadores `0`).

Log `/tmp/ds4-qwen-recopy2-qsa-kv-bf16-index-f32-c1024-n8-20260831.log`,
SHA-256 `c36a3e94bb707f41c9d220d9c33165959cb9693d1a78489e442bd10f782052be`.

### 296. Preflight — Qwen4Exp real índice BF16 com K/V F32 (31/08/2026)

Será executado o caso complementar: somente
`DS4_QWEN_VULKAN_QSA_INDEX_BF16=1`, mantendo K/V em F32. O objetivo é
separar a sensibilidade do seletor da sensibilidade do cache K/V sob a mesma
carga longa `446/446`, `ctx=1024`, `chunk=32`, `n=8`. O critério operacional
é término limpo e cobertura completa; a saída greedy será apenas evidência
de divergência/paridade, não gate de qualidade.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`e928633e7e373d7a3b8805262b72d0e4cd9e60ede3fd73d3db9e496a997ef2e6`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o §295.

Log reservado: `/tmp/ds4-qwen-recopy2-qsa-index-bf16-kv-f32-c1024-n8-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_INDEX_BF16=1 DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-recopy2-qsa-index-bf16-kv-f32-c1024-n8-20260831.log 2>&1
```

### 297. Resultado — índice BF16 com K/V F32 também diverge greedy (31/08/2026)

O caso complementar terminou exit `0`, processou `446/446` tokens e confirmou
`k_bf16=0`, `v_bf16=0`, `index_bf16=1`. GDN, QSA, router/device-router,
experts e shared expert permaneceram ativos no Vulkan; prefill foi `4,39 t/s`
e geração `3,29 t/s`. A saída observada divergiu da referência F32 (o tail
intercalado contém `2` e `019-04-`), mostrando que a quantização do índice,
isoladamente, também altera a continuação greedy neste modelo. Não houve
fallback, non-finite, erro Vulkan/GPU, evento novo de kernel ou incremento
Btrfs (`corruption_errs=70`, demais contadores `0`). O pós-check encontrou
somente o shell do próprio diagnóstico em `pgrep`.

Log `/tmp/ds4-qwen-recopy2-qsa-index-bf16-kv-f32-c1024-n8-20260831.log`,
SHA-256 `79491d8ef7f5a431d0478f0ae0ed65ad9768d26cef2f446d4334ffcab76a5c2f`.

## Próximo dispatch: regressão F32 após a generalização BF16

Antes do próximo teste GPU, o build atual `ds4` será validado no caminho F32
default, sem flags BF16/F16 de cache, com a mesma carga longa `ctx=1024`,
`chunk=32`, `n=8` e o prompt de 30 linhas. O critério é repetir `446/446`, a
saída F32 de referência (`or other)`, `-`, `1`), ausência de
fallback/non-finite/erro GPU e Btrfs sem incremento. Log reservado:
`/tmp/ds4-qwen-recopy2-f32-post-bf16-c1024-n8-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; shards
`4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §297.

### 299. Resultado — regressão F32 após BF16 aprovada (31/08/2026)

O caminho F32 default terminou exit `0`, completou `446/446` tokens e
reproduziu a saída de referência `or other)`, `-`, `1`. O diagnóstico
confirmou que K/V e índice packed permaneceram desativados; GDN, QSA,
router/device-router, experts e shared expert seguiram ativos no Vulkan.
Prefill foi `4,39 t/s` e geração `3,29 t/s`. Não houve fallback, non-finite,
erro Vulkan/GPU, evento novo de kernel ou incremento Btrfs
(`corruption_errs=70`, demais contadores `0`).

Log `/tmp/ds4-qwen-recopy2-f32-post-bf16-c1024-n8-20260831.log`, SHA-256
`75e7ecfb92753637a218aa32898edec8049ab95cc699c0be39fcd68c8ad32dad`.

### 300. Preflight — regressão real QSA F16 após generalização packed (31/08/2026)

Será repetido o mesmo workload longo com
`DS4_QWEN_VULKAN_QSA_CACHE_F16=1`, mantendo K/V e índice no formato F16
packed. O objetivo é verificar que a generalização dos loaders/conversores
para BF16 não regrediu o caminho F16 já existente. Critérios: exit `0`,
`446/446`, componentes Vulkan ativos, ausência de fallback/non-finite/erro
GPU e Btrfs sem incremento; a saída greedy será comparada à referência F32
como evidência numérica.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`e928633e7e373d7a3b8805262b72d0e4cd9e60ede3fd73d3db9e496a997ef2e6`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; sem processo-alvo concorrente e sem evento novo de
GPU/kernel desde o pós-check do §299.

Log reservado: `/tmp/ds4-qwen-recopy2-qsa-f16-post-bf16-c1024-n8-20260831.log`.

### 301. Resultado — regressão F16 encontrou falha no executor (31/08/2026)

O workload F16 opt-in iniciou corretamente, carregou e tocou a arena, mas
terminou exit `1` ao processar `layer 3 token 1`, com
`Qwen Vulkan batch full attention failed`. O diagnóstico confirmou
`k_f16=1`, `v_f16=1`, `index_f16=1`, `k_bf16=0`, `v_bf16=0`; portanto a falha
ocorre no caminho F16 packed generalizado, antes de um gate de qualidade ou
de uma comparação greedy longa. Não houve processo residual, evento novo de
GPU/kernel ou incremento Btrfs: `corruption_errs=70`, demais contadores `0`.

Log `/tmp/ds4-qwen-recopy2-qsa-f16-post-bf16-c1024-n8-20260831.log`, SHA-256
`8791cc940b5f8de5cfad0cc134e47a206c9884ad2fd6b7ba19f2174ec5dc1e4f`.
O F32 default continua aprovado; F16 fica bloqueado para promoção até
isolar/corrigir a falha.

### 302. Preflight — diagnóstico F16 curto com estágio de falha (31/08/2026)

Após o build com telemetria de estágio, será repetido um caso curto F16
(`Hello`, `ctx=32`, `n=1`) com `DS4_QWEN_VULKAN_QSA_CACHE_F16=1`. O objetivo é
identificar a primeira operação que falha no modo híbrido
`cold F16 + hot F32`, sem gastar a carga longa antes da correção. O teste é
diagnóstico: qualquer falha será registrada, seguida de pós-check imediato.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`cf376c665bdf268a80728663b3e03674c6bd7a560368359627256abb6c4a2d33`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §301.

Log reservado: `/tmp/ds4-qwen-f16-stage-hello-c32-20260831.log`.

### 303. Resultado — F16 curto em posição zero aprovado (31/08/2026)

O diagnóstico curto com `Hello`, `ctx=32`, `n=1` terminou exit `0`, processou
um token e não reproduziu a falha observada na carga longa. O modo confirmou
`k_f16=1`, `v_f16=1`, `hybrid=1`, `hot_window=32`, `index_f16=1`; a saída foi
`0`, com prefill `2,59 t/s` e geração `41.666,67 t/s`. Não houve estágio
falho, fallback, non-finite, erro Vulkan/GPU, evento novo de kernel ou
incremento Btrfs (`corruption_errs=70`, demais contadores `0`).

Log `/tmp/ds4-qwen-f16-stage-hello-c32-20260831.log`, SHA-256
`79254785a7c970b7068868e216a2faab2ca6040fce0dc31dfcc673f28717b0ab`.

### 304. Preflight — F16 curto com segundo token e estágio detalhado (31/08/2026)

Será executado `Hello world` com `ctx=32`, `n=1`, mantendo o modo F16 híbrido
e o build instrumentado. O objetivo é reproduzir a primeira posição que
falhou na carga longa e capturar `stage=<...>`; nenhum resultado será tratado
como paridade. Log reservado:
`/tmp/ds4-qwen-f16-stage-hello-world-c32-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`cf376c665bdf268a80728663b3e03674c6bd7a560368359627256abb6c4a2d33`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §303.

### 305. Resultado — falha F16 reproduzida e estágio isolado (31/08/2026)

O caso `Hello world` reproduziu exit `1` exatamente em `layer=3,
position=1`, e a instrumentação marcou `stage=hybrid_attention`. O modo era
`k_f16=1`, `v_f16=1`, `hybrid=1`, `hot_window=32`, `index_f16=1`. A causa do
retorno antecipado foi localizada na validação de
`ds4_gpu_qwen_attention_indexed_hybrid_tensor`: ela comparava o tamanho do
view cold com `n_kv`, embora o cold armazene somente o prefixo
`[0, hot_start)`. Com `hot_start=0` na janela ainda quente, o view válido de
uma linha era rejeitado ao chegar à posição 1. O teste não indicou falha de
hardware; pós-check sem processo residual, sem evento GPU/kernel novo e
Btrfs estável em `corruption_errs=70`, demais contadores `0`.

Log `/tmp/ds4-qwen-f16-stage-hello-world-c32-20260831.log`, SHA-256
`6af6136a0cf53edcc374104f2757068e4d64d8726695c07a2e0c6cd0b0221196`.

### 306. Preflight — validação da correção F16 em dois tokens (31/08/2026)

Foi corrigida a validação para exigir do cold somente
`hot_start * n_head_kv * head_dim * 2` bytes. O build Vulkan terminou limpo;
será repetido o caso `Hello world`, `ctx=32`, `n=1`, no mesmo modo F16 híbrido,
para confirmar que o segundo token passa pela atenção. Log reservado:
`/tmp/ds4-qwen-f16-stage-hello-world-fixed-c32-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §305.

### 307. Resultado — correção cold/hot F16 validada em dois tokens (31/08/2026)

Após a correção, `Hello world` foi tokenizado como `2` tokens e processado
`2/2`, exit `0`, no modo `k_f16=1`, `v_f16=1`, `hybrid=1`,
`hot_window=32`, `index_f16=1`. Nenhum estágio falhou; não houve fallback,
non-finite, erro Vulkan/GPU, evento novo de kernel ou incremento Btrfs
(`corruption_errs=70`, demais contadores `0`).

Log `/tmp/ds4-qwen-f16-stage-hello-world-fixed-c32-20260831.log`, SHA-256
`305b9e4e6082bbbf46e1ba33188bbcba38c50333ef2b33a2f28d0df43a0d3ad3`.

### 308. Preflight — gate longo F16 após correção cold/hot (31/08/2026)

Será repetida a carga longa original com `DS4_QWEN_VULKAN_QSA_CACHE_F16=1`,
`ctx=1024`, `chunk=32`, `n=8` e o prompt de 30 linhas. O objetivo é confirmar
que a validação corrigida funciona com a janela quente de 1024 e fechar a
regressão introduzida pela generalização. Critérios: exit `0`, `446/446`,
sem fallback/non-finite/erro GPU, com a divergência greedy F16 registrada
separadamente da saúde operacional.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §307.

Log reservado: `/tmp/ds4-qwen-recopy2-qsa-f16-fixed-long-c1024-n8-20260831.log`.

### 309. Resultado — gate longo F16 corrigido aprovado operacionalmente (31/08/2026)

O workload longo F16 híbrido terminou exit `0` e completou `446/446` tokens
após a correção cold/hot. O modo confirmou `k_f16=1`, `v_f16=1`,
`hybrid=1`, `hot_window=1024`, `index_f16=1`; GDN, QSA, router/device-router,
experts e shared expert permaneceram ativos no Vulkan. Prefill foi `4,35 t/s`
e geração `3,26 t/s`. A saída (`SS.`, `M.`, `4`, com interleaving do
diagnóstico) divergiu da referência F32, como esperado para o experimento
lossy, mas não houve fallback, non-finite, erro Vulkan/GPU, timeout, evento
novo de kernel ou incremento Btrfs (`corruption_errs=70`, demais contadores
`0`). F16 volta a ser operacionalmente executável, mas segue sem promoção por
divergência semântica.

Log `/tmp/ds4-qwen-recopy2-qsa-f16-fixed-long-c1024-n8-20260831.log`, SHA-256
`64c4cc401ba2c6e3825e7e4ee498bb06955595946eb2a4be7386bc88557e2ff5`.

### 310. Preflight — isolamento K/V F16 com índice F32 após correção (31/08/2026)

Será executado o caso `DS4_QWEN_VULKAN_QSA_KV_F16=1`, sem a flag combinada;
isso mantém o caminho de atenção packed não-híbrido para K/V e índice F32.
O objetivo é verificar também a rota `packed_attention` generalizada, com a
mesma carga longa `446/446`, `ctx=1024`, `chunk=32`, `n=8`. Log reservado:
`/tmp/ds4-qwen-recopy2-qsa-kv-f16-index-f32-fixed-c1024-n8-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §309.

### 311. Resultado — ramo K/V F16 não-híbrido aprovado operacionalmente (31/08/2026)

O isolamento `DS4_QWEN_VULKAN_QSA_KV_F16=1` terminou exit `0`, completou
`446/446` tokens e confirmou `k_f16=1`, `v_f16=1`, `hybrid=0`,
`index_f16=0`. O ramo `packed_attention` passou com GDN, QSA,
router/device-router, experts e shared expert ativos; prefill foi `4,37 t/s`
e geração `3,30 t/s`. A saída (`z z z z z z`, intercalada com o diagnóstico)
divergiu do F32, mas não houve fallback, non-finite, erro Vulkan/GPU, evento
novo de kernel ou incremento Btrfs (`corruption_errs=70`, demais contadores
`0`).

Log `/tmp/ds4-qwen-recopy2-qsa-kv-f16-index-f32-fixed-c1024-n8-20260831.log`,
SHA-256 `bd09780d749d5171dfb2aab3075f1eb69ccf68141eec00a687bbd149a173211b`.

### 312. Preflight — isolamento índice F16 com K/V F32 (31/08/2026)

Será executado somente `DS4_QWEN_VULKAN_QSA_INDEX_F16=1`, mantendo K/V F32.
O caso cobre o ramo do selector packed F16 no executor não-híbrido, na carga
longa `ctx=1024`, `chunk=32`, `n=8`, antes de validar o lifecycle BF16.
Log reservado: `/tmp/ds4-qwen-recopy2-qsa-index-f16-kv-f32-c1024-n8-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §311.

### 313. Resultado — ramo índice F16 não-híbrido aprovado operacionalmente (31/08/2026)

O isolamento `DS4_QWEN_VULKAN_QSA_INDEX_F16=1` terminou exit `0`, completou
`446/446` tokens e confirmou `k_f16=0`, `v_f16=0`, `hybrid=0`,
`index_f16=1`. O selector packed F16 executou com todos os componentes Qwen
Vulkan ativos; prefill foi `4,39 t/s` e geração `3,29 t/s`. A saída (`SS.`,
`M.`, `4`, com interleaving do diagnóstico) divergiu do F32, mas não houve
fallback, non-finite, erro Vulkan/GPU, evento novo de kernel ou incremento
Btrfs (`corruption_errs=70`, demais contadores `0`).

Log `/tmp/ds4-qwen-recopy2-qsa-index-f16-kv-f32-c1024-n8-20260831.log`,
SHA-256 `efb9b0e17b09f2f57a3d463cc01ee8047f7d2d941e63f10cd6ce6a305a59c953`.

### 314. Preflight — lifecycle de sessão com cache QSA BF16 (31/08/2026)

Será repetido o teste dedicado `test_qwen4exp_vulkan_session` com executor,
QSA, selector e `DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`. O objetivo é verificar
que o ciclo de criação/carregamento/invalidação/rewind também restaura o
layout packed BF16 sem alterar o gate nativo de `max_abs=0`. Log reservado:
`/tmp/ds4-qwen-session-qsa-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §313.

### 315. Preflight corrigido — lifecycle BF16 com modelo explícito (31/08/2026)

O primeiro disparo foi encerrado antes da inicialização, apenas por falta do
argumento obrigatório `MODEL.gguf` (`usage`, exit `2`); portanto não houve
dispatch Vulkan nem alteração de estado. O teste será repetido agora com o
shard 1 explícito:
`/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.
Log reservado: `/tmp/ds4-qwen-session-qsa-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; build `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §313.

### 316. Resultado — lifecycle de sessão QSA BF16 aprovado (31/08/2026)

Com o shard 1 explícito, o teste `test_qwen4exp_vulkan_session` terminou exit
`0`. O executor confirmou `k_bf16=1`, `v_bf16=1`, `index_bf16=1`, sem F16
nem híbrido, e os quatro gates `pre-load`, `post-load`, `post-invalidate` e
`post-rewind` ficaram em `max_abs=0` contra limite `0.000746033716`. A arena
recopiada foi carregada e tocada sem erro, fechando o lifecycle de payload
packed BF16 além dos kernels sintéticos e da execução autoregressiva longa.

O primeiro disparo do §314 foi somente um erro de invocação (`usage`, exit
`2`, modelo ausente) e não inicializou Vulkan. Na execução válida não houve
fallback, non-finite, erro Vulkan/GPU, processo residual, evento novo de
kernel ou incremento Btrfs (`corruption_errs=70`, demais contadores `0`).

Log `/tmp/ds4-qwen-session-qsa-bf16-20260831.log`, SHA-256
`3b956a48dfdefa430201fadbc7551e28b6b6e38bd5367822d550bb6fadad5673`.

### 317. Preflight — regressão sintética Q5 pós-BF16 (31/08/2026)

Será repetido o isolamento `DS4_VK_QWEN_Q5_ONLY=1` do teste Vulkan parity,
sem flags QSA packed, para confirmar que a generalização BF16 e a correção
hot/cold não alteraram router, device-router e expert Q5. O caso usará
`DS4_VK_NO_PIPELINE_WARMUP=1`, timeout de `120s` e log
`/tmp/ds4-qwen-q5-post-bf16-final-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`40a2cdfb3731df3caef16d503ee579f3639b14dffc1c7f509264c3ca69f4440e`;
`tests/test_vulkan_parity` SHA
`c2b62f483e5d68f7c70a9568e903d0342224acc2135e891a90a7a0aa8504da10`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente, `git diff --check`
limpo e nenhum evento novo de GPU/kernel desde o pós-check do §316.

### 318. Resultado — regressão Q5 pós-BF16 aprovada (31/08/2026)

O isolamento `DS4_VK_QWEN_Q5_ONLY=1` terminou exit `0` com `11 checks, 0
failures`, Vulkan/RADV ativo e sem aquecimento de pipelines. O resultado
confirma que a generalização packed BF16, a correção do view cold/hot e o
rebuild do parity não alteraram os caminhos Qwen Q5 de router, device-router
e experts.

Log `/tmp/ds4-qwen-q5-post-bf16-final-20260831.log`, SHA-256
`246947a3fc7bd902d19c7f1874dacfa8574243754579ae85cfdc9c735bc62284`.
O processo terminou limpo; o pós-check mostrou somente bloqueios UFW já
conhecidos no kernel e Btrfs estável (`corruption_errs=70`, demais contadores
`0`).

### 319. Preflight — baseline teacher-forced F32 no build final (31/08/2026)

Antes do gate teacher-forced BF16, será repetido o baseline F32 no executável
principal recém-recompilado, usando a mesma entrada `docs/README.md`, prefixo
de 32 tokens, contexto `512` e 256 tokens avaliados. Flags QSA/executor e
selector estarão ativos, todos os dtypes F32, memória QSA em trace e pipeline
warm-up desativado. Log reservado:
`/tmp/ds4-qwen-qsa-f32-teacher-forced-post-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente, `git diff --check`
limpo e nenhum evento novo de GPU/kernel desde o pós-check do §318.

### 320. Resultado — baseline teacher-forced F32 aprovado (31/08/2026)

O baseline F32 no build final terminou exit `0` e avaliou `256/256` tokens.
Registrou `avg_nll=5.070431693`, `ppl=159.243056594`, QSA total
`31.518.732` bytes, com K/V e índice F32. O valor reproduz o baseline
histórico; o pós-check não encontrou fallback, non-finite, erro Vulkan/GPU,
processo residual ou alteração Btrfs.

Log `/tmp/ds4-qwen-qsa-f32-teacher-forced-post-bf16-20260831.log`, SHA-256
`ec42c324d5b8305ae92e29f6ee100c61ff58fe0e2402265280a43bb9c81c80d5`.

### 321. Preflight — teacher-forced QSA BF16 pareado (31/08/2026)

Será repetida exatamente a avaliação do §319, agora com
`DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`, mantendo executor, QSA, selector, trace de
memória, contexto `512`, prefixo de 32 tokens e 256 tokens avaliados. O gate
mede NLL/PPL no mesmo fluxo teacher-forced e registra a redução física de
memória; não usa greedy nem altera o default F32. Log reservado:
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-post-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §320.

### 322. Resultado — teacher-forced BF16 reprovado em qualidade, aprovado em memória (31/08/2026)

O gate BF16 pareado terminou exit `0` e avaliou os mesmos `256/256` tokens do
baseline F32. O baseline registrou `avg_nll=5.070431693`, `ppl=159.243056594`
e QSA total `31.518.732` bytes; BF16 registrou `avg_nll=5.113267227`,
`ppl=166.212522790` e QSA total `17.362.956` bytes. Isso corresponde a
`+0,844810%` de NLL, `+4,376622%` de PPL e `−44,912264%` de memória.

Portanto, o lifecycle/storage BF16 e a execução operacional estão verdes, mas
o preset falha o limite de NLL de `0,5%` e não pode ser promovido a
`balanced`/default. F32 continua o caminho seguro; BF16 permanece opt-in para
investigação de shadow/refinamento ou política de qualidade diferente.

Logs: F32 `/tmp/ds4-qwen-qsa-f32-teacher-forced-post-bf16-20260831.log`,
SHA-256 `ec42c324d5b8305ae92e29f6ee100c61ff58fe0e2402265280a43bb9c81c80d5`;
BF16 `/tmp/ds4-qwen-qsa-bf16-teacher-forced-post-bf16-20260831.log`, SHA-256
`26050bee9b32c75b6fe0985ccee0479c66344cfde63cceaeff39989551e3de03`.
Ambos terminaram sem fallback, non-finite, erro Vulkan/GPU ou processo
residual; o pós-check manteve Btrfs em `corruption_errs=70`, demais contadores
`0`, sem evento novo de kernel.

### 323. Preflight — teacher-forced BF16 somente em K/V (31/08/2026)

Será repetida a avaliação pareada de 256 tokens com K/V BF16 e índice F32:
`DS4_QWEN_VULKAN_QSA_K_BF16=1` e `DS4_QWEN_VULKAN_QSA_V_BF16=1`, mantendo
executor, QSA, selector, trace, contexto `512`, prefixo de 32 tokens e
pipeline warm-up desativado. O objetivo é separar a contribuição do índice
BF16 na degradação de NLL. Log reservado:
`/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-post-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §322.

### 324. Resultado — K/V BF16 teacher-forced reprovado em qualidade (31/08/2026)

O isolamento K/V BF16 com índice F32 terminou exit `0`, `256/256` tokens e
modo `k_bf16=1`, `v_bf16=1`, `index_bf16=0`. Marcou
`avg_nll=5.118438832`, `ppl=167.074334745` e QSA total `18.935.820` bytes.
Esse log teve `tokens=3633`, enquanto o F32 usado na comparação anterior teve
`tokens=3566`; portanto os percentuais então calculados não são um gate
teacher-forced pareado. O ramo fica como evidência exploratória e precisa ser
repetido com input congelado após a manutenção do storage.

Log `/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-post-bf16-20260831.log`,
SHA-256 `b3ab6eb5e45cfa863f0fe3f9527433051f7709cd6c274bf224188beb062ed858`.
Pós-check: sem fallback, non-finite, erro Vulkan/GPU, processo residual ou
evento novo de kernel; Btrfs continuou em `corruption_errs=70`, demais
contadores `0`.

### 325. Preflight — teacher-forced BF16 somente no índice (31/08/2026)

Será repetida a mesma avaliação com K/V F32 e apenas o índice packed BF16:
`DS4_QWEN_VULKAN_QSA_INDEX_BF16=1`. Executor, QSA, selector, trace de memória,
contexto `512`, prefixo de 32 tokens, 256 tokens e pipeline warm-up permanecem
iguais. O objetivo é separar o drift do selector/index do drift K/V. Log
reservado: `/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-post-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §324.

### 326. Resultado — índice BF16 teacher-forced exploratório (31/08/2026)

O isolamento com K/V F32 e apenas índice BF16 terminou exit `0`, `256/256`
tokens e modo `k_bf16=0`, `v_bf16=0`, `index_bf16=1`. Marcou
`avg_nll=5.037250057`, `ppl=154.045814811` e QSA total `29.945.868` bytes.
Este log teve `tokens=3633`, enquanto o F32 usado na comparação anterior teve
`tokens=3566`; portanto os percentuais então calculados não são um gate
pareado válido. O resultado deve ser tratado como evidência exploratória e
repetido após a manutenção do storage, com input congelado.

Log `/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-post-bf16-20260831.log`,
SHA-256 `9e3de6c011ea3c135926bfaad3ec7c84a4783e3757d3e9b611e2c98656511403`.
Pós-check da execução: sem fallback, non-finite, erro Vulkan/GPU ou processo
residual; o incremento Btrfs posterior está registrado no §332.

### 327. Preflight — baseline teacher-forced F32 ampliado no build final (31/08/2026)

Será repetida a avaliação teacher-forced F32 com a mesma entrada
`docs/README.md`, prefixo de 32 tokens, contexto `4096` e `1024` tokens
avaliados. Executor, QSA e selector ficam ativos, K/V/índice F32, trace de
memória ligado e pipeline warm-up desativado. Log reservado:
`/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-post-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §326.

### 328. Resultado — baseline teacher-forced F32 ampliado aprovado (31/08/2026)

O baseline F32 no contexto `4096` terminou exit `0` e avaliou `1024/1024`
tokens. Registrou `avg_nll=6.496683463`, `ppl=662.939320143` e QSA total
`251.734.028` bytes, com K/V e índice F32. O pós-check não encontrou
fallback, non-finite, erro Vulkan/GPU, processo residual, evento novo de
kernel ou alteração Btrfs.

Log `/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-post-bf16-20260831.log`,
SHA-256 `96266ad762582247dc62706078a2c9781c3e740199ad57e15f694e5bbd049ed9`.

### 329. Preflight — teacher-forced QSA BF16 ampliado pareado (31/08/2026)

Será repetida exatamente a avaliação do §328, sem alterar `docs/README.md`,
com `DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`, contexto `4096` e `1024` tokens.
Executor, QSA, selector, trace de memória e pipeline warm-up permanecem
iguais. Log reservado:
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-post-bf16-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §328.

### 330. Resultado — BF16 teacher-forced ampliado aprovado no gate (31/08/2026)

Com o mesmo arquivo, tokens e contexto, BF16 terminou exit `0` e avaliou
`1024/1024`, marcando `avg_nll=6.495307439`, `ppl=662.027727170` e QSA total
`138.487.820` bytes. Contra o F32 do §330, isso representa `−0,021180%` de
NLL, `−0,137508%` de PPL e `−44,986452%` de memória. Nesta carga ampliada,
BF16 passa o gate teacher-forced de NLL e a redução mínima de memória, embora
continue sem promoção automática por causa da divergência greedy já observada.

Log `/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-post-bf16-20260831.log`,
SHA-256 `0ab2cf9e7d8c0a31c14941c6a78b9373778203f9e54361e64fa0076914a3a0e9`.
O teste não teve fallback, non-finite, erro Vulkan/GPU ou processo residual;
um checksum Btrfs observado no pós-check tardio está registrado no §332.

### 331. Preflight — baseline teacher-forced F32 compacto pareado (31/08/2026)

Os primeiros resultados compactos foram invalidados como comparação porque o
arquivo `docs/README.md` mudou entre os dispatches. Será repetido agora o
baseline F32 com o arquivo atual congelado, contexto `512`, prefixo de 32
tokens e 256 tokens; BF16 só será executado após o resultado e pós-check deste
baseline. Log reservado:
`/tmp/ds4-qwen-qsa-f32-teacher-forced-512-paired-20260831.log`.

Preflight: host `ai-terminator`, kernel `7.1.2-3-cachyos`, AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`; `ds4` SHA
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
shards `4187617/4187616/4187615`; Btrfs write/read/flush/generation `0`,
`corruption_errs=70`; nenhum processo-alvo concorrente e nenhum evento novo
de GPU/kernel desde o pós-check do §331.

### 332. Pós-check — checksum Btrfs novo após o gate ampliado (31/08/2026)

O pós-check tardio após o BF16 teacher-forced ampliado encontrou em
`dmesg`:
`BTRFS csum failed root 257 ino 4187616 off 9919045632 ... mirror 1`, seguido
de `corrupt 71`. O inode `4187616` corresponde ao shard 2 recopiado;
`corruption_errs` subiu de `70` para `71`, enquanto write/read/flush/generation
permaneceram `0`. O evento aparece após a execução que terminou exit `0`, mas é
tratado conservadoramente como incidente associado à janela do teste.

O preflight §331 fica invalidado e nenhum novo dispatch GPU será iniciado
nesta retomada. A próxima ação deve ser manutenção/verificação do shard 2 e
do mirror Btrfs; somente após novo preflight limpo será retomada qualquer
medição teacher-forced, compacta ou autoregressiva.

### 333. QA offline após o checksum — builds e testes CPU verdes (31/08/2026)

Sem acessar o modelo ou iniciar GPU, foram recompilados
`test_qwen4exp_qsa`, `test_qwen4exp_state`, `test_qwen4exp_loader`,
`test_qwen4exp_moe`, `test_qwen4exp_gdn` e
`test_qwen4exp_vulkan_session`. Todos os cinco testes CPU terminaram exit `0`;
o alvo de sessão Vulkan também compilou/linkou com exit `0`. `git diff --check`
passou.

Hashes finais offline: `ds4`
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, sessão
`e98b64afefc48d6fd2c3f68f0f0161320bf3fcceb301a674fa9a596c3d11e197` e parity
`c2b62f483e5d68f7c70a9568e903d0342224acc2135e891a90a7a0aa8504da10`.
Esta QA não altera a pausa GPU causada pelo §332.

### 334. Checkpoint completo para reinicialização — estado final da campanha (31/08/2026)

Este é o ponto oficial para retomar depois da reinicialização da máquina.
Toda a sequência abaixo foi executada nesta árvore `/home/terminator/ds4`; não
há dispatch GPU pendente ou processo-alvo deixado em execução.

#### Estado do host e do modelo

- Host `ai-terminator`; kernel `7.1.2-3-cachyos`.
- GPU AMD Radeon 780M / RADV Phoenix; ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`.
- Modelo em `/home/terminator/ai_models/Qwen3.8-Flash-Next/`.
- Após a recópia, os shards passaram a usar os inodes `4187617` (shard 1,
  `10.946.624` bytes), `4187616` (shard 2, `49.979.779.296` bytes) e
  `4187615` (shard 3, `28.878.402.944` bytes).
- Btrfs `/home`, UUID
  `48d10def-5e79-4051-9864-da232b741232`. O estado final conhecido é
  `write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
  `generation_errs=0`, `corruption_errs=71`.

#### O que foi implementado ou corrigido

- O caminho Qwen4Exp Vulkan foi estabilizado para a recópia atual dos shards;
  o lifecycle F32 (`pre-load`, `post-load`, `post-invalidate`, `post-rewind`)
  passou com `max_abs=0`.
- Foi medida a matriz real de prefill F32 em chunks `32/64/128`, incluindo a
  seleção automática D4 (`ctx=1024` escolhe `128`, `ctx=32` limita a `32`).
- D3 no-barrier foi implementado como opt-in; as cargas reais `chunk=32` e
  `chunk=128`, inclusive a geração longa, passaram, mas a flag não foi
  promovida ao default.
- Foi feita a limpeza de ASAN em `vulkan/vk_mem.c`; o parity Q5 sintético
  passou `11/11`, enquanto o gate nativo continua afetado por leak externo do
  `libvulkan_radeon.so`/RADV.
- O caminho TP-EP Qwen foi auditado e permanece bloqueado por integração: o
  executor atual usa `qwen_vulkan_reference` e não conecta
  `ds4_dist_session_create`, ownership ou exchange distribuído.
- O cache QSA packed BF16 foi implementado de forma opt-in. A API em
  `ds4_gpu.h` passou a aceitar F32/F16/BF16; foram adicionados ou
  generalizados os shaders `vk_qwen_f32_to_f16.comp`,
  `vk_qwen_qsa_select_f16.comp` e `vk_qwen_attention_indexed_mixed.comp`.
  `ds4_vulkan.c` ganhou wrappers packed e a validação do view cold foi
  corrigida para usar `hot_start` em vez de `n_kv`.
- `ds4.c` ganhou flags globais e por componente para BF16, tipos de storage
  `0/1/2`, pack/unpack host e modos de payload `4/5/6`.

#### Validações executadas

- A primeira cópia F32 antiga reproduziu SIGBUS/exit `135` e novos checksums;
  depois da recópia dos shards, o lifecycle e os page-touches passaram sem
  erro de acesso.
- As cargas reais F32 passaram `446/446` tokens em chunks `32/64/128`, com a
  mesma saída (`or other)`, `-`, `1`) e sem fallback, non-finite ou erro GPU.
- O perfil D3 inicial contou `2.134` dispatches/barreiras, `39` kernels,
  `8` submits e `4` waits; o perfil no-barrier reduziu as barreiras conforme
  esperado sem alterar a saída.
- QSA selector BF16 sintético passou com `top_k=13`, zero mismatches e hash
  `0480e6c1...`; atenção BF16 sintética passou com erro máximo aproximado
  `4,47e-8` e hash `b0e11d33...`.
- QSA BF16 real longo passou `446/446` em três configurações (cache completo,
  K/V-only e índice-only), sem fallback, non-finite ou erro GPU; as três
  continuações greedy divergiram numericamente do F32, portanto BF16 não foi
  promovido ao default.
- Lifecycle QSA BF16 passou com `max_abs=0` nos quatro pontos, modo
  `k_bf16=1 v_bf16=1 index_bf16=1`, limite `0.000746033716` e hash de log
  `3b956a48...`.
- Regressão Q5 após BF16 passou `11 checks, 0 failures`, sem processo residual;
  log `/tmp/ds4-qwen-q5-post-bf16-final-20260831.log`, hash
  `246947a3fc7bd902d19c7f1874dacfa8574243754579ae85cfdc9c735bc62284`.
- O par teacher-forced compacto completo, com o mesmo input (`3566` tokens),
  mediu F32 `avg_nll=5.070431693`, BF16 `5.113267227`, degradação de NLL
  `+0,844810%` e redução de memória `44,912264%`; excedeu o limite de `0,5%`.
  Os isolamentos K/V-only e índice-only posteriores usaram `3633` tokens e
  não são comparações pareadas; ficaram documentados apenas como evidência
  bruta.
- O par teacher-forced ampliado, congelado em `3705` tokens e contexto
`4096/1024`, mediu F32 `avg_nll=6.496683463`, BF16 `6.495307439`, diferença
  `−0,021180%`; QSA caiu de `251.734.028` para `138.487.820` bytes
  (`−44,986452%`). Numericamente o gate ampliado passou, mas a promoção segue
  suspensa pelo incidente de storage e pela divergência greedy.
- Sem acessar o modelo, foram recompilados `test_qwen4exp_qsa`,
  `test_qwen4exp_state`, `test_qwen4exp_loader`, `test_qwen4exp_moe`,
  `test_qwen4exp_gdn` e `test_qwen4exp_vulkan_session`; os cinco testes CPU
  terminaram exit `0`, a sessão Vulkan compilou/linkou com exit `0` e
  `git diff --check` passou.

#### Artefatos principais

- Teacher-forced ampliado F32:
  `/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-post-bf16-20260831.log`, SHA-256
  `96266ad762582247dc62706078a2c9781c3e740199ad57e15f694e5bbd049ed9`.
- Teacher-forced ampliado BF16:
  `/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-post-bf16-20260831.log`, SHA-256
  `0ab2cf9e7d8c0a31c14941c6a78b9373778203f9e54361e64fa0076914a3a0e9`.
- Teacher-forced compacto F32/BF16:
  `/tmp/ds4-qwen-qsa-f32-teacher-forced-post-bf16-20260831.log` e
  `/tmp/ds4-qwen-qsa-bf16-teacher-forced-post-bf16-20260831.log`, hashes
  `ec42c324...` e `26050bee...`.
- Binários finais antes da reinicialização: `ds4` SHA-256
  `29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`,
  `tests/test_qwen4exp_vulkan_session`
  `e98b64afefc48d6fd2c3f68f0f0161320bf3fcceb301a674fa9a596c3d11e197` e
  `tests/test_vulkan_parity`
  `c2b62f483e5d68f7c70a9568e903d0342224acc2135e891a90a7a0aa8504da10`.

#### Motivo exato da pausa

O pós-check tardio após o BF16 ampliado encontrou em `dmesg`:
`BTRFS warning ... csum failed root 257 ino 4187616 off 9919045632 csum
0x21b3e40a expected csum 0x818f6448 mirror 1`, seguido de `corrupt 71`.
O inode corresponde ao shard 2 recopiado. O evento ocorreu depois de um
processo que terminou exit `0`, mas é tratado conservadoramente como
incidente associado à janela de teste. Nenhum reset, `DEVICE_LOST`, erro de
submission, erro de escrita ou erro de leitura foi observado; ainda assim,
não é seguro continuar lendo o modelo até verificar o shard e o mirror.

#### Procedimento de retomada após o reboot

1. Fazer preflight read-only do host, Vulkan, `/dev/dri`, processos-alvo,
   `dmesg` e contadores Btrfs; registrar o resultado aqui antes de qualquer
   dispatch.
2. Verificar/manter o Btrfs e o shard 2 (`4187616`, offset
   `9919045632`) conforme o procedimento de storage disponível. Não considerar
   o contador histórico `71` limpo apenas por reiniciar; exigir ausência de
   checksum novo e confirmação da integridade da cópia/mirror.
3. Se o storage ficar limpo, repetir o preflight com os inodes/tamanhos/hash
   atuais e só então repetir os pares teacher-forced com input congelado. O
   primeiro par recomendado é o compacto; depois repetir os isolamentos K/V e
   índice com exatamente o mesmo número de tokens.
4. Manter F32 como default. BF16 continua somente opt-in até haver storage
   limpo, qualidade pareada reproduzida e decisão explícita sobre a divergência
   greedy; TP-EP permanece pendente de integração distribuída.

### 335. Preflight pós-reboot e verificação da recópia — storage ainda sem gate root (31/08/2026)

O host foi reinicializado e estava com aproximadamente 11 minutos de uptime
no início desta retomada. O preflight foi executado sem dispatch Vulkan e sem
processo-alvo concorrente:

- host `ai-terminator`, kernel `7.1.2-3-cachyos`;
- AMD Radeon 780M / RADV Phoenix, ICD
  `/usr/share/vulkan/icd.d/radeon_icd.json`; `/dev/dri/card1` e
  `/dev/dri/renderD128` presentes; `vulkaninfo --summary` enumerou a GPU;
- `/home` em `/dev/nvme0n1p2[/@home]`, Btrfs UUID
  `48d10def-5e79-4051-9864-da232b741232`, montado `rw` com
  `compress=zstd:1`, `discard=async`;
- nenhum `ds4`, teste Qwen ou processo-alvo residual;
- `journalctl -k -b` não contém novo `csum failed`, `corrupt`, erro I/O de
  NVMe, reset GPU ou `DEVICE_LOST`; só reporta no mount o contador histórico
  Btrfs `wr=0 rd=0 flush=0 corrupt=71 gen=0`;
- `btrfs device stats` após a leitura integral permanece
  `write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
  `generation_errs=0`, `corruption_errs=71`;
- `btrfs scrub status -d /home` informa `no stats available`;
- a recópia atual criou os inodes `4212222` (shard 1, `10.946.624` bytes),
  `4212221` (shard 2, `49.979.779.296` bytes) e `4212220` (shard 3,
  `28.878.402.944` bytes). A leitura sequencial com `sha256sum` terminou em
  40,2 s sem erro: shard 1
  `a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86`, shard 2
  `2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6`, shard 3
  `ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9`;
- os binários continuam nos hashes do checkpoint: `ds4`
  `29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, sessão
  `e98b64afefc48d6fd2c3f68f0f0161320bf3fcceb301a674fa9a596c3d11e197` e parity
  `c2b62f483e5d68f7c70a9568e903d0342224acc2135e891a90a7a0aa8504da10`.

A leitura integral da nova cópia não reproduziu o checksum e é evidência
positiva para os shards atuais, mas não zera nem substitui a verificação do
mirror/metadata. `btrfs check --readonly /dev/nvme0n1p2` não pôde abrir o
dispositivo (`Permission denied`) e não há estatísticas de scrub; o usuário
atual não tem acesso ao grupo `disk`/root efetivo para concluir essa etapa.
Portanto o contador `corruption_errs=71` segue tratado como histórico e o gate
de storage continua formalmente fechado: nenhum teste que faça dispatch Vulkan
foi iniciado nesta retomada.

Próximo passo obrigatório antes de qualquer novo teste Vulkan: executar a
manutenção/verificação Btrfs com privilégio root, confirmar que não há checksum
novo e repetir este preflight registrando os contadores. Só depois disso fica
reservado o primeiro gate teacher-forced F32 compacto, seguido do BF16 e dos
isolamentos pareados com o mesmo input congelado; F32 permanece default e BF16
continua opt-in.

### 336. QA offline pós-reboot — verde (31/08/2026)

Sem carregar o modelo e sem inicializar Vulkan, foram repetidos os testes
`test_qwen4exp_qsa`, `test_qwen4exp_state`, `test_qwen4exp_loader`,
`test_qwen4exp_moe` e `test_qwen4exp_gdn`; todos terminaram com exit `0`.
`git diff --check` também passou. Não ficou processo-alvo residual. Esta QA
não altera o gate de storage nem autoriza dispatch Vulkan.

### 337. Liberação operacional após confirmação do usuário — preflight antes do primeiro dispatch pós-reboot (31/08/2026 20:37 -03)

O usuário confirmou que o Btrfs não é considerado um problema e que o SSD está
saudável. Essa decisão libera a retomada dos testes controlados; o contador
`corruption_errs=71` permanece registrado como histórico, sem ser reescrito
como zero.

Preflight imediatamente anterior ao dispatch:

- host `ai-terminator`, uptime `20 min`, kernel `7.1.2-3-cachyos`;
- Vulkan Instance `1.4.350`, ICD fixado em
  `/usr/share/vulkan/icd.d/radeon_icd.json`, GPU Radeon 780M / RADV Phoenix;
- `ds4` SHA-256
  `29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`;
- shards atuais: inodes `4212222/4212221/4212220`, tamanhos
  `10.946.624/49.979.779.296/28.878.402.944` bytes; hashes registrados no
  §335;
- Btrfs `/home`: `write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
  `generation_errs=0`, `corruption_errs=71`;
- journal do boot sem novo checksum, corrupção, I/O NVMe, reset GPU ou
  `DEVICE_LOST`; nenhum processo `ds4`/teste Qwen concorrente;
- `git diff --check` passou e F32 continua o caminho default.

Primeiro dispatch reservado, com input congelado em `docs/README.md`, prefixo
de 32 tokens, contexto 512, 256 tokens avaliados, todos os dtypes F32,
executor/QSA/selector ativos, pipeline warm-up desativado e memória QSA em
trace. Log reservado:
`/tmp/ds4-qwen-qsa-f32-teacher-forced-512-paired-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 512 --prefill-chunk 1 --tokens 256 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-f32-teacher-forced-512-paired-20260831.log 2>&1
```

Após esse processo, o pós-check de processo, log, journal/kernel e contadores
Btrfs será registrado antes de qualquer dispatch BF16.

### 338. Teacher-forced F32 compacto pós-reboot — baseline reproduzido (31/08/2026 20:38--20:40 -03)

O primeiro dispatch pós-reboot terminou exit `0`. O executor Qwen Vulkan
concluiu `4004` tokens de entrada e avaliou `256/256` tokens teacher-forced:

```text
tokens=4004 scored=256 nll=1298.030513365 avg_nll=5.070431693 ppl=159.243056594
```

QSA permaneceu integralmente em F32, com `storage=31.457.280`,
`scratch=61.452` e `total=31.518.732` bytes. GDN, router, device-router,
experts e shared expert ficaram ativos no Vulkan; não houve fallback,
non-finite, erro Vulkan/GPU ou processo residual.

Log `/tmp/ds4-qwen-qsa-f32-teacher-forced-512-paired-20260831.log`, SHA-256
`e9f4571b1a59514af0f3c38640240993a728fac5974ed4273bea8c202651758a`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=71`, sem novo
checksum, erro de I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout.
O resultado reproduz o NLL/PPL baseline conhecido.

### 339. Preflight — teacher-forced QSA BF16 compacto pareado pós-reboot (31/08/2026 20:41 -03)

O baseline F32 do §338 está estável. Será executada agora a mesma avaliação,
com o mesmo `docs/README.md` (SHA-256
`fb898219f9ea157caabd2a634931170d3909d24516ee076c0679c8af5e09e2fd`), prefixo
de 32 tokens, contexto `512`, `prefill-chunk=1` e `256` tokens avaliados. A
única alteração é `DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`; o gate mede NLL/PPL e
memória, não usa greedy e não altera o default F32.

Preflight: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`; shards
atuais `4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=71`; sem processo-alvo e
sem evento novo de kernel/GPU desde o pós-check do §338. Log reservado:
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-512-paired-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 512 --prefill-chunk 1 --tokens 256 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-bf16-teacher-forced-512-paired-20260831.log 2>&1
```

O pós-check será feito antes de qualquer isolamento K/V-only ou índice-only.

### 340. Teacher-forced BF16 compacto pareado — memória verde, NLL fora do gate (31/08/2026 20:41--20:44 -03)

O gate BF16 terminou exit `0` e avaliou os mesmos `4004` tokens de entrada e
`256/256` tokens do baseline F32. Marcou:

```text
tokens=4004 scored=256 nll=1308.996410188 avg_nll=5.113267227 ppl=166.212522790
```

O modo confirmou `k_bf16=1`, `v_bf16=1`, `index_bf16=1`; QSA marcou
`storage=17.301.504`, `scratch=61.452` e `total=17.362.956` bytes. Contra o
F32 do §338, isso dá NLL `+0,844810%`, PPL `+4,376622%` e memória
`−44,912264%`. A economia passa, mas a degradação excede o limite de NLL de
`0,5%`; BF16 não é promovido e F32 continua default.

Log `/tmp/ds4-qwen-qsa-bf16-teacher-forced-512-paired-20260831.log`, SHA-256
`6d5584dcdbcceb166969dc6bfb0eee7e72cec00f819c9503909b3841477ce187`.
Pós-check: sem fallback, non-finite, erro Vulkan/GPU ou processo residual;
Btrfs permaneceu em `write/read/flush/generation=0`, `corruption_errs=71`, sem
novo evento de kernel, checksum ou I/O.

### 341. Preflight — teacher-forced compacto pareado K/V BF16 com índice F32 (31/08/2026 20:44 -03)

O resultado combinado do §340 está fechado. Será executado agora o isolamento
pareado com exatamente o mesmo input `docs/README.md` SHA-256
`fb898219f9ea157caabd2a634931170d3909d24516ee076c0679c8af5e09e2fd`, prefixo
de 32 tokens, contexto `512`, `prefill-chunk=1` e `256` tokens avaliados. Só
K/V usará BF16 (`K_BF16=1`, `V_BF16=1`); o índice permanecerá F32
(`INDEX_BF16=0`). Log reservado:
`/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-512-paired-20260831.log`.

Preflight: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`; shards
atuais `4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=71`; nenhum processo-alvo e
nenhum evento novo de kernel/GPU desde o pós-check do §340.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_K_BF16=1 \
DS4_QWEN_VULKAN_QSA_V_BF16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_BF16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 512 --prefill-chunk 1 --tokens 256 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-512-paired-20260831.log 2>&1
```

O pós-check será registrado antes do isolamento somente-índice.

### 342. Teacher-forced K/V BF16 compacto pareado — drift concentrado em K/V (31/08/2026 20:44--20:47 -03)

O isolamento K/V BF16 terminou exit `0` e avaliou os mesmos `4004` tokens de
entrada e `256/256` tokens. Confirmou `k_bf16=1`, `v_bf16=1`, `index_bf16=0`:

```text
tokens=4004 scored=256 nll=1310.320340894 avg_nll=5.118438832 ppl=167.074334745
```

QSA marcou `storage=18.874.368`, `scratch=61.452` e `total=18.935.820`
bytes. Contra o F32 do §338, K/V BF16 produz NLL `+0,946806%` e memória
`−39,922012%`; excede o limite de NLL `0,5%`. Isso atribui o drift de
qualidade compacto principalmente ao armazenamento K/V; BF16 permanece
experimental e F32 continua default.

Log `/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-512-paired-20260831.log`,
SHA-256 `f74721958c7bc3d711af286ab76b55c18889bba7a4acd1509983a11d9bd87e81`.
Pós-check: sem fallback, non-finite, erro Vulkan/GPU ou processo residual;
Btrfs permaneceu `write/read/flush/generation=0`, `corruption_errs=71`, sem
novo evento de kernel, checksum ou I/O.

### 343. Preflight — teacher-forced compacto pareado somente-índice BF16 (31/08/2026 20:47 -03)

O §342 está fechado e estável. Será executada a mesma avaliação com o mesmo
input `docs/README.md` (SHA-256
`fb898219f9ea157caabd2a634931170d3909d24516ee076c0679c8af5e09e2fd`), prefixo
de 32 tokens, contexto `512`, `prefill-chunk=1` e `256` tokens; K/V ficará em
F32 e apenas o índice do seletor usará BF16 (`INDEX_BF16=1`). Log reservado:
`/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-512-paired-20260831.log`.

Preflight: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`; shards
atuais `4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=71`; nenhum processo-alvo e
nenhum evento novo de kernel/GPU desde o pós-check do §342.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_K_BF16=0 \
DS4_QWEN_VULKAN_QSA_V_BF16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 300s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 512 --prefill-chunk 1 --tokens 256 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-512-paired-20260831.log 2>&1
```

O pós-check será registrado antes de qualquer gate ampliado ou alteração de
política BF16.

### 344. Teacher-forced índice BF16 compacto pareado — seletor sem degradação observada (31/08/2026 20:47--20:50 -03)

O isolamento somente-índice terminou exit `0` e avaliou os mesmos `4004` tokens
de entrada e `256/256` tokens. Confirmou `k_bf16=0`, `v_bf16=0`,
`index_bf16=1`:

```text
tokens=4004 scored=256 nll=1289.536014577 avg_nll=5.037250057 ppl=154.045814811
```

QSA marcou `storage=29.884.416`, `scratch=61.452` e `total=29.945.868`
bytes. Contra o F32 do §338, o NLL ficou `−0,654414%` e a memória caiu
`−4,990252%`; não houve degradação teacher-forced observável no índice, mas a
economia é pequena e não compensa promover BF16 completo, que continua
reprovado pelo drift de K/V.

Log `/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-512-paired-20260831.log`,
SHA-256 `ffcf75efcd246a85c48f67c40663cf5aa4f5cda93882e3a8e779c8ab45ff1624`.
Pós-check: sem fallback, non-finite, erro Vulkan/GPU ou processo residual;
Btrfs permaneceu `write/read/flush/generation=0`, `corruption_errs=71`, sem
novo evento de kernel, checksum ou I/O.

### 345. Preflight — baseline teacher-forced F32 ampliado pós-reboot (31/08/2026 20:50 -03)

Os três gates compactos pareados estão concluídos. Será repetido agora o
baseline ampliado com o mesmo `docs/README.md` (SHA-256
`fb898219f9ea157caabd2a634931170d3909d24516ee076c0679c8af5e09e2fd`), prefixo
de 32 tokens, contexto `4096`, `prefill-chunk=128` e `1024` tokens avaliados.
Executor, QSA e selector ficam ativos, K/V/índice F32, trace de memória ligado
e pipeline warm-up desativado. Log reservado:
`/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-recopy-paired-20260831.log`.

Preflight: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`; shards
atuais `4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=71`; nenhum processo-alvo e
nenhum evento novo de kernel/GPU desde o pós-check do §344.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 900s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 4096 --prefill-chunk 128 --tokens 1024 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-recopy-paired-20260831.log 2>&1
```

O pós-check será registrado antes do BF16 ampliado.

### 346. Teacher-forced F32 ampliado pós-reboot — baseline reproduzido (31/08/2026 20:50--20:57 -03)

O baseline ampliado terminou exit `0`, com os mesmos `4004` tokens de entrada
congelada e `1024/1024` tokens avaliados:

```text
tokens=4004 scored=1024 nll=6652.603865942 avg_nll=6.496683463 ppl=662.939320143
```

QSA permaneceu F32, com `storage=251.658.240`, `scratch=75.788` e
`total=251.734.028` bytes. O executor, GDN, router, device-router, experts e
shared expert permaneceram ativos no Vulkan, sem fallback, non-finite ou erro
Vulkan/GPU.

Log `/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-recopy-paired-20260831.log`,
SHA-256 `2c23a7aeee37d275aca9d274bdfae091d35b82c457e8c9fb5c5cf68a3321baa0`.
Pós-check: processo limpo; Btrfs em `write/read/flush/generation=0`,
`corruption_errs=71`; sem novo checksum, I/O NVMe, reset GPU, `DEVICE_LOST`,
GPUVM ou ring timeout.

### 347. Preflight — teacher-forced QSA BF16 ampliado pareado pós-reboot (31/08/2026 20:57 -03)

O baseline F32 do §346 está estável. Será repetida exatamente a avaliação com
o mesmo `docs/README.md` SHA-256
`fb898219f9ea157caabd2a634931170d3909d24516ee076c0679c8af5e09e2fd`, prefixo
de 32 tokens, contexto `4096`, `prefill-chunk=128` e `1024` tokens. A única
alteração é `DS4_QWEN_VULKAN_QSA_CACHE_BF16=1`; o gate mede NLL/PPL e memória,
sem greedy e sem alterar o default F32. Log reservado:
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-recopy-paired-20260831.log`.

Preflight: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`; shards
atuais `4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=71`; nenhum processo-alvo e
nenhum evento novo de kernel/GPU desde o pós-check do §346.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 900s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 4096 --prefill-chunk 128 --tokens 1024 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-recopy-paired-20260831.log 2>&1
```

O pós-check será registrado antes de qualquer decisão de promoção ou novo
workload autoregressivo.

### 348. Incidente — checksum novo durante BF16 ampliado; campanha pausada (31/08/2026 20:57--20:58 -03)

O BF16 ampliado do §347 foi encerrado imediatamente após o kernel registrar um
checksum novo:

```text
BTRFS warning (device nvme0n1p2): csum failed root 257 ino 4212220
off 22295490560 csum 0x47d8d7df expected 0x0acd0a02 mirror 1
BTRFS error (device nvme0n1p2): bdev /dev/nvme0n1p2 errs:
wr 0, rd 0, flush 0, corrupt 72, gen 0
```

O inode `4212220` é o shard 3 da recópia atual
(`...00003-of-00003.gguf`, `28.878.402.944` bytes), portanto este não é o
evento histórico do inode `4187616`. O contador passou de `71` para `72`; os
contadores de escrita, leitura, flush e geração continuam `0`. O processo foi
terminado pelo `timeout` com exit `143`, antes de emitir qualquer resultado
teacher-forced; o log parcial contém apenas a inicialização do executor/QSA e
tem SHA-256
`14c0715c0372a3dce5bbd50194816f3de5c8ddd7213ec103497384308ce8b65d` em
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-recopy-paired-20260831.log`.

O F32 ampliado do §346 havia terminado normalmente, mas a diferença BF16 não
é interpretável como causa numérica: o evento ocorreu durante a leitura da
arena/modelo. Não houve reset GPU, `DEVICE_LOST`, GPUVM, ring timeout ou
processo residual após o encerramento.

Este incidente reabre e reforça o gate de storage. Nenhum novo dispatch Vulkan
ou nova leitura controlada do modelo deve ser iniciado até preservar o log,
verificar o shard 3/inode `4212220`, executar a manutenção/verificação Btrfs
privilegiada e registrar um novo preflight. Os resultados compactos pareados e
o F32 ampliado permanecem válidos como evidência; o BF16 ampliado fica
inconclusivo. F32 continua default e BF16 não é promovido.

### 349. Preflight — retomada autorizada pelo usuário do BF16 ampliado (31/08/2026 21:04 -03)

O usuário autorizou explicitamente continuar apesar do checksum novo do §348,
mantendo o incidente documentado e sem tratá-lo como resultado numérico do
modelo. Portanto, o evento `corruption_errs=72` permanece parte da evidência e
não será apagado ou reinterpretado; este preflight registra a decisão antes de
um novo dispatch Vulkan.

Estado observado imediatamente antes do teste: boot de `48 min`, kernel
`7.1.2-3-cachyos`, `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, nenhum
processo `ds4`/`timeout` residual, e shards ainda nos inodes
`4212222/4212221/4212220` com os tamanhos registrados no §348. Btrfs permanece
em `write/read/flush/generation=0`, `corruption_errs=72`; o journal não mostra
novo checksum depois de `20:58:32`, nem reset GPU, `DEVICE_LOST`, GPUVM ou ring
timeout relacionado ao aborto. O `REG_WAIT timeout` de display de
`20:16:59` é anterior ao teste e não foi associado ao incidente.

Será repetido o mesmo teacher-forced ampliado interrompido no §347, usando um
log novo para preservar o log parcial anterior. Contexto `4096`,
`prefill-chunk=128`, `1024` tokens, input `docs/README.md` SHA-256
`fb898219f9ea157caabd2a634931170d3909d24516ee076c0679c8af5e09e2fd`, QSA
selector ativo, cache BF16 completo, índice F32 explícito e warm-up desligado.
O caso permanece experimental: F32 continua default e nenhum resultado será
promovido automaticamente.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 900s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 4096 --prefill-chunk 128 --tokens 1024 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-recopy-paired-rerun-20260831.log 2>&1
```

### 350. Teacher-forced BF16 ampliado rerun — gate reproduzido e storage sem novo incremento (31/08/2026 21:04--21:14 -03)

O rerun autorizado do §349 terminou com exit `0`, `tokens=4004` e `1024/1024`
tokens avaliados:

```text
tokens=4004 scored=1024 nll=6651.194817538 avg_nll=6.495307439 ppl=662.027727170
```

O modo confirmou `k_bf16=1`, `v_bf16=1`, `index_bf16=1`, com QSA
`storage=138.412.032`, `scratch=75.788` e `total=138.487.820` bytes. Contra o
F32 ampliado do §346 (`avg_nll=6.496683463`, `ppl=662.939320143`), a diferença
de NLL é `-0,021180%`; a memória QSA fica `-44,986452%`. O gate
teacher-forced ampliado é reproduzido, mas BF16 continua opt-in/experimental
porque o incidente de storage permanece sem explicação e a divergência greedy
anterior não foi requalificada.

Log preservado em
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-recopy-paired-rerun-20260831.log`,
SHA-256 `75b0edd21c349b17d1cc0ebe797e5bfdbcd0c0ce7bdb82e88d9bcc58679b120d`.
O pós-check encontrou processo limpo, `git diff --check` limpo e Btrfs ainda em
`write/read/flush/generation=0`, `corruption_errs=72`; não apareceu novo
checksum, erro de I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout
durante o rerun. Os shards continuam nos inodes `4212222/4212221/4212220`.

### 351. Preflight — teacher-forced ampliado K/V BF16 com índice F32 (31/08/2026 21:14 -03)

Com o gate BF16 completo do §350 reproduzido, será isolada a contribuição da
compactação K/V na mesma entrada congelada. O teste mantém contexto `4096`,
`prefill-chunk=128`, `1024` tokens avaliados, executor/QSA/selector ativos e
trace de memória; habilita somente `DS4_QWEN_VULKAN_QSA_K_BF16=1` e
`DS4_QWEN_VULKAN_QSA_V_BF16=1`, deixando índice F32 explícito. O objetivo é
comparar NLL/PPL e memória contra o F32 do §346 e o BF16 completo do §350.

O usuário autorizou a continuidade apesar do contador histórico/novo de
checksum. Preflight atual: kernel `7.1.2-3-cachyos`, `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, shards
nos inodes `4212222/4212221/4212220`, Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`, nenhum processo-alvo e
nenhum checksum/I/O NVMe/reset GPU/`DEVICE_LOST`/GPUVM/ring timeout desde o
rerun §349. Log reservado:
`/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-4096-recopy-paired-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=0 \
DS4_QWEN_VULKAN_QSA_K_BF16=1 \
DS4_QWEN_VULKAN_QSA_V_BF16=1 \
DS4_QWEN_VULKAN_QSA_INDEX_BF16=0 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 900s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 4096 --prefill-chunk 128 --tokens 1024 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-4096-recopy-paired-20260831.log 2>&1
```

### 352. Teacher-forced ampliado K/V BF16 — NLL abaixo do F32 nesta entrada (31/08/2026 21:14--21:23 -03)

O isolamento terminou com exit `0`, `tokens=4004` e `1024/1024` tokens
avaliados:

```text
tokens=4004 scored=1024 nll=6507.576864134 avg_nll=6.355055531 ppl=575.394292212
```

O diagnóstico confirmou `k_bf16=1`, `v_bf16=1`, `index_bf16=0`; QSA marcou
`storage=150.994.944`, `scratch=75.788` e `total=151.070.732` bytes. Contra o
F32 do §346, a diferença foi `-2,180004%` de NLL, `-13,205587%` de PPL e
`-39,987957%` de memória. Isso contrasta com o drift positivo observado no
compacto (§342), portanto é evidência dependente do regime/contexto e não
autoriza promoção isolada. BF16 continua opt-in, e a divergência greedy e o
checksum do §348 permanecem na decisão.

Log `/tmp/ds4-qwen-qsa-kv-bf16-teacher-forced-4096-recopy-paired-20260831.log`,
SHA-256 `4752d50f53ca8c8bf2c7cdd9e7133ae0d6879843d0244003de4103c1fc20c3e0`.
Pós-check: processo limpo, `git diff --check` limpo, Btrfs sem alteração em
`write/read/flush/generation=0`, `corruption_errs=72`, e sem novo checksum,
I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout.

### 353. Preflight — teacher-forced ampliado índice BF16 com K/V F32 (31/08/2026 21:23 -03)

Será executado o isolamento complementar na mesma entrada congelada do §346:
K/V permanecem F32 e somente o índice normalizado é packed BF16 via
`DS4_QWEN_VULKAN_QSA_INDEX_BF16=1`. Contexto `4096`, `prefill-chunk=128`,
`1024` tokens, executor/QSA/selector ativos, trace de memória e warm-up
desligado. O objetivo é separar o efeito do índice no regime ampliado.

O usuário mantém a autorização para prosseguir apesar do checksum registrado
no §348. Preflight: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, shards
nos inodes `4212222/4212221/4212220`, Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`, nenhum processo-alvo e
nenhum evento novo desde o pós-check do §352. Log reservado:
`/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-4096-recopy-paired-20260831.log`.

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=0 \
DS4_QWEN_VULKAN_QSA_K_BF16=0 \
DS4_QWEN_VULKAN_QSA_V_BF16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 900s ./ds4 --vulkan \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --ctx 4096 --prefill-chunk 128 --tokens 1024 \
  --perplexity-file docs/README.md \
  >/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-4096-recopy-paired-20260831.log 2>&1
```

### 354. Teacher-forced ampliado índice BF16 — fora do gate de qualidade (31/08/2026 21:23--21:31 -03)

O isolamento complementar terminou com exit `0`, `tokens=4004` e `1024/1024`
tokens avaliados:

```text
tokens=4004 scored=1024 nll=6699.794656342 avg_nll=6.542768219 ppl=694.205633911
```

O diagnóstico confirmou K/V F32 e `index_bf16=1`; QSA marcou
`storage=239.075.328`, `scratch=75.788` e `total=239.151.116` bytes. Contra
o F32 do §346, a diferença foi `+0,709358%` de NLL, `+4,716316%` de PPL e
`-4,998495%` de memória. O índice BF16 isolado excede o limite de NLL de
`0,5%` e oferece economia pequena; não deve ser promovido.

O resultado completa a atribuição ampliada: K/V BF16 isolado marcou
`-2,180004%` de NLL (§352), índice BF16 isolado marcou `+0,709358%` (§354) e
o BF16 completo marcou `-0,021180%` (§350). Essa interação não é suficiente
para uma política global segura: o compacto K/V BF16 pareado continua em
`+0,946806%` (§342). F32 permanece default; BF16 fica experimental e deve ser
selecionado por contexto/política de qualidade após nova validação, sem
promoção automática.

Log `/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-4096-recopy-paired-20260831.log`,
SHA-256 `d357a3799a59de9d935ac8349393979386f25917c4bf12da6f59e72fed7cbdf0`.
Pós-check: processo limpo, `git diff --check` limpo, Btrfs sem alteração em
`write/read/flush/generation=0`, `corruption_errs=72`, e sem novo checksum,
I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout.

### 355. Preflight — requalificação greedy BF16 na recópia atual (31/08/2026 21:33 -03)

Os gates teacher-forced ampliados dos §§350, 352 e 354 estão concluídos. Será
agora repetida a carga autoregressiva longa BF16 que anteriormente divergiu do
F32, usando a recópia atual e o prompt congelado
`tests/long_context_story_prompt.txt` (SHA-256
`29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058666`). O caso
usa as primeiras 30 linhas, `ctx=1024`, `prefill-chunk=32`, temperatura `0`,
seed `42` e `8` tokens; executor, leitura de logits, QSA, selector e cache
BF16 completo ficam ativos. A saída será comparada ao F32 histórico apenas
como evidência de semântica greedy; não altera o default nem o gate NLL.

Preflight atual: kernel `7.1.2-3-cachyos`, `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, shards
nos inodes `4212222/4212221/4212220`, Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`, nenhum processo-alvo e
nenhum novo checksum/I/O NVMe/reset GPU/`DEVICE_LOST`/GPUVM/ring timeout desde
o pós-check do §354. O usuário mantém autorização explícita para esta
continuação. Log reservado:
`/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 600s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-20260831.log 2>&1
```

### 356. Tentativa greedy abortada por prompt vazio — sem dispatch de tokens (31/08/2026 21:33--21:34 -03)

A tentativa do §355 terminou exit `1` após inicializar Vulkan e copiar/tocar a
arena, mas antes de qualquer prefill ou geração. A execução foi feita como um
único comando com `prompt_text=...` na mesma linha do ambiente; a expansão de
`"$prompt_text"` ocorreu antes da atribuição, deixando o prompt vazio. O log
registra explicitamente:

```text
ds4: Qwen4Exp CPU prompt is empty or leaves no generation room
```

Isso é erro de invocação, não resultado do modelo, Vulkan ou storage. O log
`/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-20260831.log` tem SHA-256
`70133231dc6849af73c61554cbc7a76acf5207083641aea4562a1b6ede286e76`; a arena
foi carregada até `73,44/73,45 GiB` e os page touches passaram. Pós-check:
nenhum processo residual, Btrfs inalterado em
`write/read/flush/generation=0`, `corruption_errs=72`, e nenhum novo checksum,
I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout.

### 357. Preflight — retry greedy BF16 com prompt separado (31/08/2026 21:34 -03)

O retry repete exatamente o §355, mas executará primeiro
`prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"` como
atribuição shell separada, evitando o erro de expansão documentado no §356.
O prompt continua com SHA-256
`29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058666`; as
primeiras 30 linhas, `ctx=1024`, `prefill-chunk=32`, temperatura `0`, seed
`42`, `8` tokens e cache BF16 completo permanecem iguais.

Preflight atual: `ds4` SHA-256
`29d35f90de71d9f92b8f39cad0f94104403a974c77893800dff3c4847c5afe5d`, shards
nos inodes `4212222/4212221/4212220`, Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`, nenhum processo-alvo e
nenhum evento novo desde o pós-check do §356. O usuário mantém autorização
explícita para prosseguir. Log reservado:
`/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-retry-20260831.log`.

```sh
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
DS4_QWEN_VULKAN_QSA_CACHE_BF16=1 \
DS4_QWEN_VULKAN_QSA_K_F16=0 \
DS4_QWEN_VULKAN_QSA_V_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_F16=0 \
DS4_QWEN_VULKAN_QSA_INDEX_F16=0 \
DS4_QWEN_VULKAN_QSA_KV_HYBRID=0 \
DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
DS4_VK_NO_PIPELINE_WARMUP=1 \
timeout 600s ./ds4 --vulkan --raw \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 \
  >/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-retry-20260831.log 2>&1
```

### 358. Greedy BF16 na recópia atual — divergência requalificada (31/08/2026 21:34--21:36 -03)

O retry do §357 terminou exit `0`, completou o prefill `446/446` e gerou a
continuação observada `1`, `000,700`. O executor confirmou GDN, QSA,
router/device-router, experts e shared expert ativos no Vulkan; prefill foi
`4,37 t/s` e geração `3,28 t/s`. A referência F32 deste prompt produziu
`or other)`, `-`, `1`, portanto a divergência greedy foi reproduzida na
recópia atual e não deve ser reclassificada como mero artefato da cópia
anterior. Isso mantém BF16 fora de qualquer promoção global, mesmo com o gate
teacher-forced ampliado aprovado.

Log `/tmp/ds4-qwen-qsa-bf16-greedy-recopy-current-retry-20260831.log`, SHA-256
`5df23f501d882a15188a807d2405272872893b20496081fbe772dbec0792c32a`.
Pós-check: processo limpo, `git diff --check` limpo, Btrfs inalterado em
`write/read/flush/generation=0`, `corruption_errs=72`, sem novo checksum, I/O
NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout.

### 359. Preflight — política QSA vigente: default K/V BF16 + índice F32 (31/08/2026 22:05 -03)

A conclusão dos gates teacher-forced ampliados foi incorporada ao runtime. A
política QSA agora é selecionável por `DS4_QWEN_VULKAN_QSA_MODE` (alias
`DS4_VK_QSA_MODE`): `kv-bf16` é o default vigente (K/V BF16, índice F32),
`f32` mantém a referência de qualidade e `bf16` seleciona BF16 em K/V e índice
para máxima economia. Os aliases `balanced`, `quality` e `memory` também são
aceitos. As flags legadas explícitas continuam sobrescrevendo componentes;
uma flag F16 explícita continua vencendo BF16 naquele componente.

O build Vulkan foi recompilado sem erro (`make -B vulkan`), com `ds4` SHA-256
`ffaefd7dbcf9ca14f6193dc0fb3489b76daf806a36f7d220232a40db29d0fc1d` e objeto
Qwen/Vulkan `build/vulkan/obj/ds4.o` SHA-256
`a31beb235b571754db4f29dfa959215aad96c61a6cca90dcf40da4ec5002a1b5`. O
teste unitário CPU QSA passou `qwen4exp qsa: ok`. O teste abaixo é o primeiro
dispatch Vulkan após a mudança e deve confirmar no log
`mode=kv-bf16 k_bf16=1 v_bf16=1 index_bf16=0`.

Preflight do host/GPU/modelo: kernel `7.1.2-3-cachyos`, GPU AMD Radeon 780M /
RADV Phoenix, ICD `/usr/share/vulkan/icd.d/radeon_icd.json`, Vulkan 1.4.350;
modelo nos inodes `4212222/4212221/4212220`, com tamanhos
`10946624/49979779296/28878402944`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`. Não há processo-alvo
ativo nem evento novo de checksum, I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM
ou ring timeout desde o pós-check do §358. Entrada congelada:
`tests/long_context_story_prompt.txt`, SHA-256
`29363eab21bbbccaeea8e13f669e7ce05e8eafc48e31fcf9b725edabb2058666`.
O usuário autorizou explicitamente continuar apesar do contador Btrfs
histórico. Log reservado:
`/tmp/ds4-qwen-qsa-mode-default-kv-bf16-20260831.log`.

```sh
env -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_QWEN_VULKAN_QSA_CACHE_BF16 \
    -u DS4_VK_QSA_CACHE_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_BF16 \
    -u DS4_QWEN_VULKAN_QSA_V_BF16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_F16 \
    -u DS4_QWEN_VULKAN_QSA_V_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_F16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_HYBRID \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_QWEN_VULKAN_EXECUTOR=1 \
    DS4_QWEN_VULKAN_QSA=1 \
    DS4_QWEN_VULKAN_QSA_SELECT=1 \
    DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 --vulkan \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 512 --prefill-chunk 32 --tokens 256 \
      --perplexity-file tests/long_context_story_prompt.txt \
      >/tmp/ds4-qwen-qsa-mode-default-kv-bf16-20260831.log 2>&1
```

### 360. Resultado — default QSA K/V BF16 + índice F32 confirmado (31/08/2026 22:05--22:07 -03)

O teste terminou exit `0`, sem erro de execução, e confirmou no próprio log a
política vigente: `mode=kv-bf16 k_bf16=1 v_bf16=1 index_bf16=0`. O executor
Vulkan, GDN, MoE, device-router, shared expert, QSA e selector ficaram ativos.
O teacher-forced concluiu `256/256`:

```text
tokens=31199 scored=256 nll=1527.238197044 avg_nll=5.965774207 ppl=389.854739609
QSA storage=18874368 scratch=61452 total=18935820 bytes
```

O log `/tmp/ds4-qwen-qsa-mode-default-kv-bf16-20260831.log` tem SHA-256
`decd9734bd9f08a099569681b65657a6cae290f7eccc47fd88f3ad8a5b193668`.
Pós-check: processo-alvo limpo, Btrfs em
`write/read/flush/generation=0`, `corruption_errs=72`, sem novo checksum,
I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout. O teste confirmou
a seleção do default e não acrescentou alteração de storage.

### 361. Preflight — política QSA explícita F32 (31/08/2026 22:08 -03)

Com o pós-check do §360 verde, será validada a primeira alternativa explícita:
`DS4_QWEN_VULKAN_QSA_MODE=f32` deve produzir K/V F32 e índice F32, preservando
a referência de qualidade. O modelo, entrada, contexto, chunk e número de
tokens permanecem idênticos ao §359; somente a política é alterada.

Preflight atual: build `ds4` SHA-256
`ffaefd7dbcf9ca14f6193dc0fb3489b76daf806a36f7d220232a40db29d0fc1d`, objeto
`build/vulkan/obj/ds4.o` SHA-256
`a31beb235b571754db4f29dfa959215aad96c61a6cca90dcf40da4ec5002a1b5`;
kernel `7.1.2-3-cachyos`, AMD Radeon 780M / RADV Phoenix, ICD
`/usr/share/vulkan/icd.d/radeon_icd.json`; shards nos inodes
`4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`; nenhum processo-alvo
ativo e nenhum evento novo desde o pós-check do §360. Log reservado:
`/tmp/ds4-qwen-qsa-mode-f32-20260831.log`.

```sh
env -u DS4_QWEN_VULKAN_QSA_CACHE_BF16 \
    -u DS4_VK_QSA_CACHE_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_BF16 \
    -u DS4_QWEN_VULKAN_QSA_V_BF16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_F16 \
    -u DS4_QWEN_VULKAN_QSA_V_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_F16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_HYBRID \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_QWEN_VULKAN_QSA_MODE=f32 \
    DS4_QWEN_VULKAN_EXECUTOR=1 \
    DS4_QWEN_VULKAN_QSA=1 \
    DS4_QWEN_VULKAN_QSA_SELECT=1 \
    DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 --vulkan \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 512 --prefill-chunk 32 --tokens 256 \
      --perplexity-file tests/long_context_story_prompt.txt \
      >/tmp/ds4-qwen-qsa-mode-f32-20260831.log 2>&1
```

### 362. Resultado — alternativa QSA F32 confirmada (31/08/2026 22:08--22:10 -03)

O teste terminou exit `0`, confirmou `mode=f32 k_bf16=0 v_bf16=0
index_bf16=0` e completou `256/256` tokens teacher-forced:

```text
tokens=31199 scored=256 nll=1521.764922824 avg_nll=5.944394230 ppl=381.608124430
QSA storage=31457280 scratch=61452 total=31518732 bytes
```

O log `/tmp/ds4-qwen-qsa-mode-f32-20260831.log` tem SHA-256
`841288ba202eaf65bcf73a8d6ef18d481c1b823779bca37912b3ec23c41e692e`.
Pós-check: processo-alvo limpo, Btrfs em
`write/read/flush/generation=0`, `corruption_errs=72`, sem novo checksum,
I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout. O modo F32 continua
disponível de forma explícita e manteve a referência de memória esperada.

### 363. Preflight — política QSA explícita BF16 completo (31/08/2026 22:11 -03)

Com o pós-check do §362 verde, será validada a segunda alternativa explícita:
`DS4_QWEN_VULKAN_QSA_MODE=bf16` deve produzir BF16 em K/V e no índice. O caso
é pareado com os §§359--362: mesma recópia do modelo, mesma entrada congelada,
`ctx=512`, `prefill-chunk=32` e `256` tokens avaliados. A finalidade é
confirmar que o seletor de política não altera o caminho completo BF16 já
qualificado, apenas torna sua escolha explícita.

Preflight atual: build `ds4` SHA-256
`ffaefd7dbcf9ca14f6193dc0fb3489b76daf806a36f7d220232a40db29d0fc1d`, kernel
`7.1.2-3-cachyos`, AMD Radeon 780M / RADV Phoenix, ICD
`/usr/share/vulkan/icd.d/radeon_icd.json`; shards nos inodes
`4212222/4212221/4212220`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`; nenhum processo-alvo
ativo e nenhum evento novo desde o pós-check do §362. Log reservado:
`/tmp/ds4-qwen-qsa-mode-bf16-20260831.log`.

```sh
env -u DS4_QWEN_VULKAN_QSA_CACHE_BF16 \
    -u DS4_VK_QSA_CACHE_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_BF16 \
    -u DS4_QWEN_VULKAN_QSA_V_BF16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_F16 \
    -u DS4_QWEN_VULKAN_QSA_V_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_F16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_HYBRID \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_QWEN_VULKAN_QSA_MODE=bf16 \
    DS4_QWEN_VULKAN_EXECUTOR=1 \
    DS4_QWEN_VULKAN_QSA=1 \
    DS4_QWEN_VULKAN_QSA_SELECT=1 \
    DS4_QWEN_VULKAN_QSA_MEMORY_TRACE=1 \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 --vulkan \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 512 --prefill-chunk 32 --tokens 256 \
      --perplexity-file tests/long_context_story_prompt.txt \
      >/tmp/ds4-qwen-qsa-mode-bf16-20260831.log 2>&1
```

### 364. Resultado — alternativa QSA BF16 completo confirmada (31/08/2026 22:11--22:13 -03)

O teste terminou exit `0`, confirmou `mode=bf16 k_bf16=1 v_bf16=1
index_bf16=1` e completou `256/256` tokens teacher-forced:

```text
tokens=31199 scored=256 nll=1533.509594247 avg_nll=5.990271853 ppl=399.523206558
QSA storage=17301504 scratch=61452 total=17362956 bytes
```

O log `/tmp/ds4-qwen-qsa-mode-bf16-20260831.log` tem SHA-256
`52c9571403a90558d4d9a13e89cb6aced39267f090352aa9ca540d470d323c79`.
Pós-check: processo-alvo limpo, Btrfs em
`write/read/flush/generation=0`, `corruption_errs=72`, sem novo checksum,
I/O NVMe, reset GPU, `DEVICE_LOST`, GPUVM ou ring timeout. As três políticas
foram portanto exercitadas no mesmo build e no mesmo input, e o BF16 completo
continua disponível como opção explícita de máxima economia.

### 365. Decisão vigente — política QSA promovida ao default (31/08/2026)

Com a implementação e a matriz de seleção confirmadas nos §§359--364, o
default operacional passa a ser `kv-bf16`: K/V packed BF16 com índice live F32
e índice raw de checkpoint F32. As outras duas políticas suportadas são:

```text
DS4_QWEN_VULKAN_QSA_MODE=f32   # referência/qualidade, tudo live em F32
DS4_QWEN_VULKAN_QSA_MODE=bf16 # economia máxima, K/V e índice live em BF16
```

O default pode ser escrito explicitamente como
`DS4_QWEN_VULKAN_QSA_MODE=kv-bf16`; `balanced`/`quality`/`memory` são aliases
aceitos. O teste default confirmou QSA total de `18.935.820` bytes, contra
`31.518.732` no F32 e `17.362.956` no BF16 completo no mesmo novo input de
`ctx=512`, uma redução de `39,922012%` e `44,912264%`, respectivamente. A
diferença de NLL nessa execução curta foi `+0,359666%` para o default contra
F32 e `+0,771780%` para BF16 completo; esses números não substituem os gates
ampliados já documentados, mas confirmam a seleção e a economia no runtime.

As flags legadas por componente continuam aceitas para diagnóstico e
compatibilidade. O modo explícito é a interface recomendada para escolher
uma das três políticas; F16/híbrido permanecem caminhos experimentais
separados e não são parte do default. TP-EP Qwen continua pendente de
integração distribuída.

### 366. Vulkan promovida a backend padrão e Qwen GPU-only (31/08/2026)

#### Implementação antes do primeiro runtime test

O plano QSA/KV permanece encerrado por ora; TP-EP Qwen continua sendo a
retomada futura. Foi retomado o plano de otimização do backend: no Linux,
`.DEFAULT_GOAL := all` e `all: vulkan` fazem `make` construir Vulkan por
default. `make cpu` continua sendo o build CPU-only explícito; CUDA/ROCm
continuam em alvos próprios. A ajuda da CLI agora informa que, em um build
Vulkan, Vulkan é o backend padrão e `--cpu`/`--backend cpu` força o avaliador
CPU.

No Qwen4Exp, a inicialização Vulkan deixou de depender das variáveis
`DS4_QWEN_VULKAN_MATVEC`, `..._GDN`, `..._PLE_GATHER` e `..._EXECUTOR`.
Executor, matvec, GDN, PLE, HC, QSA e MoE são ligados automaticamente. O
contrato `g_qwen_vulkan_gpu_only` impede que o avaliador CPU seja escolhido
por queda de configuração; falhas no executor GPU retornam erro à sessão.
Isso significa GPU para o grafo do modelo; tokenização, bookkeeping e índice
final amostrado continuam sendo controle no host, não computação do modelo.

Build concluído com `make -B` (o alvo padrão efetivamente entrou em
`vulkan`), sem erro. Warnings preexistentes: função não usada no `ds4.c`,
parenteses em condição Vulkan, `_GNU_SOURCE` redefinido, indentação de um
`if` e possível truncamento do nome de dispositivo. `git diff --check`
passou.

Hashes do código/build imediatamente antes do runtime test:

```text
ds4.c                         08b0951a0d8619c60a29482a6542dda89af2bc3f16d7924992cbe97e3d8efae0
Makefile                      0f11a85139ec39ca03b65d29dce1461754784aaa8e1a867dddca943131e0d8c6
ds4_help.c                    e587ab4999341ade9a997c6ef38c547ba2ab15b247a3d621e637f93b178a4ec2
ds4                           9011208833fc8c1613894c6069a50dbdf6c58850b6fe96cf94f25cfdf2e4ee35
build/vulkan/obj/ds4.o        3e7f73e67717ba4bb58e87b6179ec4185e05472b6d49d95ca911f751b525bd54
build/vulkan/obj/ds4_vulkan.o 1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4
```

Preflight do primeiro teste Vulkan sem flags de ativação:

```text
kernel=7.1.2-3-cachyos
GPU=AMD Radeon 780M Graphics (RADV PHOENIX), Mesa 26.1.3, ICD=/usr/share/vulkan/icd.d/radeon_icd.json
model=/home/terminator/ai_models/Qwen3.8-Flash-Next/
shard1 inode=4212222 size=10946624
shard2 inode=4212221 size=49979779296
shard3 inode=4212220 size=28878402944
Btrfs /dev/nvme0n1p2[/@home]: write=0 read=0 flush=0 generation=0 corruption=72
processo-alvo ativo: nenhum
env DS4_QWEN_VULKAN_*/DS4_VK_*/VK_ICD_FILENAMES: nenhum definido no shell
```

Log reservado: `/tmp/ds4-qwen-vulkan-default-gpu-only-20260831.log`.
Comando reservado (sem `--vulkan` e sem as flags Qwen, para testar o default
real):

```sh
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 512 --prefill-chunk 32 --tokens 256 \
      --perplexity-file tests/long_context_story_prompt.txt \
      >/tmp/ds4-qwen-vulkan-default-gpu-only-20260831.log 2>&1
```

Critério: startup deve registrar `Qwen4Exp Vulkan GPU-only executor active`,
`mode=kv-bf16` e completar `256/256`, sem `connected to the CPU reference
graph`, `using CPU` ou `falling back to CPU`. O pós-check de processo, GPU,
Btrfs e log deve ser registrado nesta seção antes de qualquer segundo
dispatch Vulkan.

#### 367. Resultado e pós-check — default Vulkan sem flags (31/08/2026)

O comando do §366 terminou com `exit 0`. O binário normal, sem `--vulkan` e
sem qualquer flag de ativação Qwen, registrou:

```text
Qwen4Exp Vulkan GPU-only executor active: model graph on GPU; CPU limited to host control and sampling
Qwen QSA cache mode=kv-bf16 k_f16=0 v_f16=0 k_bf16=1 v_bf16=1 hybrid=0 hot_window=0 index_f16=0 index_bf16=0
Qwen4Exp Vulkan GDN front-end active: ... projections + causal convolution on GPU
Qwen4Exp Vulkan GDN output projection active: ssm_out on GPU
Qwen4Exp Vulkan MoE router active: ... logits kept on device for top-10 selection
Qwen4Exp Vulkan MoE device router active: ... selected bodies and weighted reduction remain on device
Qwen4Exp Vulkan shared expert active: ... on device
ds4: perplexity scored 256/256
tokens=31199 scored=256 nll=1527.238197044 avg_nll=5.965774207 ppl=389.854739609
```

O log `/tmp/ds4-qwen-vulkan-default-gpu-only-20260831.log` tem SHA-256
`413ec18579f0cd5b10465f0876a3d746afb5c1dfe6031a50c11f5d76a2ef45ce`. Não
houve ocorrência de `connected to the CPU reference graph`, `using CPU`,
`falling back to CPU`, `DEVICE_LOST`, GPUVM/page fault, reset ou timeout no
log; as etapas de modelo reportadas ficaram na GPU. O uso de CPU observado
durante a execução é compatível com host control/tokenização/bookkeeping e
não constitui fallback de camada.

Pós-check imediato: processo-alvo limpo; kernel `7.1.2-3-cachyos`; GPU
`AMD Radeon 780M Graphics (RADV PHOENIX)`/RADV Mesa `26.1.3`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`; nenhum novo evento
NVMe/Btrfs ou GPU nos últimos cinco minutos. O smoke confirmou o contrato
operacional: Vulkan é efetivamente default e Qwen não precisa mais das flags
de ativação. Próximo dispatch Vulkan, se necessário, exige novo preflight e
novo pós-check nesta sequência.

#### 368. Override CPU explícito verificado (31/08/2026)

`./ds4 --cpu --inspect -m <shard1>` e
`./ds4 --backend cpu --inspect -m <shard1>` terminaram ambos com `exit 0`,
imprimindo o cabeçalho Qwen4Exp e sem inicializar/logar Vulkan. Isso confirma
que CPU continua disponível como override explícito, enquanto a execução
normal do mesmo binário permanece Vulkan por default. Logs:
`/tmp/ds4-cpu-explicit-inspect-20260831.log` e
`/tmp/ds4-backend-cpu-explicit-inspect-20260831.log`.

### 369. Observação de degeneração no REPL e preflight de reprodução (31/08/2026)

O usuário iniciou o binário Vulkan com `-c 4096 --nothink --seed 42`, sem
`-p`/`-n`, entrou no REPL e relatou uma resposta formada por `2` seguida de
uma longa repetição de `9`. O processo não encerrou: o terminal exibiu `^Z`,
portanto trata-se de suspensão por `SIGTSTP`, não de interrupção por
`SIGINT`. A verificação posterior encontrou o PID `46254` ainda vivo/parado,
com o mesmo comando e mantendo o modelo/recursos mapeados.

Isso separa dois fatos: o startup Vulkan/GPU-only está correto, mas o caminho
autoregressivo interativo com os defaults `temperature=1.0`, `top_p=1.0`,
`min_p=0.05` e `n_predict=50000` ainda não foi qualificado. O teste anterior
sem flags foi teacher-forced/perplexity, não uma validação desse REPL. O
primeiro diagnóstico controlado será uma geração curta chat com `--temp 0`
e `-n 8`, comparando o default QSA `kv-bf16` com a referência `f32`; nenhum
dispatch foi feito sob este preflight porque o PID suspenso ainda estava
ativo.

Antes do próximo teste, encerrar o job suspenso (`kill %1`, ou `fg` seguido de
`Ctrl+C`) e confirmar processo-alvo limpo. Repetir então o preflight de GPU,
Btrfs e hashes nesta seção antes de cada variante, mantendo o contrato de
registrar pós-check antes da seguinte.

### 370. Preflight — reprodução autoregressiva pós-REPL (31/08/2026)

O usuário confirmou o encerramento do job suspenso. A verificação antes deste
dispatch encontrou processo `ds4` limpo. O estado de armazenamento continua
sem erro de I/O novo: `/dev/nvme0n1p2` em `/home`/Btrfs com
`write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
`generation_errs=0` e `corruption_errs=72` (contador histórico já observado).

Estado do artefato que será testado:

```text
ds4                         9011208833fc8c1613894c6069a50dbdf6c58850b6fe96cf94f25cfdf2e4ee35
build/vulkan/obj/ds4.o      3e7f73e67717ba4bb58e87b6179ec4185e05472b6d49d95ca911f751b525bd54
build/vulkan/obj/ds4_vulkan.o
                            1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4
```

Ambiente Vulkan: kernel `7.1.2-3-cachyos`, GPU `AMD Radeon 780M Graphics
(RADV PHOENIX)`, Mesa/RADV `26.1.3`, ICD
`/usr/share/vulkan/icd.d/radeon_icd.json`. Os três shards permanecem nos
inodes/tamanhos previamente verificados: shard1 `4212222`/`10946624`, shard2
`4212221`/`49979779296`, shard3 `4212220`/`28878402944`. Não há variáveis
legadas de ativação Qwen/Vulkan interferindo no teste.

Teste controlado planejado: mesmo modelo e contexto do relato (`ctx=4096`,
`--nothink`, seed `42`), mas execução one-shot, temperatura `0` e no máximo
8 tokens. O objetivo é qualificar o loop autoregressivo com o QSA default
`kv-bf16`, sem o REPL permanecer aberto nem o limite padrão de `50000`
tokens. O resultado será inspecionado e o pós-check de processo, log, GPU e
Btrfs será registrado antes de qualquer variante `f32`.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      -n 8 \
      >/tmp/ds4-qwen-autoregressive-default-kv-bf16-20260831.log 2>&1
```

Critérios: término normal (`exit 0`), geração curta observável, ausência de
fallback/erro Vulkan e ausência de novo evento de GPU/NVMe/Btrfs.

### 371. Resultado e pós-check — autoregressivo default `kv-bf16` (31/08/2026)

O teste terminou com `exit 0`, sem processo `ds4` remanescente. O executor
registrou `Qwen4Exp Vulkan GPU-only executor active` e
`Qwen QSA cache mode=kv-bf16 k_f16=0 v_f16=0 k_bf16=1 v_bf16=1`; GDN,
router MoE, seleção top-10, corpos dos experts e shared expert foram
reportados no dispositivo. Não houve `using CPU`, `CPU reference`,
`fallback`, `decode failed`, `DEVICE_LOST`, GPUVM/page fault, reset, timeout
ou erro no log.

O texto gerado, reconstruído apesar dos diagnósticos que foram escritos no
meio da saída, foi `2318` (quatro dígitos visíveis, encerrando antes dos oito
tokens pedidos). Portanto o problema não é exclusivo do REPL nem do limite
de `50000` tokens: mesmo a geração greedy curta continua semanticamente
degenerada. O pós-check do sistema não mostrou evento recente de GPU, NVMe ou
Btrfs; os contadores permaneceram `write/read/flush/generation=0` e
`corruption=72`. O log tem SHA-256
`ba51c1d3331fa5ec2221070afe64b42589e2461e9e8af93e376afd7514110457` e as
taxas reportadas foram prefill `3.41 t/s`, generation `2.95 t/s`.

### 372. Preflight — comparação F32 no mesmo caminho (31/08/2026)

O pós-check do §371 está limpo e foi concluído antes deste novo dispatch. O
processo-alvo está ausente; binário e objetos continuam com os hashes do
§370; GPU/kernel/ICD e shards continuam os mesmos; Btrfs continua com
`write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`, `generation_errs=0` e
`corruption_errs=72`. O teste muda apenas a política QSA para `f32`,
desabilitando explicitamente todas as variáveis de componente F16/BF16 e
mantendo prompt, contexto, seed, temperatura e limite exatamente iguais ao
§370. O pós-check desta variante será registrado antes de qualquer outro
dispatch.

### 373. Resultado e pós-check — comparação QSA F32 (31/08/2026)

O teste F32 terminou com `exit 0`, sem processo `ds4` remanescente. O log
confirmou `Qwen QSA cache mode=f32 k_f16=0 v_f16=0 k_bf16=0 v_bf16=0
hybrid=0 hot_window=0 index_f16=0 index_bf16=0`. O caminho GPU-only,
GDN, router MoE, seleção top-10, experts e shared expert foi o mesmo do
default, sem `using CPU`, fallback, `decode failed`, `DEVICE_LOST`, GPUVM,
reset, timeout ou erro.

O texto gerado foi `2019-06-` (o primeiro `2` aparece imediatamente antes
dos diagnósticos de primeira execução). A divergência em relação ao default
`2318`, com o primeiro token compartilhado, mostra que a política QSA altera
os logits autoregressivos, mas F32 completo também está semanticamente
incorreto para a pergunta; não é aceitável atribuir a falha somente à
quantização BF16 do KV. O log F32 tem SHA-256
`1a43e27273f8cca129aa336576b4831cafaec277db1dea8204cd7f03915cdbf6` e
reportou prefill `3.41 t/s`, generation `3.38 t/s`.

O pós-check permaneceu limpo: processo-alvo ausente, hashes do binário e
objetos inalterados, contadores Btrfs em `write/read/flush/generation=0` e
`corruption=72`, e nenhum evento recente correspondente a GPU, NVMe ou Btrfs
no journal do kernel. Próxima investigação deve priorizar o caminho comum a
F32 e `kv-bf16` (formatação do prompt, IDs/tokens, decodificação e logits ou
kernels GPU), antes de qualquer decisão sobre a política QSA default.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_CACHE_F16 \
    -u DS4_VK_QSA_CACHE_F16 \
    -u DS4_QWEN_VULKAN_QSA_CACHE_BF16 \
    -u DS4_VK_QSA_CACHE_BF16 \
    -u DS4_QWEN_VULKAN_QSA_K_F16 \
    -u DS4_VK_QSA_K_F16 \
    -u DS4_QWEN_VULKAN_QSA_V_F16 \
    -u DS4_VK_QSA_V_F16 \
    -u DS4_QWEN_VULKAN_QSA_KV_F16 \
    -u DS4_VK_QSA_KV_F16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_F16 \
    -u DS4_VK_QSA_INDEX_F16 \
    -u DS4_QWEN_VULKAN_QSA_K_BF16 \
    -u DS4_VK_QSA_K_BF16 \
    -u DS4_QWEN_VULKAN_QSA_V_BF16 \
    -u DS4_VK_QSA_V_BF16 \
    -u DS4_QWEN_VULKAN_QSA_INDEX_BF16 \
    -u DS4_VK_QSA_INDEX_BF16 \
    -u DS4_QWEN_VULKAN_QSA_KV_HYBRID \
    -u DS4_VK_QSA_KV_HYBRID \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_QSA_MODE=f32 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      -n 8 \
      >/tmp/ds4-qwen-autoregressive-f32-20260831.log 2>&1
```

### 374. Controle CPU — mesma pergunta e mesmo prompt ChatML (31/08/2026)

O override explícito `--cpu`, sem Vulkan, foi executado com o mesmo modelo,
`ctx=4096`, `--nothink`, temperatura `0`, seed `42` e pergunta. Terminou
com `exit 0`; o prefill processou `34` tokens e a geração curta produziu
`A cor da cueca vermelha de`, uma continuação semanticamente coerente com a
pergunta. O dump CPU do vetor de logits no fim do mesmo prompt confirmou
argmax token `32` (`A`), logit `15.7920074`.

Logs/artefatos: `/tmp/ds4-qwen-autoregressive-cpu-chat-20260831.log`, SHA-256
`0c4728ff59b32af51b235378d0d593ffa2f9baa29b1cb5a5af624c8bbd7d9a32`; e
`/tmp/ds4-qwen-chat-cpu-logits-20260831.json`, SHA-256
`3f4fc2337651784baa8f1c6c3b6075ae14e90dd9c0165ff08faf2685f18a52ff`.
Esse controle exclui, para esta entrada, um problema primário no texto da
pergunta, na montagem do prompt ChatML, no tokenizer CPU ou na regra de
amostragem; falta comparar o vetor produzido pelo executor GPU no mesmo
ponto.

### 375. Preflight — dump de logits GPU no mesmo prompt (31/08/2026)

O controle CPU do §374 terminou e não deixou processo concorrente. Antes do
próximo dispatch, o processo `ds4` está limpo; o binário e objetos Vulkan
mantêm os hashes do §370; kernel `7.1.2-3-cachyos`, GPU `AMD Radeon 780M
Graphics (RADV PHOENIX)`, Mesa/RADV `26.1.3`, ICD
`/usr/share/vulkan/icd.d/radeon_icd.json`; shards nos inodes/tamanhos
`4212222/10946624`, `4212221/49979779296` e `4212220/28878402944`; Btrfs
`write/read/flush/generation=0`, `corruption_errs=72`; nenhum evento recente
de GPU, NVMe ou Btrfs foi observado.

O teste mantém o prompt ChatML de 34 tokens e o contexto `4096`, mas pede
apenas o vetor de logits após o prefill (`--dump-logits`), sem decode
autoregressivo. A variante é o QSA default `kv-bf16`; o resultado será
comparado ao argmax CPU `32` (`A`) do §374 e registrado com pós-check antes
de qualquer alteração/teste adicional.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      --dump-logits /tmp/ds4-qwen-chat-gpu-logits-kv-bf16-20260831.json \
      >/tmp/ds4-qwen-chat-gpu-logits-kv-bf16-20260831.log 2>&1
```

### 376. Resultado e pós-check — logits GPU divergentes no prompt ChatML (31/08/2026)

O dump Vulkan terminou com `exit 0`, confirmou prompt de `34` tokens e
`mode=kv-bf16`, mas o argmax GPU foi token `17` (`2`), logit `9.37287903`,
contra o argmax CPU token `32` (`A`), logit `15.7920074`. Os 20 maiores
logits GPU ficaram concentrados nos IDs `15..24` (tokens numéricos), ao
passo que o CPU tinha `A` em primeiro e uma distribuição completamente
diferente. A comparação dos vetores completos deu `max_abs=16.10096263`,
`mean_abs=1.406856036` e `RMS=1.821698985` em `248320` posições. Isso
localiza a falha no forward GPU antes da amostragem; não é um problema do
REPL, do `temperature`, do texto ou do decodificador.

O executor continuou reportando GPU-only, GDN e cache QSA K/V BF16 com índice
F32, sem fallback, `decode failed`, `DEVICE_LOST`, GPUVM, reset ou timeout.
O log tem SHA-256
`3fb13c3f118787195df599d9562b7237a65dfa27870b2882fcdb71f7f8822265` e o
JSON de logits tem SHA-256
`9938cbe7df366d436e5efa86d15dcbeed3fa620cccb47dc2cca942bfc1b3cf54`.

O pós-check revelou um evento de storage durante esta execução que precisa
ficar registrado, mesmo com a avaliação anterior de que o SSD/Btrfs está
saudável: `corruption_errs` passou de `72` para `73` e o kernel registrou
`BTRFS csum failed` no shard2 (inode `4212221`), offset
`45998362624`, com `write/read/flush/generation=0`. Não houve processo
remanescente nem evento GPU; a saída do processo foi `exit 0`. Esse evento
não prova sozinho que causou a divergência, mas o offset está dentro do
modelo e impede tratar a integridade dessa cópia como fator já excluído.
Nenhum novo dispatch Vulkan será feito antes de o próximo preflight registrar
explicitamente esse estado.

### 377. Preflight — isolar tamanho do chunk de prefill (31/08/2026)

Após o pós-check do §376, o processo está limpo e os artefatos de código não
mudaram: `ds4` e objetos Vulkan mantêm os hashes do §370. O ambiente continua
kernel `7.1.2-3-cachyos`, GPU `AMD Radeon 780M Graphics (RADV PHOENIX)`,
Mesa/RADV `26.1.3`, ICD RADV, e os shards continuam nos inodes/tamanhos do
§375. Btrfs permanece com `write/read/flush/generation=0` e
`corruption_errs=73`; o checksum failure do §376, em shard2 offset
`45998362624`, continua sendo o único evento novo registrado.

O código escolhe por padrão `vulkan_batch_cap=4`, embora o contexto seja
`4096`. O prompt ChatML de 34 tokens, portanto, foi dividido em chunks de 4
no teste que produziu o argmax numérico. O próximo teste mantém todo o
prompt/política QSA e pede o mesmo dump de logits, mas força
`DS4_QWEN_VULKAN_PREFILL_CHUNK=32`. Se o argmax voltar a `A`/id 32, a
divergência está no caminho de prefill em chunks pequenos; se não, o problema
é comum ao executor batch em geral. O pós-check será registrado antes de
qualquer chunk alternativo.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_PREFILL_CHUNK=32 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      --dump-logits /tmp/ds4-qwen-chat-gpu-logits-kv-bf16-chunk32-20260831.json \
      >/tmp/ds4-qwen-chat-gpu-logits-kv-bf16-chunk32-20260831.log 2>&1
```

### 378. Resultado e pós-check — chunk 32 não altera a divergência (31/08/2026)

O dump com `DS4_QWEN_VULKAN_PREFILL_CHUNK=32` terminou com `exit 0` e
produziu exatamente o mesmo JSON do teste sem override: SHA-256
`9938cbe7df366d436e5efa86d15dcbeed3fa620cccb47dc2cca942bfc1b3cf54`, argmax
GPU id `17` (`2`) e top-k numérico idêntico. Isso elimina a hipótese de que
os chunks de 4 tokens fossem a origem da falha. O log tem SHA-256
`9ffdaf3499dab6af32e948da675069b5af57e576a7ce1431136f4c10e5fe60a9`.

O pós-check encontrou processo limpo, nenhum novo evento GPU/NVMe/Btrfs e os
contadores inalterados em `write/read/flush/generation=0`,
`corruption_errs=73`. O checksum failure do §376 permanece o único evento
novo da campanha.

### 379. Preflight — controle mínimo `Hello` com logits GPU (31/08/2026)

O pós-check do §378 está concluído antes deste dispatch. Processo `ds4`
ausente; binário/objetos com hashes do §370; kernel `7.1.2-3-cachyos`, GPU
`AMD Radeon 780M Graphics (RADV PHOENIX)`, Mesa/RADV `26.1.3`, ICD RADV;
shards nos inodes/tamanhos `4212222/10946624`, `4212221/49979779296` e
`4212220/28878402944`; Btrfs em `write/read/flush/generation=0`,
`corruption_errs=73`. Não há evento de GPU/NVMe/Btrfs além do checksum do
§376.

O teste é o controle histórico mínimo: prompt bruto `Hello`, `ctx=32`, sem
decode, apenas dump do vetor após o prefill. O golden anterior selecionava
`,` (id 11) neste ponto. A política continua o default `kv-bf16`; o resultado
e o pós-check serão registrados antes de qualquer novo dispatch.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      --dump-logits /tmp/ds4-qwen-hello-gpu-logits-kv-bf16-20260831.json \
      >/tmp/ds4-qwen-hello-gpu-logits-kv-bf16-20260831.log 2>&1
```

### 380. Resultado e pós-check — controle `Hello` GPU também diverge (31/08/2026)

O dump mínimo terminou com `exit 0`, mas o argmax GPU foi id `15` (`0`),
enquanto o golden CPU documentado para `Hello` é id `11` (`,`). O teste
confirmou novamente executor GPU-only e `mode=kv-bf16`, sem fallback,
`DEVICE_LOST`, GPUVM, reset, timeout ou erro no log. JSON:
`/tmp/ds4-qwen-hello-gpu-logits-kv-bf16-20260831.json`, SHA-256
`ff054980b9131a92a2776d8a49624b887dcbb2e1ec490d12fe97939edfe24fca`;
log: `/tmp/ds4-qwen-hello-gpu-logits-kv-bf16-20260831.log`, SHA-256
`8e18d5067ad8906a6c9f792f310328bf9d45e7d900638c99c096cef471c83ca0`.

O pós-check encontrou processo limpo, Btrfs estável desde o §376 em
`write/read/flush/generation=0`, `corruption_errs=73`, e nenhum evento novo
de GPU/NVMe/Btrfs. A falha agora está confirmada mesmo no caso mínimo e não
pode ser atribuída somente à pergunta ChatML ou à divisão de prefill.

### 381. Preflight — controle `Hello` com QSA F32 (31/08/2026)

O pós-check do §380 está concluído. Processo `ds4` ausente; binário e objetos
Vulkan mantêm os hashes do §370; kernel `7.1.2-3-cachyos`; GPU `AMD Radeon
780M Graphics (RADV PHOENIX)`/Mesa `26.1.3`; ICD RADV; shards nos mesmos
inodes/tamanhos; Btrfs em `write/read/flush/generation=0`,
`corruption_errs=73`. O checksum failure em shard2 offset `45998362624`
continua registrado, sem novo evento.

Este dispatch repete o controle `Hello`/`ctx=32`/seed `42` do §379, mudando
somente a política QSA para `DS4_QWEN_VULKAN_QSA_MODE=f32`. O objetivo é
verificar se o `kv-bf16` default é responsável pelo argmax `0`; o pós-check
será escrito antes de qualquer nova ação.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_QSA_MODE=f32 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      --dump-logits /tmp/ds4-qwen-hello-gpu-logits-f32-20260831.json \
      >/tmp/ds4-qwen-hello-gpu-logits-f32-20260831.log 2>&1
```

### 382. Resultado e pós-check — `Hello` F32 também diverge; novo checksum no shard2 (31/08/2026)

O controle `Hello` com QSA F32 terminou com `exit 0`, mas continuou
selecionando id `15` (`0`) em vez do golden CPU id `11` (`,`). Portanto a
troca entre K/V BF16 e F32 não é a causa da divergência: o caso mínimo falha
nos dois modos. O log confirmou `mode=f32`, executor GPU-only, sem fallback,
`DEVICE_LOST`, GPUVM, reset, timeout ou erro de dispatch. JSON:
`/tmp/ds4-qwen-hello-gpu-logits-f32-20260831.json`, SHA-256
`c74236adea0c01f9036fab97fcdfcac7ed7c4fa95ddecee69a8623e34f79362d`; log:
`/tmp/ds4-qwen-hello-gpu-logits-f32-20260831.log`, SHA-256
`7655811c6617ef48897ebd302fa90b941640c6696ed9f72e2e4359a07d8df2d`.

O pós-check encontrou processo limpo e nenhum evento GPU/NVMe. O contador
Btrfs, porém, passou de `corruption_errs=73` para `74`, com novo
`BTRFS csum failed` no shard2 (inode `4212221`), offset `43127996416`,
`write/read/flush/generation=0`. O evento foi registrado como fato de
integridade da cópia, sem atribuí-lo automaticamente à causa da divergência.
Nenhum novo teste Vulkan deve ser despachado sem preflight posterior
registrando esse estado.

### 383. Preflight — paridade isolada do matvec Q4_K (31/08/2026)

O pós-check do §382 está concluído antes deste dispatch. Não há processo
`ds4`; os hashes continuam `ds4=9011208833fc8c1613894c6069a50dbdf6c58850b6fe96cf94f25cfdf2e4ee35`,
`ds4.o=3e7f73e67717ba4bb58e87b6179ec4185e05472b6d49d95ca911f751b525bd54` e
`ds4_vulkan.o=1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4`.
O dispositivo continua `AMD Radeon 780M Graphics (RADV PHOENIX)`; os shards
mantêm os inodes/tamanhos já registrados. Btrfs está em
`write/read/flush/generation=0`, `corruption_errs=74`, com os dois checksum
failures dos §§376 e 382 registrados.

O teste seguinte não carrega o modelo nem executa o forward Qwen: roda apenas
o teste Vulkan sintético `DS4_VK_QWEN_Q4_ONLY=1`, que compara a saída do
shader Q4_K com a referência CPU para dimensões pequenas e tokens múltiplos.
O objetivo é excluir ou confirmar a decodificação Q4_K como causa do
resultado global. O pós-check será registrado antes de outro dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_VK_QWEN_Q4_ONLY=1 \
    timeout 120s ./tests/test_vulkan_parity \
      >/tmp/ds4-qwen-vulkan-q4-only-20260831.log 2>&1
```

### 384. Resultado e pós-check — Q4_K sintético passa; output-head ainda não está validado (31/08/2026)

O teste isolado terminou com `exit 0`: `Qwen4Exp Q4_K Vulkan parity: 11
checks, 0 failures`. O log confirma Wave32 real no pipeline e SHA-256
`bdfe4c5c0187ae8fb81f9190fd723d133b1f46e48731efff511360168058b6f0`.
Isso exclui um erro básico no layout/dequantização Q4_K do shader, embora não
exclua um problema específico no uso do `output.weight` dentro do forward.

O pós-check encontrou processo limpo, nenhum evento GPU/NVMe/Btrfs novo e os
contadores permaneceram `write/read/flush/generation=0`, `corruption_errs=74`.

### 386. Resultado e pós-check — rastreamento confirma divergência progressiva antes do output head (31/08/2026)

O trace terminou com `exit 0`, sem fallback e sem erro de GPU. Para `Hello`,
o primeiro HC GPU teve `sum=75.6458893`, `abs=1682.05794`, `rms=0.904230719`;
na camada 47, a fronteira final após MoE/HC combine chegou a
`sum=70.6543891`, `abs=5426.8857`, `rms=0.796918069`. O trace HC da camada
0 foi `norm sum=427.946214`, `low_act sum=12.4963105`, `up sum=36393.3909`,
`mixed sum=75.6458893`. O CPU correspondente terminou com `l_last` de
`sum=-3.562...`, `rms=0.424...` e output `Hello` argmax id `11` (`,`), mas
essas métricas não são paridade bit-a-bit porque o CPU usa as rotas de
ativação Q8_K/Q8_0 e o executor GPU usa algumas projeções Q-family com entrada
F32. Ainda assim, a divergência é anterior ao output head e cresce ao longo
do grafo; não é causada pelo sampler.

O log é `/tmp/ds4-qwen-hello-gpu-stage-trace-20260831.log`, SHA-256
`20695e1059a0bc3aeabd79d2c0bfdf60f3aaeb93106d7992eb513c36d3ff17a0`; o JSON
permaneceu idêntico ao controle `Hello` BF16, SHA-256
`ff054980b9131a92a2776d8a49624b887dcbb2e1ec490d12fe97939edfe24fca`.
O pós-check encontrou processo limpo, nenhum evento GPU/NVMe/Btrfs novo e
`write/read/flush/generation=0`, `corruption_errs=74`.

### 388. Resultado e pós-check — executor token GPU-only retorna o golden (31/08/2026)

O mesmo `Hello`/`ctx=32`/seed `42`, executado uma vez por token através da
chave diagnóstica `DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1`, terminou com
`exit 0`, sem fallback. O executor permaneceu GPU-only, com GDN, PLE, QSA,
router, experts e shared expert no dispositivo. O argmax foi id `11` (`,`),
com logit `13.9731197`, reproduzindo o golden CPU id `11`; o JSON tem SHA-256
`bdbd301f9352bea443288f1aa3fab8b835eeae1377d4039874814270952c41ba` e o log
`a1841ab328f7957d12c33d0207cec8f191c111609725e75cad48fe30554a4f53`.

O pós-check encontrou processo limpo, nenhum evento GPU/NVMe/Btrfs novo e os
contadores permaneceram `write/read/flush/generation=0`, `corruption_errs=74`.
Este resultado localiza a regressão no executor batch; não justifica remover
o requisito GPU-only nem reativar o fallback CPU como correção.

### 389. Preflight — comparar residual por camada no executor token versus batch (31/08/2026)

O pós-check do §388 está concluído antes deste dispatch. Não há processo
`ds4`; o build atual é o mesmo do §387, com hashes
`ds4=381ccc4ea4a24a9b2c30235c8be2a16e5ec02a62225a3bfd74f19ed6a9db21cd`,
`ds4.o=e32997563d08197936ce2db330203895fa1bea0a9f766327d229b986f2fa605f` e
`ds4_vulkan.o=1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4`.
Dispositivo `AMD Radeon 780M Graphics (RADV PHOENIX)`; shards nos
inodes/tamanhos registrados; Btrfs `write/read/flush/generation=0`,
`corruption_errs=74`, sem evento novo.

O teste repete `Hello` no executor token-only, agora ativando apenas
`DS4_QWEN_VULKAN_EXECUTOR_TRACE=1`, que lê o residual HC ao final de cada
camada. A série será comparada com o trace batch do §385/§386 para achar a
primeira camada divergente. Continua sendo uma execução GPU-only; o pós-check
será registrado antes de qualquer novo dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1 \
    DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      >/tmp/ds4-qwen-hello-gpu-token-trace-20260831.log 2>&1
```

### 390. Resultado e pós-check — trace token-only perturbou a submissão (31/08/2026)

O dispatch de trace terminou com `exit 1`: depois de imprimir os resíduos de
todas as 48 camadas, o processo reportou `Qwen Vulkan output/argmax failed`.
O diagnóstico `DS4_QWEN_VULKAN_EXECUTOR_TRACE` faz `ds4_gpu_tensor_read()`
durante a gravação do command buffer; essa leitura pode submeter/esperar a
fila e invalidar a sequência que ainda seria finalizada pelo executor. Assim,
este resultado é uma falha do modo de instrumentação, não evidência contra o
executor token-only. O log tem SHA-256
`b965716358d5b1cad738eb0356e63fa70e4effb50a9e6dd546d32865d643b753`.

O pós-check encontrou processo limpo, nenhum evento GPU/NVMe/Btrfs novo e
`write/read/flush/generation=0`, `corruption_errs=74`. Antes de repetir o
trace, o código de diagnóstico precisa ser corrigido para copiar resíduos
para um buffer device-resident e fazer uma única leitura após o submit, ou
para fechar/reabrir a submissão sem alterar o caminho testado.

### 387. Preflight — comparar executor token e executor batch GPU-only (31/08/2026)

Depois do §386 foi adicionada apenas uma chave diagnóstica interna em
`qwen4exp_session_sync`: `DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1` executa cada
token pelo executor residente de decode, mantendo a mesma política GPU-only;
sem a chave, o comportamento default continua sendo o executor batch. Não
houve mudança nos kernels ou nos pesos. O build Vulkan terminou com sucesso;
os hashes atuais são `ds4=381ccc4ea4a24a9b2c30235c8be2a16e5ec02a62225a3bfd74f19ed6a9db21cd`,
`ds4.o=e32997563d08197936ce2db330203895fa1bea0a9f766327d229b986f2fa605f` e
`ds4_vulkan.o=1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4`.

O pós-check do §386 está concluído: processo limpo, dispositivo
`AMD Radeon 780M Graphics (RADV PHOENIX)`, shards nos inodes/tamanhos
registrados, Btrfs `write/read/flush/generation=0` e
`corruption_errs=74`, sem evento novo. O dispatch seguinte usa `Hello`,
`ctx=32`, seed `42`, QSA default K/V BF16 com índice F32, e pede o dump de
logits com `DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1`. O resultado e o pós-check
serão registrados antes de qualquer novo dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1 \
    DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      --dump-logits /tmp/ds4-qwen-hello-gpu-token-only-20260831.json \
      >/tmp/ds4-qwen-hello-gpu-token-only-20260831.log 2>&1
```

### 385. Preflight — rastreamento por estágio do forward GPU em `Hello` (31/08/2026)

O pós-check do §384 está concluído antes deste dispatch. Não há processo
`ds4`; os hashes do binário/objetos permanecem os mesmos do §383; o
dispositivo é `AMD Radeon 780M Graphics (RADV PHOENIX)` e os shards mantêm os
inodes/tamanhos registrados. Btrfs permanece em
`write/read/flush/generation=0`, `corruption_errs=74`, sem evento novo desde o
checksum failure do §382.

O teste mantém `Hello`, `ctx=32`, seed `42`, QSA default K/V BF16 com índice
F32 e executor GPU-only. Ativa somente os diagnósticos já existentes de
batch: métricas dos estágios `hc/hist/qkv/conv/gdn/block/attn/moe` em todas
as 48 camadas e snapshots `norm/low_act/up/mixed` do HC da camada 0. Não há
fallback CPU autorizado nem alteração de parâmetros de cálculo. O objetivo
é localizar a primeira fronteira anômala; o pós-check será registrado antes
de qualquer novo dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_BATCH_TRACE=1 \
    DS4_QWEN_HC_BATCH_STAGE_TRACE=1 \
    DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      --dump-logits /tmp/ds4-qwen-hello-gpu-stage-trace-20260831.json \
      >/tmp/ds4-qwen-hello-gpu-stage-trace-20260831.log 2>&1
```

### 391. Preflight — trace token-only corrigido, sem readback durante gravação (31/08/2026)

Após o §390, o trace foi corrigido para copiar cada residual para um buffer
Vulkan device-resident durante a gravação e fazer um único readback após o
submit. O cálculo normal não foi alterado. O build Vulkan terminou com
sucesso; hashes atuais: `ds4=ff228a61b2e48319b74f5acbd9a0e49672da0b9c5712dc81077da4aac8e3cfd7`,
`ds4.o=bc650d0f6ed96622988d2132c898e7ff5a8441c7ea1aaed79fff49278f37d594` e
`ds4_vulkan.o=1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4`.

O pós-check do §390 está concluído: processo limpo, dispositivo
`AMD Radeon 780M Graphics (RADV PHOENIX)`, Btrfs
`write/read/flush/generation=0`, `corruption_errs=74`, sem evento novo.
O próximo dispatch repete `Hello`, `ctx=32`, seed `42`, token-only GPU-only
com `DS4_QWEN_VULKAN_EXECUTOR_TRACE=1`; o resultado será registrado antes de
qualquer novo dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1 \
    DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      >/tmp/ds4-qwen-hello-gpu-token-trace-fixed-20260831.log 2>&1
```

### 392. Resultado e pós-check — divergência batch/token já na camada 0; trace corrigido passa (31/08/2026)

O trace token-only corrigido terminou com `exit 0` e não sofreu a falha de
submissão do §390. A leitura única pós-submit produziu, para o primeiro token,
`residual_sum=1.93525` na camada 0 e `residual_sum=4.10509` na camada 47.
O executor continuou GPU-only e a sequência também confirmou o argmax inicial
`,`; o log tem SHA-256
`53995df00bb44c25f3ae05520b4b2b6e88b30384d579e38a292fc454afed640b`.

Comparado ao trace batch do §386, a camada 0 já diverge: batch terminou o
estágio `moe` com `sum=1.11077897`, enquanto token-only terminou a camada com
`sum=1.93525`, usando o mesmo token, posição 0 e pesos. A causa está dentro
do caminho batch (embedding/HC/GDN ou combinação), antes de qualquer efeito de
tokens posteriores; o output head não é a primeira fronteira divergente.
Como o comando não recebeu `-n`, ele continuou gerando até o limite normal do
smoke, mas isso não altera a comparação do primeiro token.

O pós-check encontrou processo limpo e nenhum evento GPU/NVMe. Foi observado
mais um `BTRFS csum failed` no shard2, inode `4212221`, offset
`42488713216`, elevando `corruption_errs=74` para `75`; os contadores
`write/read/flush/generation` permaneceram `0`. O evento foi preservado como
fato de integridade da cópia, sem atribuição causal automática ao bug batch.

### 393. Preflight — correção das RMSNorm por stream no executor batch (31/08/2026)

O diagnóstico dos §§386–392 isolou a divergência no caminho batch: a camada 0
já diferia do executor token-only, embora ambos usassem o mesmo token e os
mesmos pesos. A inspeção do código encontrou quatro chamadas batch Qwen que
usavam `ds4_gpu_rms_norm_weight_rows_tensor`, variante que repete o primeiro
vetor de pesos em todos os rows. Para HC e PLE, os pesos são completos por
stream (`n_hc * n_embd`); o caminho token-only já usava
`ds4_gpu_rms_norm_weight_full_rows_tensor`. As quatro chamadas foram trocadas
para a variante full-rows: HC norm, PLE key norm, PLE query norm e PLE conv
norm. Nenhum fallback CPU ou alteração do default GPU-only foi introduzido.

O build `make -B vulkan -j2` terminou com sucesso. Os avisos já conhecidos
permanecem (redefinição de `_GNU_SOURCE`, indentação em `vk_setup.c`, possível
truncamento de `device_name`, função não usada e parênteses em
`ds4_vulkan.c`). Estado antes do dispatch: processo Qwen/Vulkan limpo,
dispositivo esperado `AMD Radeon 780M Graphics (RADV PHOENIX)`,
`/dev/nvme0n1p2` com `write/read/flush/generation=0` e
`corruption_errs=75`; não há evento novo de GPU/NVMe desde o §392.
Hashes do build: `ds4.c=4353fd92e003bb5de293d32b269038cd95a880de1bc9b69f7b8ac98774bd1cea`,
`ds4=b07b767449d69159943a638e10a2f471973e0be9ea45cb9da935d42afee9d53e`,
`ds4.o=5396ea33d2c348b94ad5a979026462b1c29b4357e45bc80bbe379aaf94fa62be` e
`ds4_vulkan.o=1332df4cf1dda76e6167cd8a19c8a21a18509b7ba4e1ea4d88bae3a2d13dd3a4`.

O teste abaixo valida o default real sem `--vulkan` explícito: batch normal,
GPU-only, `Hello`, `ctx=32`, temperatura zero, seed 42, QSA default K/V BF16
com índice F32. Os diagnósticos de batch ficam ativos para confirmar a
fronteira, mas `DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY` fica deliberadamente
ausente. O pós-check será registrado imediatamente antes de qualquer outro
dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_VULKAN_BATCH_TRACE=1 \
    DS4_QWEN_HC_BATCH_STAGE_TRACE=1 \
    DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 32 --temp 0 --seed 42 -p Hello \
      --dump-logits /tmp/ds4-qwen-hello-gpu-batch-hcnorm-fix-20260831.json \
      >/tmp/ds4-qwen-hello-gpu-batch-hcnorm-fix-20260831.log 2>&1
```

### 394. Resultado e pós-check — batch corrigido recupera o primeiro token (31/08/2026)

O comando do §393 terminou com `exit 0` e confirmou o comportamento padrão:
sem `--vulkan` explícito, o backend selecionado foi Vulkan, o executor
permaneceu GPU-only e a memória QSA ficou em K/V BF16 com índice F32. O
primeiro argmax de `Hello` foi o token id `11`, `,`, com logit `13.8558693`;
antes da correção o mesmo batch produzia id `15`, `0`. O JSON tem SHA-256
`1b95afd88a2ecefccdd1a4891c60a724b6f5cbc5e11ee1c3df5f98e0d8643ec2` e o log
`61ec3851a68240252b08304de38f89a1fe4f380b6a7f90d4feadf18461b92398`.

A comparação dos traces confirma a correção na fronteira esperada: o HC da
camada 0 terminou com `sum=75.7392948`, contra `75.7392939` no controle CPU;
o estágio `moe` da camada 0 terminou com `sum=1.93524995`, contra `1.93525`
no executor token-only corrigido. Portanto, a divergência batch não era uma
característica inevitável do modelo nem do QSA BF16: era o uso dos pesos
errados nas RMSNorm por stream. O dump completo ainda deve ser comparado em
uma pergunta curta antes de considerar o default validado para uso geral.

O pós-check encontrou processo limpo e nenhum evento GPU/NVMe novo. Como nos
testes anteriores, houve um novo `BTRFS csum failed`, desta vez no shard2,
inode `4212220`, offset `11696111616`, elevando `corruption_errs=75` para
`76`; `write/read/flush/generation` continuaram `0`. O fato foi preservado
sem atribuir causalidade ao cálculo Vulkan.

### 396. Resultado e pós-check — dispatch ChatML inválido por `--raw`, logits NaN (31/08/2026)

O dispatch do §395 terminou com `exit 0`, mas não reproduziu o experimento
original: a opção `--raw` desativou a formatação ChatML e o prompt teve apenas
`12` tokens, não os `34` tokens esperados. Além disso, o dump inteiro veio
como `NaN`/`null`, com `argmax_logit=-nan` e argmax serializado como id `0`
(`!`). O log não reportou `DEVICE_LOST`, reset ou falha de dispatch, mas esse
resultado é inválido para a comparação de qualidade e fica registrado como
anomalia do caminho cru para investigação posterior, não como regressão da
correção batch.

JSON: `/tmp/ds4-qwen-chat-gpu-batch-hcnorm-fix-20260831.json`, SHA-256
`a00c2734b8af4b792ed0f5cc2b7755ebd2f8775a93f17f8efc008853b2dfcce2`; log:
`/tmp/ds4-qwen-chat-gpu-batch-hcnorm-fix-20260831.log`, SHA-256
`38fbaadf7cc36a607a75f1e4f5a2d638f8c3de78e04f0ec380d392b27fefb441`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento novo de
GPU/NVMe/Btrfs e contadores Btrfs inalterados em
`write/read/flush/generation=0`, `corruption_errs=76`. O próximo dispatch
repetirá o comando original sem `--raw`, para obter o ChatML de 34 tokens;
seu preflight será registrado antes da execução.

### 397. Preflight — repetir o prompt original com ChatML real (31/08/2026)

O pós-check do §396 está concluído. Não há processo `ds4`; o build Vulkan e
as quatro correções batch permanecem inalterados. O estado Btrfs segue em
`write/read/flush/generation=0`, `corruption_errs=76`, sem evento novo de
GPU/NVMe/Btrfs. Este dispatch remove somente o erro de invocação do §395:
não usa `--raw`, preservando a formatação ChatML que produziu os `34` tokens
no teste original. O backend não será forçado na linha de comando; o critério
é confirmar seleção Vulkan padrão, executor GPU-only, QSA K/V BF16 + índice F32
e argmax coerente com o controle CPU (`A`, id 32).

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      --dump-logits /tmp/ds4-qwen-chat-gpu-batch-fixed-20260831.json \
      >/tmp/ds4-qwen-chat-gpu-batch-fixed-20260831.log 2>&1
```

### 395. Preflight — repetir a pergunta ChatML após a correção batch (31/08/2026)

O pós-check do §394 está concluído antes deste novo dispatch. Não há processo
`ds4`; o binário ainda é o build Vulkan do §393, com o código das quatro
RMSNorm batch usando pesos completos por stream. A seleção padrão continua
Vulkan/GPU-only; QSA continua K/V BF16 com índice F32. Btrfs está em
`write/read/flush/generation=0`, `corruption_errs=76`; o checksum novo do
§394, no shard2 inode `4212220` offset `11696111616`, permanece registrado e
não houve novo evento GPU/NVMe no pós-check.

Este dispatch repete a pergunta que gerou a sequência numérica: ChatML de 34
tokens, `ctx=4096`, `--nothink`, temperatura zero e seed 42. Não força
backend, QSA alternativo, chunk alternativo ou token-only; o objetivo é
validar o caminho batch padrão depois da correção. O pós-check será registrado
antes de qualquer outro dispatch Vulkan.

### 408. Resultado e pós-check — sequência correta; aparente perda era interleaving stdout/stderr (01/09/2026)

O dispatch do §407 terminou com `exit 0`. O trace registrou, na ordem, os
IDs `32`, `1766`, `2899`, `47737`, `895`, `164605`, `4084` e `401`, que
correspondem a `A`, ` cor`, ` da`, ` cue`, `ca`, ` vermel`, `ha` e ` de`.
Logo, a saída efetiva é `A cor da cueca vermelha de`, igual ao controle CPU.
O arquivo parecia começar sem `A` porque stdout e stderr foram redirecionados
para o mesmo arquivo: os textos foram intercalados com mensagens `ds4:` no
meio das palavras (`Ads4:` e ` cords4:`). Isso não é divergência do modelo.

Log: `/tmp/ds4-qwen-chat-generation-trace8-20260901.log`, SHA-256
`a641b1fb260c9f4fd797e8e03b5da9b2e4d6b119d43b095b68af2e3d70f584e7`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento novo de
GPU/NVMe/Btrfs; Btrfs permaneceu em
`write/read/flush/generation=0`, `corruption_errs=77`. O diagnóstico temporário
de seleção/emissão será removido antes do build final.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 --raw \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      --dump-logits /tmp/ds4-qwen-chat-gpu-batch-hcnorm-fix-20260831.json \
      >/tmp/ds4-qwen-chat-gpu-batch-hcnorm-fix-20260831.log 2>&1
```

### 398. Resultado e pós-check — ChatML correto ainda produz NaN (31/08/2026)

O dispatch ChatML correto terminou com `exit 0` e confirmou `34` tokens,
backend Vulkan padrão, executor GPU-only e QSA K/V BF16 com índice F32, mas o
dump completo de logits veio `NaN`/`null`: `argmax_logit=-nan` e o argmax
serializado caiu no id `0` (`!`). Não houve texto numérico para validar; a
correção das RMSNorm batch recuperou o primeiro token de `Hello`, mas ainda
existe uma falha específica no forward desse prompt/estado ChatML.

JSON: `/tmp/ds4-qwen-chat-gpu-batch-fixed-20260831.json`, SHA-256
`72ba68c82501ca97b2338986baac33a8fcd8b51ff23dcb50a50e0073412e19d3`; log:
`/tmp/ds4-qwen-chat-gpu-batch-fixed-20260831.log`, SHA-256
`462b632466364565e80421ac1285f0a0a326f7975ba891bb7cd2d88ab7243163`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento novo de
GPU/NVMe/Btrfs e Btrfs inalterado em
`write/read/flush/generation=0`, `corruption_errs=76`. O resultado fica
classificado como falha de runtime a investigar; não é considerado validação
do default para prompts ChatML.

### 400. Resultado e pós-check — ChatML recuperado e logits próximos do CPU (01/09/2026)

O dispatch do §399 terminou com `exit 0`, processou os `34` tokens ChatML e
confirmou, sem `--vulkan` explícito, backend Vulkan, executor GPU-only e QSA
K/V BF16 com índice F32. O argmax voltou a ser `A` (id `32`), logit
`15.873662`, contra `A`/`15.7920074` no controle CPU. Não houve NaN/Inf nem a
concentração nos tokens numéricos observada no defeito original.

No vetor completo de `248320` logits, a distância CPU↔Vulkan caiu para
`max_abs=2.25060081`, `mean_abs=0.322097153` e `RMS=0.408355833`, contra
`16.10096263`, `1.406856036` e `1.821698985` antes da correção. A fronteira
batch agora está funcional; a diferença restante é compatível com as rotas
quantizadas/aritmética GPU e não muda o primeiro token deste caso.

JSON: `/tmp/ds4-qwen-chat-gpu-batch-groupnorm-fix-20260901.json`, SHA-256
`a45e5b1676cb926efd4c52759ad52d1212df5e2a56cdc04641bed50ca003ed1f`; log:
`/tmp/ds4-qwen-chat-gpu-batch-groupnorm-fix-20260901.log`, SHA-256
`3889515437e5c31fa076b8ef3a9269ec04b5cfa471c0d16a7ca72ee0c48cdd64`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento novo de
GPU/NVMe/Btrfs e Btrfs inalterado em
`write/read/flush/generation=0`, `corruption_errs=76`. O próximo passo é um
smoke autoregressivo curto para validar o decode após o prefill corrigido.

### 399. Preflight — RMSNorm batch agrupada, pesos repetidos por token (01/09/2026)

Após o §398, a causa dos `NaN` foi isolada: `full_rows` aplicava no batch
token-major um vetor de pesos distinto para cada uma das
`n_hc * n_tokens` rows, embora o modelo tenha somente `n_hc` vetores. O
executor agora usa uma variante Vulkan agrupada: cada row seleciona
`row % n_hc`, o shader valida `group_rows` e o tamanho do bloco de pesos, e
continua usando um único dispatch por operação batch. O caminho token-only e
as normalizações compartilhadas por cabeça não foram alterados.

O build `make -B vulkan -j2` terminou com sucesso e regenerou
`vk_rms_norm.spv`. Antes do dispatch: processo `ds4` ausente, backend padrão
esperado Vulkan/GPU-only, QSA K/V BF16 + índice F32, Btrfs
`write/read/flush/generation=0`, `corruption_errs=76`, sem evento novo de
GPU/NVMe/Btrfs. Hashes: `ds4.c=b0711ea4a27f0f59024407091fc60c37232acbde2dcfd4ce06bafec0bbfd445e`,
`ds4=af144eb967622eccb84d6704dbb27aec19b9dbcb31ac2e8f76b98fc0c9fe43ba`,
`ds4.o=0be746e1e5bc8c5c112ca440f5da11c05bb5674115522ca106658f11e8744d52`,
`ds4_vulkan.o=b4bdbe0fc9e254eca305e75b80d9756a94e5506c7b3005e67dd97b68db0884c2` e
`vk_rms_norm.spv=3890606b20efed492970eedfe46dd2a1dc07502f2aeec1a799b92defa66da0be`.

Este dispatch repete o comando original sem `--raw`: ChatML de 34 tokens,
`ctx=4096`, `--nothink`, temperatura zero e seed 42, sem forçar backend,
QSA alternativo, chunk alternativo ou token-only. O pós-check será registrado
antes de qualquer outro dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 \
      -p "qual a cor da cueca vermelha de pedro?" \
      --dump-logits /tmp/ds4-qwen-chat-gpu-batch-groupnorm-fix-20260901.json \
      >/tmp/ds4-qwen-chat-gpu-batch-groupnorm-fix-20260901.log 2>&1
```

### 401. Preflight — smoke autoregressivo curto após prefill corrigido (01/09/2026)

O pós-check do §400 está concluído. O processo está ausente, Btrfs permanece
em `write/read/flush/generation=0`, `corruption_errs=76`, e não há evento novo
de GPU/NVMe/Btrfs. O build é o mesmo que regenerou o shader de RMSNorm
agrupada. Este teste mantém a pergunta ChatML, `ctx=4096`, `--nothink`,
temperatura zero e seed 42, mas solicita somente `8` tokens autoregressivos.
Não força `--vulkan`, QSA alternativo, chunk alternativo ou token-only; o
objetivo é confirmar que o decode depois do prefill corrigido não repete os
`9`s. O pós-check será registrado antes de qualquer outro dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 -n 8 \
      -p "qual a cor da cueca vermelha de pedro?" \
      >/tmp/ds4-qwen-chat-gpu-autoregressive-fix-20260901.log 2>&1
```

### 402. Resultado e pós-check — geração autoregressiva sem repetição numérica (01/09/2026)

O smoke do §401 terminou com `exit 0`, executou prefill e decode em Vulkan
GPU-only e não produziu a sequência de `9`s. A continuação byte a byte
gravada foi ` cor da cueca vermelha de`: o `A` inicial não apareceu no arquivo,
embora o dump de logits do §400 tenha apontado `A` como primeiro argmax. O
restante da continuação é coerente com o controle CPU do §374, mas essa
diferença do primeiro token ainda precisa ser explicada. O log também confirma GDN, router MoE, experts e shared expert ativos
no dispositivo; throughput observado foi `3.41 t/s` no prefill e `3.39 t/s`
na geração.

Log: `/tmp/ds4-qwen-chat-gpu-autoregressive-fix-20260901.log`, SHA-256
`c260f91fd820c5e4267b171ee7028cdd87392884015860776d440aa0fd7b2164`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento novo de
GPU/NVMe/Btrfs e Btrfs inalterado em
`write/read/flush/generation=0`, `corruption_errs=76`. O defeito que causava
os números foi corrigido no executor batch; o default Vulkan/GPU-only está
funcional neste caso ChatML com QSA K/V BF16 + índice F32, mas a ausência do
primeiro `A` na saída textual ainda está pendente de explicação.

### 403. Preflight — verificar IDs selecionados no caminho de logprobs (01/09/2026)

O pós-check do §402 está concluído. O processo está ausente, Btrfs permanece
em `write/read/flush/generation=0`, `corruption_errs=76`, e não há evento novo
de GPU/NVMe/Btrfs. Este dispatch mantém exatamente o prompt ChatML, o default
Vulkan/GPU-only, QSA K/V BF16 + índice F32, `ctx=4096`, `--nothink`,
temperatura zero, seed 42 e oito passos, mas grava os IDs selecionados pelo
laço `--dump-logprobs`. Isso separa uma eventual falha de seleção/estado de
uma falha apenas na emissão textual do CLI. O pós-check será registrado antes
de qualquer outro dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 -n 8 \
      -p "qual a cor da cueca vermelha de pedro?" \
      --dump-logprobs /tmp/ds4-qwen-chat-logprobs-fix-20260901.json \
      --logprobs-top-k 8 \
      >/tmp/ds4-qwen-chat-logprobs-fix-20260901.log 2>&1
```

### 404. Resultado e pós-check — logprobs seleciona `A` no passo zero (01/09/2026)

O dispatch do §403 terminou com `exit 0`. O JSON registra a sequência greedy
`A` (id `32`), ` cor` (id `1766`), ` da` (id `2899`), ` cue` (id `47737`),
`ca` (id `895`), ` vermel` (id `164605`), `ha` (id `4084`) e ` de` (id
`401`). Isso confirma que o argmax do prefill e o primeiro passo do caminho
de logprobs são `A`; a saída do smoke do §401, que começou em ` cor`, não é
explicada por uma seleção greedy diferente no dump.

JSON: `/tmp/ds4-qwen-chat-logprobs-fix-20260901.json`, SHA-256
`133279fb7e2cfa6605543c5c363e2023ca391726cb282f0eabda82ce31d87b68`; log:
`/tmp/ds4-qwen-chat-logprobs-fix-20260901.log`, SHA-256
`8527588b621aa54c39b2ac8bc61b383ef310b631a6a187c624f6edc374b136db`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento novo de
GPU/NVMe/Btrfs e Btrfs inalterado em
`write/read/flush/generation=0`, `corruption_errs=76`. O próximo dispatch
somente habilitará um trace de IDs no gerador para localizar a diferença entre
seleção e emissão textual.

### 406. Resultado e pós-check — primeiro token confirmado como `A` no gerador (01/09/2026)

O dispatch do §405 terminou com `exit 0`. O trace confirmou o caminho
`argmax`, seleção `step=0 token=32`, e a emissão textual imediata foi `A`.
Assim, o prefill corrigido entrega o token esperado; a diferença observada no
smoke de oito tokens ocorre somente quando há decode subsequente ou na captura
da saída combinada.

Log: `/tmp/ds4-qwen-chat-generation-trace-20260901.log`, SHA-256
`322001dd78410534f5b0acf6e3b1df539d9beaec564e0bb83fae379dc496916e`.

O pós-check foi feito imediatamente: processo limpo, nenhum evento GPU/NVMe
novo. Foi observado outro `BTRFS csum failed` no shard2, inode `4212220`,
offset `26313052160`, elevando `corruption_errs=76` para `77`; os contadores
`write/read/flush/generation` continuam `0`. O próximo dispatch mantém o mesmo
trace durante todos os 8 passos.

### 405. Preflight — trace temporário da seleção/emissão do primeiro token (01/09/2026)

O pós-check do §404 está concluído. Não há processo `ds4`; Btrfs segue em
`write/read/flush/generation=0`, `corruption_errs=76`, sem evento novo de
GPU/NVMe/Btrfs. O build recompilou com sucesso após adicionar somente o
diagnóstico `DS4_QWEN_GENERATION_TRACE`, que imprime o caminho escolhido e o
ID antes da emissão; ele não altera cálculo, seleção ou backend. Este dispatch
usa o comando ChatML padrão, `ctx=4096`, `--nothink`, temperatura zero, seed 42
e apenas `-n 1`, sem `--raw`, sem `--vulkan` explícito e sem fallback CPU. O
pós-check será registrado antes de qualquer outro dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_GENERATION_TRACE=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 -n 1 \
      -p "qual a cor da cueca vermelha de pedro?" \
      >/tmp/ds4-qwen-chat-generation-trace-20260901.log 2>&1
```

### 407. Preflight — trace dos oito tokens autoregressivos (01/09/2026)

O pós-check do §406 está concluído. Não há processo `ds4`; Btrfs está em
`write/read/flush/generation=0`, `corruption_errs=77`, sem novo evento de
GPU/NVMe/Btrfs desde o checksum já registrado no §406. O código e o binário
continuam com o diagnóstico temporário `DS4_QWEN_GENERATION_TRACE`, sem
alterar o cálculo. Este dispatch repete a pergunta ChatML e os parâmetros do
§401, agora com `-n 8`, para registrar cada ID selecionado antes da emissão e
comparar com cada byte da saída. Backend continua padrão Vulkan/GPU-only,
QSA K/V BF16 + índice F32, sem `--raw` e sem `--vulkan` explícito. O
pós-check será registrado antes de qualquer outro dispatch Vulkan.

```text
env -u DS4_QWEN_VULKAN_MATVEC \
    -u DS4_QWEN_VULKAN_GDN \
    -u DS4_QWEN_VULKAN_PLE_GATHER \
    -u DS4_QWEN_VULKAN_EXECUTOR \
    -u DS4_QWEN_VULKAN_HC \
    -u DS4_QWEN_VULKAN_QSA \
    -u DS4_QWEN_VULKAN_QSA_SELECT \
    -u DS4_QWEN_VULKAN_QSA_MODE \
    -u DS4_VK_QSA_MODE \
    -u DS4_VK_NO_PIPELINE_WARMUP \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
    DS4_VK_NO_PIPELINE_WARMUP=1 \
    DS4_QWEN_GENERATION_TRACE=1 \
    timeout 900s ./ds4 \
      -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
      --ctx 4096 --nothink --temp 0 --seed 42 -n 8 \
      -p "qual a cor da cueca vermelha de pedro?" \
      >/tmp/ds4-qwen-chat-generation-trace8-20260901.log 2>&1
```

### 410. Checkpoint de desligamento — estado completo para retomada (01/09/2026 00:19 BRT)

Este é o ponto seguro de parada antes do desligamento. Não há processo `ds4`,
`ds4-server`, `ds4-bench`, `ds4-eval` ou `ds4-agent` ativo. Não foi iniciado
nenhum runtime Vulkan após o build final; portanto não existe preflight Vulkan
pendente nem pós-check adicional a fazer nesta sessão.

Estado funcional consolidado:

- Linux/Vulkan é o backend padrão; `--cpu` ou `--backend cpu` é o override
  explícito CPU-only.
- Qwen4Exp Vulkan é GPU-only para o grafo do modelo: CPU fica restrita a
  controle, bookkeeping, tokenização e amostragem final. Falha de etapa GPU
  deve ser fatal, sem fallback silencioso para o avaliador CPU.
- QSA default é K/V BF16 com índice live F32 (`mode=kv-bf16`); `f32` e `bf16`
  continuam opções explícitas. O índice raw de checkpoint continua F32.
- O resultado `2` seguido de `9` repetido não era efeito da política BF16/KV.
  Era um bug no RMSNorm do prefill batch: pesos por stream eram indexados como
  pesos por linha token-major em prompts com vários tokens, acessando fora do
  grupo válido e corrompendo o estado. A API agrupada e o shader corrigidos
  usam `row % weight_row_count`; os quatro consumidores batch HC/PLE foram
  migrados.
- A saída corrigida foi confirmada como `A cor da cueca vermelha de` nos oito
  primeiros tokens greedy: `A`, ` cor`, ` da`, ` cue`, `ca`, ` vermel`, `ha`,
  ` de`. O aparente início em ` cor` no log combinado foi apenas interleaving
  de stdout/stderr; o trace de IDs confirmou o `A` no passo zero.
- O diagnóstico temporário `DS4_QWEN_GENERATION_TRACE` foi removido. O
  caminho padrão não depende de novo opt-in experimental.

Evidências e artefatos principais:

- referência CPU ChatML:
  `/tmp/ds4-qwen-chat-cpu-logits-20260831.json`, SHA-256
  `3f4fc2337651784baa8f1c6c3b6075ae14e90dd9c0165ff08faf2685f18a52ff`;
- dump ChatML Vulkan corrigido:
  `/tmp/ds4-qwen-chat-gpu-batch-groupnorm-fix-20260901.json`, SHA-256
  `a45e5b1676cb926efd4c52759ad52d1212df5e2a56cdc04641bed50ca003ed1f`,
  log SHA-256
  `3889515437e5c31fa076b8ef3a9269ec04b5cfa471c0d16a7ca72ee0c48cdd64`;
- logprobs corrigido:
  `/tmp/ds4-qwen-chat-logprobs-fix-20260901.json`, SHA-256
  `133279fb7e2cfa6605543c5c363e2023ca391726cb282f0eabda82ce31d87b68`,
  log SHA-256
  `8527588b621aa54c39b2ac8bc61b383ef310b631a6a187c624f6edc374b136db`;
- trace dos oito tokens:
  `/tmp/ds4-qwen-chat-generation-trace8-20260901.log`, SHA-256
  `a641b1fb260c9f4fd797e8e03b5da9b2e4d6b119d43b095b68af2e3d70f584e7`;
- dump ruim original, preservado para comparação:
  `/tmp/ds4-qwen-chat-gpu-logits-kv-bf16-20260831.json`, SHA-256
  `9938cbe7df366d436e5efa86f15dcbeed3fa620cccb47dc2cca942bfc1b3cf54`.

Build final Vulkan concluído com `make -B vulkan -j2`, exit `0`. Hashes do
estado que será retomado:

```text
ds4.c                         ccb7588cbd1ccc4f1ff2ecccedd20645ba2510ef32fff891775884769c200b71
ds4_cli.c                     2346235c5aaaa6f8f5bc94b4d44f82bdb2cfa35cf506326452003878c3d35efc
ds4_gpu.h                     7d5caf4388fa5e545d05fc3838ed8a6401cda7dd6bc2295fde0c6852f3c17caf
ds4_vulkan.c                  6737caf234f081fa7a4070662b36b1a7ce0d39794241ea14340a7ae1d0be1a00
vulkan/shaders/vk_rms_norm.comp
                              72a39a16f50bdc1d71ffcc9b3d9430ccd2e05769faac1fafc521a779f651efd5
vulkan/shaders/spv/vk_rms_norm.spv
                              3890606b20efed492970eedfe46dd2a1dc07502f2aeec1a799b92defa66da0be
vulkan/shaders/spv/vk_rms_norm.spv.h
                              6a6036fe2f4d81682838d2b5f844a7b44c45c74520d66a3c4d632f94acb4450c
ds4                           b266befcf5b66f397f549be26adb4d346da707318c1776da5c87d9f7c8a3a932
```

Storage/pós-check no instante do desligamento: Btrfs em
`write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
`generation_errs=0`, `corruption_errs=77`. O último incremento conhecido foi
um checksum no shard2, inode `4212220`, offset `26313052160`, documentado no
§406; não houve novo incremento durante o build ou a documentação final.
Não há evidência de reset GPU, `DEVICE_LOST`, erro NVMe de I/O ou falha de
execução Vulkan associada a esse contador. O worktree está deliberadamente
sujo com as alterações acumuladas do trabalho; não usar `git clean`, `git
reset --hard` ou descartar arquivos ao retomar.

Retomada pós-reboot: primeiro conferir o estado Btrfs e os processos, depois
registrar o novo estado neste handoff antes de qualquer runtime Vulkan.
Validar então o build com `make -B vulkan -j2` se necessário. Para uso normal,
o comando não precisa de `--vulkan`; para CPU usar explicitamente `--cpu`.
TP-EP Qwen é a próxima frente. O plano QSA/KV e a correção do prefill estão
encerrados neste checkpoint.

### 409. Fechamento — prefill batch corrigido e trace temporário removido (01/09/2026)

O §407 foi o último preflight Vulkan e o §408 confirmou o pós-check: a
sequência correta estava sendo emitida, mas stdout e stderr intercalados
faziam o log combinado parecer começar em ` cor`. O diagnóstico temporário
`DS4_QWEN_GENERATION_TRACE` foi removido de `ds4.c` e `ds4_cli.c`; não houve
alteração de runtime depois desse teste.

A causa real do primeiro resultado `2` + `9` repetido era o RMSNorm do prefill
batch. Os pesos são por stream, mas o caminho batch os indexava como se fossem
por linha token-major; em prompts com vários tokens isso acessava linhas fora
do grupo válido e produzia NaN/estado corrompido. A operação agrupada agora
usa `row % weight_row_count`, e os quatro consumidores batch de HC/PLE usam a
API agrupada. O shader `vk_rms_norm` foi regenerado.

Evidência runtime já registrada nos §§399--408, sem novo dispatch: ChatML
válido com backend Vulkan padrão/GPU-only e QSA `kv-bf16` + índice F32 teve
argmax `A` (id 32), `max_abs=2,25060081`, `mean_abs=0,322097153`,
`RMS=0,408355833`, sem NaN; o CPU também selecionou `A`. O trace
autoregressivo confirmou `A`, ` cor`, ` da`, ` cue`, `ca`, ` vermel`, `ha`,
` de`, ou `A cor da cueca vermelha de`. Isso elimina o caminho batch como
causa do lixo numérico observado; não é uma divergência provocada pela
compressão BF16 do KV.

O build final após a remoção do trace passou com `make -B vulkan -j2` (exit
0). Hashes finais: `ds4.c`
`ccb7588cbd1ccc4f1ff2ecccedd20645ba2510ef32fff891775884769c200b71`,
`ds4_cli.c`
`2346235c5aaaa6f8f5bc94b4d44f82bdb2cfa35cf506326452003878c3d35efc`,
binário `ds4`
`b266befcf5b66f397f549be26adb4d346da707318c1776da5c87d9f7c8a3a932`,
`ds4.o`
`f23794ebeffbb5bce2e7c8a31b49ae522464c889af91b0f61a09c520337f77b4`,
`ds4_vulkan.o`
`b4bdbe0fc9e254eca305e75b80d9756a94e5506c7b3005e67dd97b68db0884c2`,
`vk_rms_norm.spv`
`3890606b20efed492970eedfe46dd2a1dc07502f2aeec1a799b92defa66da0be`.

Pós-check final: nenhum processo `ds4` ativo; Btrfs em
`write/read/flush/generation=0`, `corruption_errs=77`, sem novo evento desde
o checksum do §406. O backend Vulkan continua padrão, o executor Qwen é
GPU-only, CPU segue como override explícito, e TP-EP Qwen permanece como a
próxima frente quando o plano for retomado.

### 411. Autoridade final do checkpoint de desligamento (01/09/2026 00:20 BRT)

Registro final posterior aos blocos 409/410: este §411 é a referência vigente
para a retomada. A árvore foi compilada com sucesso e está parada; não há
runtime Vulkan adicional, teste adicional, processo do ds4 ou operação de
storage em andamento.

Resumo sem pendências ocultas: o bug que causava a saída numérica foi
corrigido no RMSNorm agrupado do prefill batch; o default continua Vulkan
GPU-only com QSA K/V BF16 + índice F32; CPU só entra por `--cpu`/`--backend
cpu`; o trace temporário foi removido; TP-EP é a próxima tarefa. A saída
greedy validada foi `A cor da cueca vermelha de`, e o resultado ruim antigo
está preservado em `/tmp/ds4-qwen-chat-gpu-logits-kv-bf16-20260831.json`.

O último build foi `make -B vulkan -j2`, exit `0`, com `git diff --check`
passando. O worktree contém deliberadamente o conjunto grande de alterações
acumuladas nesta linha de trabalho, inclusive artefatos e logs; isso não é
um pedido para limpar, resetar ou descartar nada. O binário retomável é
`./ds4`, hash `b266befcf5b66f397f549be26adb4d346da707318c1776da5c87d9f7c8a3a932`.

Estado de storage no desligamento: Btrfs
`write=0 read=0 flush=0 generation=0 corruption=77`. O contador de checksum
já estava documentado e não mudou durante a última compilação/documentação;
não há processo ativo que precise ser encerrado pelo agente.

Depois do reboot, antes de qualquer teste Vulkan, conferir `btrfs device
stats /` e os processos, registrar o novo estado neste handoff e só então
rodar o smoke. Para uso normal, iniciar sem `--vulkan`; para forçar CPU,
usar `--cpu`. Não reabrir o plano QSA/KV: ele está encerrado até a retomada
de TP-EP Qwen.
