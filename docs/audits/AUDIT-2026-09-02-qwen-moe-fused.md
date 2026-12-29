# Audit — Qwen4Exp MoE fused decode tiles (2026-09-02)

## Implementação concluída

- O caminho padrão de `ssm_out` Q6_K×Q8_K foi promovido; `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=0` continua como escape explícito para A/B.
- Adicionados tiles Wave32 para IQ2_XS e IQ3_XXS que carregam a ativação Q8_K uma vez por tile, calculam gate e up juntos, aplicam SwiGLU e gravam `mid` diretamente.
- Adicionado tile IQ4_NL de down projection que percorre os slots selecionados e acumula a redução ponderada em registradores, gravando o output diretamente.
- O ROWLIST permanece opt-in (`DS4_QWEN_VULKAN_MOE_ROWLISTS=1`); o caminho padrão usa os tiles novos. `DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP=0` e `DS4_QWEN_VULKAN_MOE_FUSED_DOWN=0` reabrem a cadeia anterior para A/B.
- Os três shaders foram compilados e embutidos em SPIR-V; `ds4_vulkan.c` e `ds4.c` compilaram no namespace Vulkan.

## Estado da sessão antes do primeiro teste Vulkan

Coletado em `2026-09-02T10:52:18-03:00`, antes de executar qualquer teste Vulkan desta implementação:

- Host: `ai-terminator`
- Kernel: `Linux 7.1.2-3-cachyos #1 SMP PREEMPT_DYNAMIC Mon, 29 Jun 2026 14:34:35 +0000 x86_64`
- GPU: AMD Radeon 780M Graphics (RADV PHOENIX), device `0x15bf`, integrada
- Vulkan: instance `1.4.350`; device API `1.4.348`; RADV/Mesa `26.1.3-arch3.1`
- Dispositivos: `/dev/dri/card1`, `/dev/dri/renderD128`
- Térmica: `16.8 C`
- Dmesg recente: havia registros anteriores de `amdgpu VM memory stats ... is non-zero when fini` e dois `Fence fallback timer expired on ring gfx_0.0.0`; não houve ainda teste desta implementação após esta coleta.

## Validação pendente

Executar primeiro a paridade Vulkan do corpo MoE, depois o smoke do modelo real e o A/B com os escapes `=0`. Registrar um novo estado de sessão imediatamente antes de cada teste Vulkan adicional.

## Gate amplo e estado antes do gate isolado

- O primeiro `./tests/test_vulkan_parity` foi bloqueado pelo guard de GTT antes dos casos: `GTT drain check blocked-full-parity try 0: 84 MiB`. Portanto ele não exercitou os shaders novos.
- Coleta imediatamente anterior ao próximo teste, em `2026-09-02T10:54:00-03:00`: host `ai-terminator`; kernel `Linux 7.1.2-3-cachyos #1 SMP PREEMPT_DYNAMIC Mon, 29 Jun 2026 14:34:35 +0000 x86_64`; AMD Radeon 780M / RADV Phoenix (`0x15bf`); Vulkan instance `1.4.350`, device API `1.4.348`, RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e `/dev/dri/renderD128`; térmica `16.8 C`.
- Os erros de GPU relevantes no dmesg continuam sendo somente registros anteriores: `VM memory stats ... is non-zero when fini` e dois `Fence fallback timer expired on ring gfx_0.0.0`; não houve nova falha Vulkan desde a coleta anterior.
- Próximo comando: `DS4_VK_QWEN_MOE_BATCH_ONLY=1 ./tests/test_vulkan_parity`, cobrindo os dois formatos fundidos com `n_tokens=3`.

## Primeiro gate isolado e estado antes do retry

- O gate isolado alcançou os shaders: `mid` teve erro máximo de `4.77e-7` (IQ2) e `2.38e-7` (IQ3), com `q8_mismatch=0/240` nos dois formatos.
- O teste antigo falhou somente porque o tile de down fundido não escreve o buffer de diagnóstico `partials`: quatro checks reportaram `partials=0` contra a referência. O output final foi calculado pelo caminho novo, por isso o teste foi ajustado para validar `partials` apenas no A/B legado.
- Estado coletado imediatamente antes do retry, em `2026-09-02T10:55:40-03:00`: host `ai-terminator`; kernel `Linux 7.1.2-3-cachyos #1 SMP PREEMPT_DYNAMIC Mon, 29 Jun 2026 14:34:35 +0000 x86_64`; AMD Radeon 780M / RADV Phoenix (`0x15bf`); Vulkan instance `1.4.350`, device API `1.4.348`, RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e `/dev/dri/renderD128`; térmica `16.8 C`.
- O dmesg não ganhou novos `GPUVM`/`DEVICE_LOST`; permanecem apenas os avisos anteriores de VM memory no encerramento e fence fallback de `10:30`.

## Estado antes do A/B legado

Coleta em `2026-09-02T10:56:07-03:00`, imediatamente antes de executar o
mesmo gate com `DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP=0` e
`DS4_QWEN_VULKAN_MOE_FUSED_DOWN=0`:

- Host/kernel: `ai-terminator`, Linux `7.1.2-3-cachyos`, x86_64.
- GPU/driver: AMD Radeon 780M Graphics (RADV PHOENIX), device `0x15bf`, Vulkan instance `1.4.350`, device API `1.4.348`, RADV/Mesa `26.1.3-arch3.1`.
- `/dev/dri`: `card1`, `renderD128`; térmica `16.8 C`.
- Dmesg: sem novos `GPUVM`, `DEVICE_LOST` ou fence desde o gate anterior; apenas os registros históricos já listados.

## Resultado dos gates

- Default fundido (`DS4_VK_QWEN_MOE_BATCH_ONLY=1`): `15480 checks, 0 failures`. IQ2_XS: `mid max_abs=4.77e-7`, `q8_mismatch=0/240`; IQ3_XXS: `mid max_abs=2.38e-7`, `q8_mismatch=0/240`.
- A/B legado (`DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP=0 DS4_QWEN_VULKAN_MOE_FUSED_DOWN=0`): `15480 checks, 0 failures`, incluindo partials, weighted sum e os mesmos checks de `mid`/Q8.
- Nenhum `GPUVM`, `DEVICE_LOST` ou erro de submit apareceu nos dois gates isolados. O gate amplo continua apenas bloqueado pelo guard de GTT antes da execução.
- Esta etapa está encerrada; o próximo bloco independente é output head Q4_K/argmax greedy.

## Implementação seguinte: output head Q4_K com argmax fundido

- Adicionado `vk_qwen_q4_k_q8_k_argmax.comp`: o stage 0 processa quatro linhas
  de vocabulário por Wave32, compartilha cada bloco Q8_K em LDS e grava apenas
  um par `(score,index)` por tile; o stage 1 reduz esses pares e grava o índice
  greedy. O caminho não materializa o vetor F32 de logits.
- O tile usa exatamente uma fatia de quatro valores por lane dentro de cada
  cluster de oito lanes; isso evita contar o mesmo dot oito vezes. Linhas de
  vocabulário incompletas no último tile recebem `-FLT_MAX`.
- `ds4_gpu_qwen_q4_k_q8_k_argmax_tensor` valida Wave32, integer-dot4,
  subgroup-clustered, limites do mapa, capacidade do Q8_K de entrada e cresce
  o scratch persistente de argmax conforme `ceil(n_vocab/4)`.
- O executor token e batch contém a variante para `output.weight` Q4_K, mas
  ela permanece opt-in até a equivalência autoregressiva no modelo real.
- `DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1` ativa o caminho; a ausência da flag,
  `=0` ou `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1` mantém o caminho anterior.
  Se uma
  chamada fast falhar, o executor continua na cadeia F32 existente.
- Como a API pública pode pedir logits depois do greedy, o executor marca o
  estado e recalcula o output head F32 somente nessa solicitação; o custo não
  é pago pelo caminho greedy normal.
- O shader foi compilado e embutido em SPIR-V; ainda faltam o build final e o
  gate de paridade Vulkan dedicado antes de promover este caminho como medido.

### Redução do custo do stage 1

O primeiro A/B E2E mostrou que quatro linhas por workgroup não eram uma boa
forma de fusão: o stage 0 caiu para `2.47 ms`, mas o stage 1 custou outros
`2.47 ms`, contra `4.46 ms` do matvec rows4 legado mais `0.02 ms` do argmax
antigo. O shader foi então reorganizado para uma Wave32 calcular 32 linhas,
reduzir o melhor índice dentro da própria wave e gravar um único par por tile
de 32 linhas. O scratch e o loop do stage 1 passaram a ser oito vezes menores;
as regras de desempate e a guarda do tile final permanecem determinísticas.
Esta variante foi regenerada e o binário/harness foram recompilados; a
paridade dedicada precisa ser repetida antes de qualquer conclusão de
desempenho.

### Estado antes da paridade após a redução do stage 1

Coletado em `2026-09-02T11:17:53-03:00`, imediatamente antes de
`DS4_VK_QWEN_Q4_ARGMAX_ONLY=1`. Host/kernel `ai-terminator`, Linux
`7.1.2-3-cachyos` x86_64; AMD Radeon 780M Graphics (RADV PHOENIX), device
`0x15bf`; Vulkan instance `1.4.350`, device API `1.4.348`, RADV/Mesa
`26.1.3-arch3.1`; `/dev/dri/card1` e `/dev/dri/renderD128`; térmica
`16.8 C`. Dmesg sem novos eventos amdgpu desde o smoke anterior.

## Estado da sessão antes do próximo teste Vulkan

Será coletado imediatamente antes do primeiro gate de paridade do novo output
head e anexado aqui com timestamp, host/kernel, GPU/driver, dispositivos DRM,
térmica e dmesg recente. Nenhum teste Vulkan do output head foi executado ainda.

### Coleta efetiva antes do gate dedicado

Coletado em `2026-09-02T11:08:34-03:00`, imediatamente antes de
`DS4_VK_QWEN_Q4_ARGMAX_ONLY=1 ./tests/test_vulkan_parity`:

- Host/kernel: `ai-terminator`; Linux `7.1.2-3-cachyos`, x86_64,
  `PREEMPT_DYNAMIC`.
- GPU/driver: AMD Radeon 780M Graphics (RADV PHOENIX), device `0x15bf`;
  Vulkan instance `1.4.350`, device API `1.4.348`, RADV/Mesa
  `26.1.3-arch3.1`.
- DRM: `/dev/dri/card1` e `/dev/dri/renderD128` presentes.
- Térmica: `16.8 C` em `thermal_zone0`.
- Dmesg: nenhum evento novo de GPU associado a esta implementação; os
  últimos avisos relevantes continuam sendo os históricos de fence fallback
  de `10:30` e VM memory stats no encerramento de processos entre `10:37`.

O primeiro gate terminou com `exit=1`, sem `DEVICE_LOST` ou erro de submit. O
shader chegou ao dispatch, mas escolheu `got=12` contra `expected=6` no fixture
de 13 linhas. A análise mostrou que o mapeamento Q4_K correto é um grupo
completo por lane dentro do cluster de oito lanes; a tentativa de repartir
quatro valores por lane descartava sete oitavos de cada grupo. Essa variante
foi revertida antes do retry.

### Estado antes do retry do argmax

Coletado em `2026-09-02T11:09:47-03:00`, imediatamente antes do retry:

- Host/kernel: `ai-terminator`; Linux `7.1.2-3-cachyos`, x86_64,
  `PREEMPT_DYNAMIC`.
- GPU/driver: AMD Radeon 780M Graphics (RADV PHOENIX), device `0x15bf`;
  Vulkan instance `1.4.350`, device API `1.4.348`, RADV/Mesa
  `26.1.3-arch3.1`.
- DRM: `/dev/dri/card1` e `/dev/dri/renderD128`; térmica `16.8 C`.
- Dmesg: sem novos eventos amdgpu desde a coleta de `11:08:34`; continuam
  apenas os avisos históricos já listados.

### Estado antes do smoke E2E real

Coletado em `2026-09-02T11:11:38-03:00`, imediatamente antes do smoke
Qwen Vulkan do executor completo. O host/kernel, GPU/driver Vulkan, nós DRM e
térmica permaneceram iguais (`ai-terminator`, Linux `7.1.2-3-cachyos`, AMD
780M/RADV PHOENIX `0x15bf`, instance `1.4.350`, device API `1.4.348`,
RADV/Mesa `26.1.3-arch3.1`, `/dev/dri/card1`, `/dev/dri/renderD128`,
`16.8 C`). O dmesg não mostrou novos eventos amdgpu; seguem somente os
avisos históricos de fence/VM já registrados.

Resultado do smoke E2E real: `exit=0`, com ativação explícita dos caminhos
GDN Q6×Q8, router paralelo, MoE fundido e `Qwen Q4_K x Q8_K fused greedy
argmax active`. Com `DS4_QWEN_PROFILE=1 DS4_VK_TS=1`, o stage
`batch_logits` registrou `4.94 ms` em dois dispatches do shader novo; a
execução terminou normalmente com `prefill 6.14 t/s` e `generation 130.48
t/s` para `-n 1`. O histograma mostrou um dispatch de quantização Q8_K e os
dois stages do argmax tile. Log: `/tmp/ds4-qwen-output-argmax-e2e-20260902.log`
(SHA-256 `3e6b4da1f76665baac67e3ca29e3bdf074c6191363ef8ffb819a08bed1a727cc`).

### Estado antes do A/B legado

Coletado em `2026-09-02T11:13:11-03:00`, imediatamente antes do controle com
`DS4_QWEN_VULKAN_OUTPUT_ARGMAX=0`. Host/kernel `ai-terminator`, Linux
`7.1.2-3-cachyos` x86_64; GPU AMD Radeon 780M Graphics (RADV PHOENIX),
device `0x15bf`; Vulkan instance `1.4.350`, device API `1.4.348`,
RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e `/dev/dri/renderD128`;
`thermal_zone0=16.8 C`. Não havia novo evento amdgpu desde o smoke anterior;
os avisos de fence fallback/VM memory permaneciam históricos.
Resultado da paridade após a redução: `exit=0`, `10 checks, 0 failures`.
O histograma do gate sintético registrou os dois stages do shader em `5.03 us`
no total, e nenhum novo evento amdgpu apareceu. Log:
`/tmp/ds4-qwen-q4-argmax-32rows-20260902.log` (SHA-256
`385e4e8cff9e70481fcfcca7f0205b4342266b2ed3de18aad659a7ef0f4a5dee`).

### Estado antes do smoke E2E com tile de 32 linhas

Coletado em `2026-09-02T11:18:33-03:00`, imediatamente antes do smoke real.
Host/kernel `ai-terminator`, Linux `7.1.2-3-cachyos` x86_64; AMD Radeon 780M
Graphics (RADV PHOENIX), device `0x15bf`; Vulkan instance `1.4.350`, device
API `1.4.348`, RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e
`/dev/dri/renderD128`; térmica `16.8 C`. Dmesg sem novos eventos amdgpu desde
o gate sintético; permanecem apenas os avisos históricos registrados.

Resultado do smoke E2E com a variante de 32 linhas: `exit=0`, sequência normal
e ativação do `Qwen Q4_K x Q8_K fused greedy argmax`. O stage `batch_logits`
ficou em `4.51 ms` (`2 dispatches` do shader novo), contra `4.46 ms` do
matvec rows4 legado e `0.02 ms` do argmax legado no A/B; a diferença está
dentro da variação observada, portanto o benefício atual é eliminar o
intermediário F32, não reduzir o tempo total do head. O smoke terminou com
`prefill 6.10 t/s` e `generation 124.67 t/s` para `-n 1`. Logs:
`/tmp/ds4-qwen-output-argmax-32rows-e2e-20260902.log` (SHA-256
`ec6565a405f3bdac5244aef6450852d0cc2abb260dd926d2c856506d1b1ea615`) e
controle legado `/tmp/ds4-qwen-output-argmax-legacy-20260902.log` (SHA-256
`651dd5d4c49e2858549e69ad9539bff97e47ff9e50d4cd07178f6583611bd621`).

### Estado antes da comparação autoregressiva do output head

Coletado em `2026-09-02T11:22:45-03:00`, imediatamente antes da nova
geração Vulkan com o caminho fundido. Host/kernel `ai-terminator`, Linux
`7.1.2-3-cachyos` x86_64; GPU AMD Radeon 780M Graphics (RADV PHOENIX),
device `0x15bf`; Vulkan instance `1.4.350`, device API `1.4.348`,
RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e `/dev/dri/renderD128`;
`thermal_zone0=16.8 C`. Não havia novo evento amdgpu/DEVICE_LOST; o dmesg
registrou apenas tráfego de firewall e um aviso Btrfs de checksum, que não
faz parte do caminho Vulkan nem bloqueia esta sessão.

O teste será repetido com `DS4_QWEN_VULKAN_OUTPUT_ARGMAX=0`, usando o mesmo
prompt, seed e comprimento, para comparar a sequência gerada e o custo do
head antes de iniciar o ledger de hazards/barreiras.

### Estado antes do controle legado da comparação autoregressiva

Coletado em `2026-09-02T11:24:02-03:00`, imediatamente antes do segundo
teste Vulkan. Host/kernel `ai-terminator`, Linux `7.1.2-3-cachyos` x86_64;
GPU AMD Radeon 780M Graphics (RADV PHOENIX), device `0x15bf`; device API
`1.4.348`, RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e
`/dev/dri/renderD128`; `thermal_zone0=16.8 C`. Sem novo `DEVICE_LOST` ou
evento amdgpu desde o teste anterior. O dmesg mostra novos avisos Btrfs de
checksum/corrupt após a coleta anterior; conforme o estado da sessão já
conhecido, isso é externo ao caminho Vulkan e não será tratado nesta etapa.

### Resultado da comparação autoregressiva

Os dois testes terminaram com `exit=0`, sem `DEVICE_LOST`, mas não produziram
a mesma sequência: com o caminho fundido explícito (`=1`) o stdout terminou
em `’t`, enquanto o controle (`=0`) terminou em `the` para o mesmo prompt
`Hello`, seed `42`, temperatura `0` e `-n 8`. O caminho fundido foi portanto
retirado do default imediatamente; continua disponível para diagnóstico e
A/B, mas não será usado até a causa da divergência ser isolada. Logs:
`/tmp/ds4-qwen-output-argmax-fused-n8-20260902.log` (SHA-256
`56e88fb9f30f1f9f11f16f9da8925156018edbdf30908b81108fe76c57aaa22b`) e
`/tmp/ds4-qwen-output-argmax-legacy-n8-20260902.log` (SHA-256
`f6af84a0193a4fb165d6a3dbf19fa395e3e26bad240ce5b421e98152b1519a38`).

### Retry após correção da redução F32

O stage 0 foi ajustado para acumular cada subtile de quatro linhas com a
mesma redução em clusters de oito lanes usada pelo matvec rows4 legado. A
paridade sintética final passou `10 checks, 0 failures`, log
`/tmp/qwen-final-argmax-parity-20260902.log` (SHA-256
`52a1a4ff28f2eaf99ba17ccb1183063155b980458470fc7b2769c655426efede`).

No modelo real, a nova execução com
`DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1`, `Hello`, seed 42, temperatura 0 e oito
tokens terminou com `exit 0`, sem erro de dispositivo, mas continuou gerando
`We’ve noticed that you haven’t`, enquanto o caminho legado gera
`Ids4 have ads4 problem with the`. Log:
`/tmp/qwen-argmax-rows4-fixed-20260902.log` (SHA-256
`fb5afea75bdfe83ae984d5c7ba5902a9a74e18f374144103d04c005175708656`). A
correção eliminou a hipótese de uma redução obviamente incompatível, mas não
fechou a equivalência do grafo completo. O argmax permanece opt-in e o
default continua usando matvec Q4_K rows4 + argmax legado.

### Decisão do output tiled

Foi adicionado `vk_matvec_q4_k_q8_k_tiled.comp` como A/B explícito por
`DS4_QWEN_VULKAN_OUTPUT_TILED=1`. O microbench final mediu o caminho legado
em `35,870 ms` para N=8, contra `236,138 ms` no tile de oito tokens e
`107,994 ms` na variante reduzida para quatro tokens. A sweep do head completo
teve p50 `4,601/9,197/18,128/35,842/71,302/142,143/283,875/567,304 ms` para
N=1/2/4/8/16/32/64/128. O executor real só calcula a última posição, então a
variante não tem reuso de ativação útil no caminho atual; não foi promovida e
permanece desligada por padrão.

Log da sweep: `/tmp/qwen-microbench-sweep-20260902-retry.log` (SHA-256
`60628beb5e84c3bbe248348a0078f68c933d9319b6c7dbb8a5936f762234e610`).
