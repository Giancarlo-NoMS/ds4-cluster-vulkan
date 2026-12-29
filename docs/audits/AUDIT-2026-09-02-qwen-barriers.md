# Audit — Qwen4Exp Vulkan hazards e barreiras (2026-09-02)

## Escopo

Este bloco trata somente da elisão de barreiras shader→shader dentro da
command buffer residente do executor Qwen. A política atual é uma barreira
global antes de cada dispatch, com exceções pontuais via
`ds4_gpu_dispatch_next_nobarrier()`. O ledger abaixo classifica a relação
producer/consumer; uma promoção só é permitida quando não existe RAW, WAR ou
WAW entre os dois dispatches e os slices de escrita são distintos.

## Baseline observado antes deste bloco

- O executor mantém uma command buffer por avaliação; as barreiras são
  contadas por `ds4_vk_stats_get_barriers()` e os dispatches por
  `ds4_vk_stats_get_dispatches()`.
- No smoke real anterior, a cadeia tinha aproximadamente 2.250 dispatches e
  uma barreira por dispatch quando não havia elisão; o estágio dominante era
  MoE, seguido por GDN/QSA/HC.
- O no-barrier D3 já existia para as projeções `z/alpha/beta` no frontend GDN,
  mas era opt-in no batch (`DS4_QWEN_VULKAN_D3_NOBARRIER=1`). O caminho token já
  usava a propriedade de saídas disjuntas quando o prequant compartilhado era
  válido.

## Ledger de lifetimes e hazards

| Região | Producer → consumer | Leitura/escrita | Classificação | Ação |
|---|---|---|---|---|
| GDN frontend | Q8_K/Q8_0 quantize → primeira projeção | scratch quantizado → leitura | RAW | manter barreira |
| GDN frontend | QKV → conv causal | QKV → `conv_out/history` | RAW | manter barreira |
| GDN frontend | QKV → z → alpha → beta | mesmo input/prequant read-only; quatro outputs disjuntos | sem RAW/WAR/WAW entre projeções | elidir após a primeira |
| GDN frontend | conv causal → coefficients | conv/history e coefficients usam outputs distintos; coefficients já está ordenado pela barreira anterior | sem hazard | elidir |
| GDN recurrence | conv/coefficients → recurrence | Q/K/V/Z/decay/beta → estado | RAW | manter barreira |
| GDN recurrence | recurrence → `ssm_out` | `gdn_out` → projeção | RAW | manter barreira |
| Routed MoE | router matmul → router select | logits → top-k | RAW | manter barreira |
| Routed MoE | router select → input Q8 | selected/weights e input Q8 têm destinos distintos; ambos leem input | sem hazard | elidir |
| Routed MoE | input Q8/selected → gate+up | inputs produzidos → tile expert-major | RAW | manter barreira |
| Routed MoE | gate+up/SwiGLU → mid Q8 | `mid` → quantização | RAW | manter barreira |
| Routed MoE | mid Q8 → down/reduce | `mid_q8` → down | RAW | manter barreira |
| Shared MoE | routed output → shared router | `routed_output` e `input` distintos; shared router só lê input | sem hazard | elidir quando os buffers são distintos |
| Shared MoE | shared router → shared gate/up | router output e gate/up outputs distintos; mesmo input read-only | sem hazard | elidir |
| Shared MoE | shared mid → down | mid → reconstrução/down | RAW | manter barreira |
| HC mixer | norm → reconstruct → low | cadeia de dependência | RAW | manter barreiras |
| HC mixer | low → SiLU → reconstruct → up | cadeia de dependência | RAW | manter barreiras |
| HC mixer | HC reduce → inject | `mixed` e `inject` são destinos distintos; inject relê `norm` já publicado | sem hazard | elidir |
| HC mixer | up/inject/norm → HC reduce | `up`/`norm` → reduce | RAW | manter barreira antes do reduce |
| HC combine | block/MoE → residual combine | block e residual → saída combinada | RAW | manter barreira |
| Output head | quantize → matvec/argmax | Q8_K → leitura | RAW | manter barreira |
| Output head | argmax stage 0 → stage 1 | scratch → leitura | RAW | manter barreira |

## Primeira promoção

A primeira alteração deste bloco torna o D3 batch padrão, mantendo
`DS4_QWEN_VULKAN_D3_NOBARRIER=0` como controle explícito. Também promove a
elisão de `router select → input Q8`, porque a prova depende somente de
destinos disjuntos e não altera a ordem de nenhum consumidor posterior.
O segundo caso tem o escape independente
`DS4_QWEN_VULKAN_MOE_ROUTER_Q8_NOBARRIER=0`, para que o A/B completo possa
separar suas 48 elisões das 108 elisões D3 observadas no token real.

O par conv→coefficients do GDN e as ilhas independentes do Shared MoE/HC
ficam para uma segunda leva: exigem validação separada por caminho token e
batch para evitar misturar a redução de barreiras com uma possível alteração
de sequência numérica.

## Critério de aceite

Para cada promoção: build Vulkan; gate de paridade Vulkan; smoke real com
estado da sessão documentado imediatamente antes do teste; A/B com o escape
`=0`; comparação de tokens, finitude, `DEVICE_LOST`/GPUVM e contagem de
dispatches/barreiras. Em caso de divergência, o default volta ao caminho
anterior e o escape permanece disponível para diagnóstico.

## Estado antes do primeiro teste Vulkan desta promoção

Coletado em `2026-09-02T11:32:08-03:00`, imediatamente antes do smoke E2E
default. Host/kernel `ai-terminator`, Linux `7.1.2-3-cachyos` x86_64; GPU
AMD Radeon 780M Graphics (RADV PHOENIX), device `0x15bf`, Vulkan device API
`1.4.348`, RADV/Mesa `26.1.3-arch3.1`; `/dev/dri/card1` e
`/dev/dri/renderD128`; `thermal_zone0=16.8 C`. Não havia novo `DEVICE_LOST`,
GPUVM ou fence desde os testes anteriores. O dmesg continha somente os
avisos históricos amdgpu e os avisos Btrfs de checksum já conhecidos nesta
sessão.

Comando planejado: executor Vulkan Qwen real, `Hello`, seed `42`, temperatura
`0`, `-n 1`, `DS4_VK_COUNT_DISPATCHES=1` e perfil por estágio. O controle será
repetido com `DS4_QWEN_VULKAN_D3_NOBARRIER=0`.

Resultado do default: `exit=0`, `2110 dispatches`, `1954 barriers`, sem
`DEVICE_LOST`/GPUVM/fence novo; a sequência curta terminou em `,`.

## Estado antes do controle Vulkan com D3 desligado

Coletado em `2026-09-02T11:33:19-03:00`, imediatamente antes do A/B. O
host/kernel, GPU/driver Vulkan, nós DRM e térmica permaneceram iguais:
`ai-terminator`, Linux `7.1.2-3-cachyos` x86_64, AMD Radeon 780M/RADV
PHOENIX `0x15bf`, device API `1.4.348`, RADV/Mesa `26.1.3-arch3.1`,
`/dev/dri/card1`, `/dev/dri/renderD128`, `16.8 C`. Não surgiu novo evento
amdgpu, `DEVICE_LOST`, GPUVM ou fence; os avisos Btrfs de checksum continuam
históricos e fora do caminho Vulkan.

## Resultado da segunda leva após o reset

O reboot atual começou às `2026-09-02 12:00:11 -03:00`. O boot anterior não
deixou um evento conclusivo de `DEVICE_LOST`, reset de GPU ou GPUVM entre o
último aviso amdgpu observado (`10:37:33`) e o reset manual; o histórico tinha
somente os eventos antigos de fence/VM. O registro da inicialização atual
indica reset pelo pino de reset da placa, portanto a causa exata do travamento
não pode ser atribuída a um dispatch Qwen específico.

Depois da retomada, a segunda leva promoveu no default os edges já classificados
como sem RAW/WAR/WAW: GDN conv→coefficients, HC reduce→inject, routed output→
shared router, shared router→gate/up e gate→up. Cada edge possui escape
independente; a tabela abaixo lista os nomes efetivos:

```text
DS4_QWEN_VULKAN_GDN_CONV_COEFF_NOBARRIER=0
DS4_QWEN_VULKAN_HC_REDUCE_INJECT_NOBARRIER=0
DS4_QWEN_VULKAN_MOE_SHARED_ROUTED_ROUTER_NOBARRIER=0
DS4_QWEN_VULKAN_MOE_SHARED_ROUTER_GATE_NOBARRIER=0
DS4_QWEN_VULKAN_MOE_SHARED_GATE_UP_NOBARRIER=0
```

No smoke real final (`Hello`, seed `42`, temperatura `0`, `ctx=32`), o caso
default terminou com `exit=0`, mesma saída autoregressiva de 8 tokens
(`Ids4 have ads4 problem with the`), `2254 dispatches / 1918 barriers` e
`generation 10,67 tok/s`. O controle com todos os escapes acima e os escapes
históricos (`D3=0` e router Q8=`0`) terminou com a mesma saída,
`2254 / 2206` e `10,76 tok/s`; não houve `DEVICE_LOST`, GPUVM ou novo evento
amdgpu em nenhum dos dois. Logs:

- default: `/tmp/ds4-qwen-barriers-lead2-default-n8-20260902.log`, SHA-256
  `f58beed044f33c24ec26a43056aa91aac9c04c9254dcba3a4a8b27bf02eea4ad`;
- controle: `/tmp/ds4-qwen-barriers-lead2-control-n8-20260902.log`, SHA-256
  `583c9d33f09fad4c6b22157aa2477836ea745a6c2768dc9fca2dbd909d1901c2`.

A validação `-n 1` isolou a contribuição da nova leva: `2110 / 1726` no
default contra `2110 / 2110` no controle, com `1726` barreiras no batch de
entrada, `384` a menos que o caminho conservador. Os gates sintéticos
recompilados permaneceram verdes: argmax `10/0`, MoE `15480/0` e GDN `44/0`.

## Decisão e próxima ação

A segunda leva fica promovida no default, com os escapes acima para
diagnóstico. A igualdade autoregressiva no smoke real e a ausência de falha
de dispositivo satisfazem o critério desta etapa; o throughput isolado variou
dentro do ruído de um único caso e não deve ser usado como ganho garantido.
O próximo alvo continua sendo o output Q4_K tiled (o argmax fundido segue
opt-in por causa da divergência registrada no audit MoE), seguido de uma
campanha longa com perfis por estágio.

## Terceira leva: projeções QSA independentes

O perfil fino separou o full-attention em `qsa_proj`, `qsa_indexer`,
`qsa_select`, `qsa_attention` e `qsa_out`. Dentro de `qsa_proj`, Q/K/V leem a
mesma ativação de entrada, mas escrevem destinos diferentes; a única exceção
é quando duas matvecs consecutivas usam o scratch comum de quantização. O
helper em `ds4.c` elide a barreira apenas quando esse scratch não é comum e
`DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER=0` desliga a promoção inteira para A/B.
O mesmo contrato foi aplicado ao par de projeções do indexer.

No smoke real default (`Hello`, seed 42, temperatura 0, `-n 8`), o lote
inicial registrou `2110 dispatches / 1690 barriers` e o decode
`2254 / 1882`. O controle com
`DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER=0` registrou `2110 / 1726` e
`2254 / 1918`, respectivamente. A saída foi igual nos dois casos; o default
mediu `prefill 6,30 t/s, generation 10,81 t/s` e o controle `6,40/10,62 t/s`,
variação compatível com o ruído de uma execução. Logs e hashes:

- default: `/tmp/qwen-qsa-proj-nobarrier-default-20260902.log`, SHA-256
  `f89920bf0de101f8a7d3633903981aad5ddc019fcf3dbb0b4f0764d9a26f6807`;
- controle: `/tmp/qwen-qsa-proj-nobarrier-control-20260902.log`, SHA-256
  `a5db4ae5679c833676341c10689f92f3a629ff6febdd3d56ea1ecf0376220be6`.

As três leituras de hazard permanecem obrigatórias: input read-only não
autoriza remover a barreira se o produtor também sobrescreve scratch comum;
destinos disjuntos não autorizam remover a barreira de uma dependência
posterior. A terceira leva fica promovida no default sob esse contrato.

## Fechamento do audit

O binário atual repetiu o perfil com `2254/1882` no decode e terminou com
`exit 0`, `10,65 tok/s`, sem `DEVICE_LOST`, GPUVM ou novo evento amdgpu no
boot corrente. Os gates finais argmax/MoE/GDN passaram `10/0`, `15480/0` e
`44/0`. O experimento Q4 output tiled foi rejeitado por regressão no
microbench (`35,870 ms` legado N=8 contra `107,994`/`236,138 ms` nas duas
variantes tiled); ele continua apenas como A/B opt-in.
