# Audit — validação parcial no par 8700G/8500G — 2026-10-11

**Estado: campanha concluída; resultado parcial, sem qualificação final.** Foram
concluídas 47 execuções: 41 na fila principal, quatro no diagnóstico de REPL e
duas com a entrada corrigida. Todas terminaram com exit 0. Durante uma medição
N1, porém, o kernel registrou uma falha amdgpu de submissão de comandos. O
processo não falhou nem houve ring reset, mas esse A/B fica como indicativo até
ser repetido com o gate corrigido. O hardware medido foi líder 8700G/780M e
worker 8500G/740M. Os números finais devem vir do par homogêneo 8700G/8700G.

## Método e controles

- Mesmo binário TP v14 nos dois ranks, SHA256
  `304029cf8aa2233dac024cf405482818c020023f54d925765a7d76087accd5b2`.
- A campanha usou `/root/ds4-cluster/audit-partial-20261011/ds4`. Depois de
  drenar as filas, o executável ativo do worker foi alinhado a esse hash v14.
  O executável anterior foi preservado em
  `/root/ds4-cluster/ds4.pre-audit-v14-20261011`.
- Vulkan RADV, RDMA RC/RoCE, split 50/50, contexto 2048, Xorg ativo e gate de
  memória habilitado (`DS4_SKIP_MEM_GATE=0`). As filas eram destacadas e
  sequenciais, com drenagem antes de cada label e interrupção em caso de falha.
  O guard desktop usou limite de GTT de 82 GiB e piso de 5.000 MiB disponíveis.
- Modelos finais DeepSeek Q4_K/Q8 attention e Qwen Q8_0; temperatura 0,
  seed 42 e 32 tokens nas comparações normais. O aquecimento foi excluído.
- Cada A/B de desempenho teve quatro execuções por braço em ordem ABBA
  repetida. Os controles foram isolados; as outras otimizações do lote de
  10/10 ficaram ligadas. Os dumps de logprobs foram executados em fila
  separada porque esse modo não imprime as taxas normais de desempenho.
- N1 comparou `DS4_VK_Q8_OUTA_TILE64=0/1`, chunk DS 512. N2 comparou o novo
  rollback `DS4_QWEN_MOE_Q8_T4_GRID_BOUND=0/1`, chunk Qwen 128, com hoist R2
  e cauda QSA ligados. QSA comparou `DS4_QWEN_QSA_TAIL_M=0/1`, chunk 128 e
  bound ligado. O fallback RDMA usou `DS4_QWEN_RDMA_FAST_FRAG=0`, chunk 64.
- Foram preservados stdout, logs dos dois ranks, hash, exit, resets e memória
  por run. As taxas abaixo são medianas e faixas min–max.

Evidências: [fila principal](artifacts/partial-8700g-8500g-20261011/queue.queue),
[diagnóstico REPL](artifacts/partial-8700g-8500g-20261011/queue-repl-diagnostic.queue),
[comparação com entrada aparada](artifacts/partial-8700g-8500g-20261011/queue-clean-prompt.queue),
[ambiente](artifacts/partial-8700g-8500g-20261011/environment.txt),
[resumo das medições](artifacts/partial-8700g-8500g-20261011/summary.json),
[investigação QSA/REPL](artifacts/partial-8700g-8500g-20261011/qsa-repl-investigation.md),
[evento do driver](artifacts/partial-8700g-8500g-20261011/driver-event.md) e
[alinhamento do worker](artifacts/partial-8700g-8500g-20261011/worker-deployment.md).

## Correções do harness

1. A drenagem do worker lia `MemAvailable` em kB, mas comparava o valor com
   um piso em MiB. O script agora converte kB para MiB antes da comparação e
   registra a unidade. O piso efetivo do worker foi 20.000 MiB.
2. A partida remota destacava um AND-list (`cd && comando`), cujo subshell
   mantinha o canal SSH aberto até o timeout de 60 s. O `cd` agora termina
   antes de destacar somente o processo do worker. O atraso ocorreu no
   aquecimento inicial; as medições usaram a partida corrigida.
3. A fila QSA preparada para throughput tinha dumps de logprobs ligados,
   desviando o CLI do caminho que imprime as taxas normais. A fila de
   desempenho foi corrigida e os dumps passaram para uma fila própria.
4. Uma tentativa inicial foi interrompida quando o script foi editado
   enquanto o Bash ainda o lia. A evidência está em `attempt1-harness-edit/`;
   os 28 labels restantes foram bloqueados sem iniciar modelos. A campanha
   válida foi reiniciada com snapshot fixo do harness, sem misturar aquela
   tentativa nos números.
5. Build Vulkan incremental e gates CPU passaram: protocolo TP v14/v13,
   validação dos fragmentos e 296.003 distribuições do bound.
6. Após o evento amdgpu, `scripts/tp-final-run.sh` passou a contar, antes e
   depois de cada run, erros de “Not enough memory for command submission”
   no líder e no worker. O status registra os deltas e o veredito falha se a
   contagem aumentar. Também procura as mensagens nos logs do modelo.
   `bash -n scripts/tp-final-run.sh` passou; essa nova regra ainda não foi
   exercitada por uma campanha posterior.

## Resultados

### N1 — output_a tile64: sinal pequeno com evento do driver

| Métrica | Rollback convertido | Tile64 | Delta |
|---|---:|---:|---:|
| Prefill mediano, 4+4 | 33,45 t/s | 33,71 t/s | +0,78% |
| Prefill sem `n1-on-6`, 4 OFF vs. 3 ON | 33,45 t/s | 33,70 t/s | +0,75% |
| Faixa de prefill | 33,42–33,51 | 33,69–33,84 | — |
| Decode mediano | 6,28 t/s | 6,38 t/s | +1,59% |

Oito execuções terminaram com exit 0; os oito stdout têm MD5
`243927acbfdb74edaae9d6165c2667a8`. Os logs dos dois ranks confirmam o
caminho tile64/rollback em M256, oito grupos, dimensão 4096 e rank 1024. Os
dumps 2+2 têm MD5 `abfab4080fa819db295647758c8f7259`: 32/32 tokens, JSONs
top-20 byte a byte iguais, drift zero e nenhum valor não finito.

O kernel registrou um erro de submissão durante `n1-on-6`. O guard desse run
mediu pico de GTT de 86.390.796.288 bytes (80,48 GiB) e mínimo de
MemAvailable de 8.071 MiB. O run terminou sem ring reset, mas o registro do
kernel não identifica o PID; portanto, não é possível atribuir o evento ao
DS4 ou ao Xorg. O delta de decode também não deve ser atribuído a este kernel,
que atua no prefill. O resultado N1 é indicativo e precisa de repetição com
o gate atualizado.

### N2 — limite da grade T4 Qwen: qualificação parcial concluída

| Métrica | Grade anterior P | Bound B | Delta |
|---|---:|---:|---:|
| Prefill mediano | 20,690 t/s | 21,055 t/s | +1,76% |
| Faixa de prefill | 20,64–20,71 | 20,91–21,11 | — |
| Decode mediano | 6,635 t/s | 6,665 t/s | +0,45% |

Foram quatro runs por braço, com mesmo binário e flags, exceto pelo rollback
da grade. Os dois ranks confirmam M128, 256 experts e P1280: OFF lança 1280
linhas e ON limita a grade a 512. Os oito stdout têm MD5
`9499f30e66e86f11ccc3f73d574032c7`; todos terminaram com exit 0 e sem reset.
Os dumps 2+2 têm MD5 `bff595848489d263c42fe17a2636a55f`: 32/32 tokens,
JSON top-20 idêntico, drift zero e nenhum valor não finito. O bound atua no
prefill; o delta de decode não é atribuído ao kernel.

### QSA — cauda batched M83: qualificação parcial concluída

| Métrica | Cauda token-wise OFF | Cauda batched ON | Delta |
|---|---:|---:|---:|
| Prefill mediano | 20,680 t/s | 21,065 t/s | +1,86% |
| Faixa de prefill | 20,61–20,71 | 21,05–21,11 | — |
| Decode mediano | 6,665 t/s | 6,650 t/s | −0,23% |

Foram quatro runs por braço, chunk físico 128, prompt de 979 tokens e cauda
de 83 tokens. Só `DS4_QWEN_QSA_TAIL_M` variou. Os oito stdout têm MD5
`9499f30e66e86f11ccc3f73d574032c7`; todos terminaram com exit 0 e sem reset.
Nos dumps 2+2, cada braço é byte a byte estável: OFF tem MD5
`a1b673650ed18fcac5268e78aa0500bf` e ON tem
`bff595848489d263c42fe17a2636a55f`. Entre braços, o comparador viu 32/32
tokens, top-8 inicial 8/8, drift selecionado máximo 0,377 e drift top-20
máximo 0,728, sem valores não finitos. O gate atual aceita o drift
selecionado abaixo de 1,5; a comparação não é bit-exata. Este é um novo
resultado de requalificação de Q3, já promovido antes deste lote; não somar
seu ganho ao de N2 nem comparar diretamente taxas de campanhas distintas.

### Continuação REPL e fallback RDMA

O REPL ON/OFF completou três turnos, com 16 tokens gerados por turno,
exit 0 e sem ring reset. Repetições do mesmo braço produziram stdout
byte a byte idêntico: OFF `6e01dc08c6d2f445a110b2d23207c7f6`; ON
`7e609076f94affe2ff6cf5d1e695b418`. Para comparar o primeiro turno com o
mesmo texto, a entrada foi aparada conforme a regra de trim do próprio REPL.
Com o prompt de 916 tokens, os braços coincidem em 14/32 tokens; o top-8
inicial coincide 8/8. A primeira divergência é no token 14, com margem 0,01
e drift selecionado pré-divergência de 0,168. O gate vigente aceita esse
near-tie (margem mínima 0,5 e drift máximo 1,5). As continuações seguintes
recebem históricos diferentes e podem divergir. O lifecycle e o determinismo
por braço passaram; ON/OFF não são bit-exatos em M20. Ver
[investigação e hashes](artifacts/partial-8700g-8500g-20261011/qsa-repl-investigation.md).

O fallback RDMA single-fragment (`DS4_QWEN_RDMA_FAST_FRAG=0`), cap 64,
terminou com sucesso. Os logs T4 mostram M64, P640 e bound B352. A comparação
de trajetória com M128 passou em 32/32 tokens, top-8 8/8 e drift selecionado
e top-20 de 0,000. Isso valida o caminho normal de fallback; não substitui
injeção de pacote RDMA malformado.

## Limites e requalificação

O sinal de N1 é pequeno e inclui uma amostra durante uma falha de submissão
do kernel. Repetir N1 com o veredito corrigido antes de promoção final. N2
mostrou +1,76% de prefill e dumps bit-exatos nesta configuração. QSA M83
mostrou +1,86% sob o contrato near-tie; no REPL M20 a primeira divergência
ocorreu num near-tie de margem 0,01 aceito pelo gate.

O worker 8500G/740M altera compute e equilíbrio entre ranks; estes números
parciais não estimam automaticamente o desempenho do futuro par 8700G/8700G.
Após a troca, repetir os mesmos A/B com split 50/50, flags, prompts, seed e
guard equivalente. Confirmar a ausência de novos erros do kernel e revisar
as taxas finais antes de fixar ganhos. Ainda faltam injeção RDMA malformada
fim a fim e histograma de rotas de todas as camadas.
