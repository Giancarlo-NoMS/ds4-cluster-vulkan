# Handoff — auditoria de desempenho Qwen TP-EP (2026-09-06)

## Resultado executivo

O audit não aplicou otimização de produção. A classificação primária é **C —
serialização por fence/command-buffer Vulkan**. A frequência do gate Qwen (48
gates por token) amplifica esse custo, mas não foi classificada como causa
primária porque a diferença medida aparece no intervalo de gate/submit, não no
payload da rede.

Os cinco A/B limpos não confirmam, nesta sessão, a premissa “RDMA prefill >=
TCP prefill”: o p50 foi 12,94 t/s RDMA contra 13,10 t/s TCP. Confirmam
claramente “RDMA decode <= TCP decode”: 6,78 contra 7,53 t/s. O decode
instrumentado mediu 164,67 ms/token RDMA contra 146,62 ms/token TCP, uma
diferença de 18,05 ms/token. A contabilidade abaixo explica 100% dessa
diferença medida no run instrumentado.

Se outro A/B repetir RDMA melhor no prefill, a explicação já está delimitada:
o prefill usa duas trocas agrupadas (16 e 5 rows), amortizando o custo fixo em
21 tokens; o decode expõe 48 trocas unitárias de 10.240 bytes por token. No
run atual, a troca agrupada de 16 rows teve p50 de 0,7 ms RDMA contra 0,9 ms
TCP no trace do gate, enquanto o gate unitário teve 0,5 ms RDMA contra 0,1 ms
TCP. O router/submit de 16 rows custa aproximadamente 12,9 ms por camada e
domina o prefill; no decode, o componente `exchange` custa 1,219 ms/camada
RDMA contra 0,775 ms TCP. Portanto o primeiro comportamento é amortização e
variação de submit, e o segundo é a serialização repetida do gate; o
microbench de 10 KB mostra que isso não é latência intrínseca do fio RDMA.

Não houve alteração de ownership, quantização, MTP, kernels QSA/GDN, world
size ou protocolo de transporte. A tentativa DeepSeek adicional foi abortada
antes de conectar: o líder encontrou `VK_ERROR_DEVICE_LOST` durante o
map/page-touch de um arena de 58,93 GiB. Ela não é um resultado de desempenho.

## 1. Binários, hashes e comandos exatos

| uso | binário | SHA-256 | observação |
|---|---|---|---|
| controles limpos Qwen | `./ds4` | `32c56845bda7f23ce2892adc1eb070a4d749e3a4ae617b8fc6df769b296a6165` | build anterior à telemetria; cinco runs world1/TCP/RDMA |
| timing/no-network Qwen | `./ds4` local e `/home/giancarlo/ds4/ds4` remoto | `4118bb8d0f848304a82f6414a3835ef63a28eeb613bb7453a96c3fb61eff24e1` | instrumentation-only, sincronizado nos dois nós |
| microbench | `tests/test_tp_rdma_bulk` | `173e930edd29c2f881df5ce4b2449e828bd425163d5d8fb7ddde5a74695e538f` | harness sem compute Vulkan; dados verificados |
| DeepSeek RDMA válido | build histórico | hash não foi gravado no log | resultado anterior preservado em `/tmp/deepseek-enso-p70-c16384-leader.log` |

Os arquivos `audit-qwen-profile2-*` são perfis históricos da mesma árvore,
anteriores ao hash `4118bb8d...`; o hash específico desse processo não foi
capturado. Eles são usados apenas para a decomposição de dispatch/barrier e
estágios, não para substituir os cinco controles limpos identificados acima.

Build usado para a instrumentação:

```sh
make -B vulkan tests/test_tp_rdma_bulk -j2
rsync -a --partial -c ./ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4
```

O binário atual remoto foi conferido com o mesmo hash local. Os logs usados
estão em `/tmp/audit-*` local e, para o worker, foram copiados de
`/tmp/audit-*` no nó 2.

## 2. Hardware e topologia

- Dois nós idênticos: AMD Ryzen 7 8700G, 8 cores/16 threads, uma NUMA.
- GPU: AMD Radeon 780M integrada, RADV; o mesmo dispositivo aparece nos logs
  Qwen e DeepSeek.
- Memória: líder 96 GiB físicos (91 GiB reportados pelo sistema); worker 48
  GiB (46 GiB reportados).
- IPs da rede dedicada: líder `10.10.10.1`, worker `10.10.10.2`, MTU 9000.
- RoCE: `rocep1s0f0`, GID index 4, estado `PORT_ACTIVE`, MTU IB 4096.
- Control-plane TCP: porta `50052`; payload RDMA estrito nos A/B RDMA.
- World size: 2; Qwen 50/50 experts nos controles; nenhum terceiro rank.
- Modelo Qwen em ambos os nós: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.
- Prompt exato: `Explique brevemente o sistema ENSO, El Niño, La Niña e neutralidade.`
- Contexto 32768, seed 42, grouped TP-EP padrão, cinco execuções por modo,
  `-n32` nos controles limpos.

## 3. Controles limpos de cinco execuções

Logs: `audit-qwen-world1-run{1..5}.log`,
`audit-qwen-tcp-leader-run{1..5}.log` e
`audit-qwen-rdma-leader-run{1..5}.log` (workers correspondentes no nó 2).
Todos terminaram com `generation stop`, `ok=1`, digest/guards presentes e sem
fallback de CPU. A palavra “fallback” que aparece em algumas linhas é apenas
o nome de uma alternativa de kernel; o transporte efetivo está explícito como
`transport=tcp` ou `transport=rdma`.

| modo | prefill t/s (min–p50–max) | decode t/s (min–p50–max) |
|---|---:|---:|
| world1 | 11,04–11,09–15,67 | 9,81–9,91–10,78 |
| Qwen TCP 50/50 | 12,96–13,10–13,21 | 7,42–7,53–7,64 |
| Qwen RDMA 50/50 | 12,60–12,94–13,15 | 6,52–6,78–6,85 |

O world1 tem variação de clock/primeiro-touch no prefill; por isso a conclusão
do prefill usa também o trace por gate e o profile de estágios, não só t/s.

## 4. Tamanho exato das mensagens roteadas

Qwen tem `n_embd=2560` e o partial routed é F32: `2560 * 4 = 10240` bytes
por row.

| caminho | rows | payload | gates no prompt/decoding | chunks RDMA |
|---|---:|---:|---:|---:|
| prefill agrupado 1 | 16 | 163840 B | 48 (uma por camada) | 10 payload chunks de 16 KiB; a primeira janela observada teve `nwr=16` incluindo a janela de receive |
| prefill agrupado 2 | 5 | 51200 B | 48 | 4 chunks de 16 KiB |
| decode | 1 | 10240 B | 48 por token | 1 chunk |

TCP usa o mesmo vetor e ponteiro host-visible em uma troca stream; RDMA do
modelo registra `direct=0`, portanto passa pelo staging slab. O microbench
isolado usa `direct=1` e é deliberadamente apenas transporte.

Para esses três tamanhos, o TCP faz uma mensagem lógica de payload por gate
(cada uma abaixo do `DS4_TP_BIG_CHUNK` de 2 MiB), além do handshake/header. O
RDMA faz 10/4/1 work requests de payload por gate, além do header e do status
do gate. Assim “48 mensagens” no decode significa 48 gates lógicos, não 48
bytes agregados em uma única troca.

## 5. Desenho da instrumentação por gate

Foram adicionados somente contadores/relógios condicionados por ambiente:

- `DS4_QWEN_TP_EP_TRACE=1`: no batch registra
  `router_submit`, `router_read`, `host_route`, `selected_record`,
  `exchange_call` e `total`; no caminho unitário registra `router`,
  `host_route`, `expert`, `exchange` e `total` por camada.
- `DS4_TP_GATE_TRACE=1`: registra rows, bytes, seq, arrival wait, duração do
  gate e `rdma round/sync`.
- `DS4_TP_RDMA_RC=1`: mantém RDMA estrito e expõe o estado verbs.
- `DS4_VK_TS=1` e `DS4_VK_COUNT_DISPATCHES=1`: timestamps e dispatch/barrier
  por command buffer; os contadores acumulados foram corrigidos para não
  sofrer underflow quando uma fase atravessa vários buffers.
- `DS4_TP_AUDIT_NO_NETWORK=1`: diagnóstico explícito que zera o partial peer e
  pula a troca. Imprime `INVALID correctness diagnostic`; nunca é padrão.

As guards de sessão/epoch/op, o route digest e a proibição de fallback CPU
permaneceram no caminho de produção.

O timing de batch por tamanho de exchange foi (média de 48 camadas, incluindo
o primeiro gate):

| rows | transport | router submit | router read | host route | selected | exchange | total (ms/camada) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | RDMA | 12,941 | 0,009 | 0,326 | 0,028 | 12,031 | 25,335 |
| 16 | TCP | 12,897 | 0,129 | 0,333 | 0,026 | 12,976 | 26,362 |
| 5 | RDMA | 4,306 | 0,005 | 0,106 | 0,016 | 2,673 | 7,105 |
| 5 | TCP | 4,311 | 0,037 | 0,105 | 0,014 | 2,263 | 6,730 |

## 6. Decomposição das 48 camadas Qwen

Cada camada Qwen executa um único gate FFN TP-EP. São 48 gates por token:

- 36 camadas GDN e 12 camadas QSA.
- Prompt do ENSO tem 21 tokens no log: o grouped cap automático escolhe
  `16 + 5` rows, logo 96 gates no prefill.
- No A/B `-n4`, há 144 gates unitários observados (três avaliações de decode),
  mais os 96 gates agrupados.
- O profile confirma `batch_moe count=48`; não existe batching entre camadas.

## 7. Histograma de imbalance entre ranks

A tabela é do A/B instrumentado atual (`n4b`, 48 gates por linha).
`arrival_wait` é o tempo antes do gate; `exchange` é a duração observada pelo
rank.

| rows | rank | arrival wait médio / p50 / p95 (ms) | exchange médio / p50 / p95 (ms), sem remover outlier |
|---:|---|---:|---:|
| 16 | RDMA líder | 3,079 / 2,900 / 3,700 | 8,688 / 0,700 / 2,300 (máx. 368,7) |
| 16 | RDMA worker | 3,458 / 3,300 / 4,000 | 0,983 / 0,700 / 2,500 |
| 16 | TCP líder | 3,017 / 2,900 / 3,400 | 9,715 / 0,900 / 2,500 (máx. 412,5) |
| 16 | TCP worker | 3,467 / 3,300 / 4,100 | 1,163 / 1,000 / 2,000 |
| 1 | RDMA líder | 0,321 / 0,300 / 0,400 | 0,760 / 0,500 / 1,100 |
| 1 | RDMA worker | 0,317 / 0,300 / 0,400 | 0,550 / 0,500 / 0,800 |
| 1 | TCP líder | 0,322 / 0,300 / 0,400 | 0,341 / 0,100 / 0,700 |
| 1 | TCP worker | 0,314 / 0,300 / 0,400 | 0,194 / 0,100 / 0,500 |

Os outliers de 368,7/412,5 ms são o primeiro gate de startup/primeiro-touch;
o worker não apresenta o mesmo outlier. Os histogramas de `arrival_wait` são
praticamente iguais entre transports. A categoria D (imbalance de rank) não
explica a regressão.

## 8. Microbench de payload exato

Harness: `tests/test_tp_rdma_bulk`, zero compute Vulkan, checks de dados em
ambas as direções, `DS4_TP_TEST_BYTES=163840`, 32 mensagens.

| payload | transport | p50 rank 0/1 | p95 rank 0/1 | média rank 0/1 |
|---:|---|---:|---:|---:|
| 163840 B (16 rows) | TCP | 0,049 / 0,048 ms | 0,080 / 0,078 ms | 0,057 / 0,057 ms |
| 163840 B (16 rows) | RDMA | 0,069 / 0,069 ms | 0,085 / 0,091 ms | 0,071 / 0,071 ms |

Esse resultado isolado favorece TCP no payload agrupado. Ele não contém a
rota, expert compute, fence ou staging do modelo.

## 9. Microbench sequencial de 48 mensagens

Harness com `DS4_TP_TEST_SEQUENTIAL=1`: 48 mensagens de 10240 B, equivalente
ao decode Qwen de um token.

| transport | p50 rank 0/1 | p95 rank 0/1 | média rank 0/1 |
|---|---:|---:|---:|
| TCP | 0,024 / 0,023 ms | 0,033 / 0,030 ms | 0,027 / 0,027 ms |
| RDMA | 0,014 / 0,014 ms | 0,016 / 0,016 ms | 0,016 / 0,016 ms |

RDMA é mais rápido no fio para o formato unitário, mas o modelo RDMA é mais
lento. Isso elimina A (latência de rede de pequena mensagem) como explicação
primária: o custo aparece somente quando a troca é acoplada ao command buffer
Qwen e ao staging `direct=0`.

## 10. Resultado do gate zero-compute

Os dois microbenchmarks terminaram `ALL OK` e validaram todos os bytes. Como
eles não executam router, experts, KV ou merge Vulkan, são **INVALID FOR
CORRECTNESS** de inferência. O modo `DS4_TP_AUDIT_NO_NETWORK=1` também é
explicitamente inválido e nunca deve ser exportado em produção.

## 11. World2 sem rede

Run atual, hash `4118bb8d...`, Qwen RDMA, 50/50, c32768, prompt ENSO, `-n1`:

```sh
DS4_QWEN_TP_EP_BATCH=1 DS4_QWEN_TP_EP_TRACE=1 \
DS4_TP_AUDIT_NO_NETWORK=1 ./ds4 ... --transport rdma ... -n 1
```

Resultado do líder: prefill **13,86 t/s**, generation **1230,48 t/s** (um
token); o log imprime a advertência de diagnóstico inválido. O timing por
camada foi:

| rows | router submit | host route | selected | exchange/total |
|---:|---:|---:|---:|---:|
| 16 | 12,961 ms | 0,333 ms | 0,031 ms | 3,109 / 16,443 ms |
| 5 | 4,262 ms | 0,105 ms | 0,012 ms | 1,314 / 5,695 ms |

No run normal correspondente, o A/B instrumentado marcou 25,335 ms (RDMA)
e 26,362 ms (TCP) para a camada de 16 rows, e 7,105/6,730 ms para 5 rows.
Incluindo o primeiro gate, a diferença de 16 rows é 8,9 ms/camada porque o
startup outlier está presente; removendo a camada 0, a diferença medida é
1,23 ms (RDMA) e 1,34 ms (TCP). Para 5 rows, as diferenças são 1,41/1,04 ms.
O modo sem rede não preserva a saída correta.

## 12. Auditoria Vulkan de sincronização e command buffers

Profile Qwen (`audit-qwen-profile2-*`) com timestamp e contadores:

| fase | wall RDMA | wall TCP | dispatches | barriers |
|---|---:|---:|---:|---:|
| batch pos 0, 16 rows | 1291,75 ms | 1272,47 ms | 6693 | 5781 |
| `batch_moe` pos 0 | 1253,78 ms | 1234,52 ms | 768 | 672 |
| batch pos 16, 5 rows | 337,89 ms | 335,36 ms | 3525 | 3009 |
| `batch_moe` pos 16 | 329,79 ms | 327,45 ms | 768 | 672 |
| token pos 23 | 164,67 ms | 146,62 ms | 2325 | 1953 |

O `batch_moe` ocupa 97,1–97,6% do prefill. No token, o `moe` ocupa 90,04
ms RDMA contra 74,63 ms TCP; GDN/QSA/HC permanecem próximos. O timing novo
do caminho unitário, multiplicado por 48 camadas, foi:

| fase por camada | RDMA | TCP | 48× RDMA | 48× TCP |
|---|---:|---:|---:|---:|
| router | 0,152 ms | 0,155 ms | 7,30 ms | 7,44 ms |
| host route | 0,023 ms | 0,022 ms | 1,10 ms | 1,06 ms |
| expert | 0,022 ms | 0,022 ms | 1,06 ms | 1,06 ms |
| exchange | 1,219 ms | 0,775 ms | 58,51 ms | 37,20 ms |
| soma da função instrumentada | 1,416 ms | 0,974 ms | 67,97 ms | 46,75 ms |

O profile do token inclui ainda 96,70 ms RDMA/99,87 ms TCP de atenção, PLE,
output e demais fases. A diferença não vem de compute de expert local nem de
QSA/GDN; está concentrada no intervalo de exchange/submit.

## 13. Dataflow Qwen RDMA

1. O router Qwen envia logits para o GPU e faz readback/seleção host no batch.
2. O host faz top-k, remap de expert local, weights e route digest.
3. A cadeia selecionada é gravada no command buffer local.
4. `big_gate` fecha/submete o produtor, copia para o slab RDMA (`direct=0`),
   posta chunks de 16 KiB e espera a timeline do peer.
5. O partial recebido é somado por um novo command buffer; o loop continua na
   camada seguinte.

No decode, a etapa 4 acontece uma vez em cada uma das 48 camadas. O trace de
staging atual mediu, para rows=1, cerca de 0,001 ms de send e 0,001 ms de
receive por gate no líder/worker; isso totaliza aproximadamente 0,10 ms/token,
insuficiente para os 18,05 ms/token de diferença.

## 14. Dataflow Qwen TCP

O router/seleção/cadeia é igual. O gate usa o vetor host-visible diretamente
no fallback TCP, sem cópia RDMA; o control-plane/guards/digest permanecem
iguais. O TCP não mostra o `fast-status` RDMA, mas a sincronização adicional
registrada no protocolo foi `0,000 ms` nos gates RDMA bem-sucedidos. O custo
observado do TCP é, portanto, o command-buffer/merge comum mais o fallback
stream; não há fallback CPU silencioso.

## 15. Telemetria DeepSeek

Controle válido anterior: `/tmp/deepseek-enso-p70-c16384-leader.log`, RDMA,
`tp-expert-percent=70`, c16384, seed42, temperatura 0, prompt ENSO, `-n32`.
O usuário confirmou a execução integral e o worker confirmou os gates.

- Arena líder: 58,93 GiB; modelo 80,76 GiB; 70/30.
- 43 camadas (layers 0–42); 43 gates grandes de prefill com 327680 B.
- 2666 `row gate` RDMA e 2709 eventos de trace contando os 43 gates grandes.
- `row gate` teve média RDMA round 0,01229 ms e `sync=0,000 ms`.
- O primeiro gate grande teve exchange 21,6 ms; os seguintes ficaram em
  aproximadamente 0,3–0,8 ms.
- Resultado: prefill **11,36 t/s**, generation **11,20 t/s** (89,29 ms/token).
- Não houve digest divergence, NaN, desync ou fallback CPU nesse run.

Uma repetição DeepSeek com o hash atual e `DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1`
não é amostra válida: o líder falhou ainda no page-touch do arena com
`VK_ERROR_DEVICE_LOST`, e o worker apenas recebeu `Connection refused`. O
kernel registrou `amdgpu: Not enough memory for command submission`; o run foi
parado e não será usado para inferir desempenho. No mesmo intervalo o kernel
também registrou `BTRFS csum failed` em `nvme0n1p2` (163 corrupções), portanto
qualquer repetição do DeepSeek requer primeiro recuperar/verificar o estado do
driver e do armazenamento.

## 16. Qwen versus DeepSeek

| propriedade do caminho | Qwen TP-EP | DeepSeek TP-EP |
|---|---|---|
| dimensão roteada | 2560 F32 = 10 KiB/token | gate grande observado 320 KiB no prefill |
| gates por token | 48, um FFN por camada | row-gate path do controle histórico |
| seleção | router batch com readback/host top-k/remap/digest | caminho existente, sem a ponte Qwen batch |
| staging RDMA | `direct=0`, medido por gate | não foi medido no run histórico |
| sincronização | timeline/merge a cada camada; 2325 dispatches/1953 barriers no token | row-gate `sync=0,000 ms` no controle |
| desempenho observado | 7,53 TCP / 6,78 RDMA t/s | 11,20 RDMA t/s |

A diferença arquitetural crítica é a ponte Qwen que retorna ao host para
router/remap e depois serializa um big gate em todas as 48 camadas. O DeepSeek
é o controle saudável: seu trace não apresenta o mesmo custo unitário Qwen.

## 17. Contabilidade em ms/token

A tabela é para o token pos=23 do profile Qwen e usa somente números medidos.
`transport payload` é o limite inferior do microbench direto de 48 mensagens
(p50 × 48); não é confundido com todo o gate do modelo. `fence residual` é o
gate trace observado menos esse limite e o staging. `resume/cmd buffer` é o
`exchange` da função Qwen menos o gate trace. Assim as parcelas são aditivas.

| componente | Qwen TCP | Qwen RDMA | DeepSeek RDMA |
|---|---:|---:|---:|
| useful expert + router/route (fase medida) | 9,56 | 9,46 | não medido |
| peer imbalance wait | 0,00 | 0,00 | não medido |
| GPU fence/gate residual | 15,22 | 35,70 | não medido |
| staging copies | 0,00 | 0,10 | não medido |
| transport payload (limite inferior) | 1,15 | 0,67 | não medido |
| protocol/status | 0,00 | 0,00 | 0,00 no row-gate histórico |
| merge | 0,00 (incluído no residual) | 0,00 (incluído no residual) | não medido |
| resume/cmd buffer | 20,83 | 22,04 | não medido |
| other (atenção/PLE/output/estágios não-MoE) | 99,87 | 96,70 | não medido |
| distributed overhead vs world1 p50 (referência) | 45,71 | 63,76 | não comparável |
| **total explicado** | **146,63** | **164,67** | — |
| **total observado** | **146,62** | **164,67** | **89,29** |

Qwen RDMA − TCP = **18,05 ms/token**. A soma das diferenças das parcelas é
18,04 ms/token (arredondamento): residual de fence +20,48, resume +1,21,
staging +0,10, payload −0,48, fase local −0,10 e demais estágios −3,17.
O total explicado é 100% do total observado (resíduo máximo 0,01 ms). O
DeepSeek é referência de throughput e gate, não uma decomposição incompleta
disfarçada de medição.

## 18. Classificação da perda

**Categoria primária: C — Vulkan fence/command-buffer serialization.**

Evidências medidas:

- router+host route+expert somam 9,46/9,56 ms por token e não pioram no RDMA;
- staging RDMA mede 0,10 ms/token;
- o fio direto de 10 KiB favorece RDMA (0,014 contra 0,024 ms p50);
- o gate trace de decode soma 36,47 ms/token RDMA contra 16,37 ms TCP;
- a função `exchange` soma 58,51 contra 37,20 ms/token;
- Qwen repete esse ponto serial 48 vezes/token.

A categoria G (granularidade de gate) é o multiplicador estrutural de C, não a
classificação primária. A, B, D, E e F não atingem a magnitude medida; H não é
necessária porque a diferença está concentrada no exchange/fence.

## 19. Otimização isolada

**Nenhuma otimização foi implementada.** O audit somente adicionou telemetria
condicionada e o modo inválido de zero-rede. Não houve mudança de ownership,
cache, MTP, quantização, kernels, world size, protocolo ou execução
especulativa. Assim não existe A/B pós-mudança a reportar.

## 20. Correção e segurança dos resultados

Os A/B de produção mantiveram route digest, guards de session/epoch/op,
partial merge exato, sem fallback CPU, sem NaN e sem desync. O worker e o
líder finalizaram os controles limpos com saída greedy determinística para a
mesma seed. Os microbenchmarks e `DS4_TP_AUDIT_NO_NETWORK=1` são marcados
explicitamente como inválidos para correção e nunca podem virar default.

O driver local ficou em estado `VK_ERROR_DEVICE_LOST` no ensaio DeepSeek
abortado; não há processo `ds4` ativo local ou remoto ao fechar este handoff.

## 21. Única próxima recomendação

Após reset/reboot do driver Vulkan, repetir somente o A/B de decode Qwen com o
profile de estágios desligado e o trace unitário ativo, para confirmar o
residual de fence/submit de 20,48 ms/token antes de qualquer alteração de
produção.
