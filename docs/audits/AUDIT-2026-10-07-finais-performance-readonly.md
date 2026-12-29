# Performance dos finais TP/EP — auditoria read-only

Data: 2026-10-07. DeepSeek V4 Flash 0731 **Q4_K** e Qwen3.8 Flash Next
**Q8_0 + PLE ativo**, EP, RDMA, **50/50 fixo**. Líder 8700G/96 GB/DDR5-8000;
worker provisório 8500G/96 GB/DDR5-7200. Nenhuma alteração de implementação,
build, pesos, split, clocks, serviço ou configuração persistente.

**Conclusão:** priorizar o MoE Q4 M=1 e o reuso de experts Q8 em batch.
Dense/shared do DeepSeek continuam próximos da banda prática do 8700G;
o Q4 batch já tem rowlists/T4/DP4. Compute GDN/QSA replicado é uma campanha
separada, com teto relevante e risco TP maior. As filas fecharam **21 OK/4 FAIL**
em 25 labels (principal 19/4, complemento 2/0): três divergências de digest
Qwen e um timeout no diagnóstico síncrono.
Não há implementação nem ganho E2E de candidato demonstrado nesta etapa.

## 1. Método, referência e limites

Fontes: `docs/AGENT.md`, handoff de 2026-10-07 etapas 4/5, inventário dos
GGUFs finais de 2026-10-06 e auditorias anteriores de DeepSeek/Qwen. Novos
artefatos em [final-performance-20261007](artifacts/final-performance-20261007/).
O binário é `f2198e9540fe39c53081fa0ca8b2ca2fed4fe6dcfd814865cfeef9ba691ec749`
nos dois ranks. Os hashes de fonte/binário antes e depois documentam o
caráter read-only; só relatórios, filas e artefatos de diagnóstico são novos.

Todas as inferências passaram pela fila sequencial destacada e admissão real,
com Xorg vivo, guards 82 GiB/5000 MiB, contexto 2048, drenagem local/remota.
Prompt chat longo existente, greedy/nothink, 16 tokens gerados. DeepSeek:
1035 tokens, chunks **512 + 512 + 11**; Qwen: 979 tokens, chunks físicos
**64 × 15 + 19** (workspace limitado a 64). Há **15 avaliações de decode**:
o primeiro token gerado vem do prefill. A CLI divide a janela de geração
por **16 emitidos**, embora haja 15 avaliações; portanto `1000/TPS` é
latência amortizada/emitido. Para fechar kernel + espera por avaliação,
este relatório usa **wall_decode_eval = (16/15) × 1000/TPS**. A discrepância
de 6,67% não é tempo desaparecido nem ganho de kernel. O parâmetro CLI `prefill_chunk=512`
não torna o batch físico do Qwen igual a 512.

Complemento Qwen no prompt de código já qualificado:39 tokens de prefill
e 16 emitidos (15 avaliações), mesmo caminho final assíncrono/split 50/50.
Controle e markers GPU+PLE reader2 passaram 2/2 com stdout igual. Capturou
14 avaliações completas de gates GPU e 15 chamadas do reader; descarta-se
o tail de 3/4 gates do último token não flushado. Não extrapolar sua QSA
de contexto curto para a QSA do prompt longo.

Tempos TS somam a coluna **total_ms**, nunca a média por dispatch. Qwen
coarse `scope=child` sobrepõe `scope=top`: não somar ambos. No prefill,
`batch_moe` coarse atravessa submissões, router host e gates: inclui GPU
ociosa à espera do peer. Tempos CQ/header contêm espera por compute do peer;
dividir payload pelo intervalo inteiro não mede bandwidth da rede.

**Limitação descoberta no TS assíncrono do Qwen:** `ds4_gpu_begin_commands`
reinicia geração/índices dos pares em cada CB; `ds4_vk_ts_accumulate` ignora
records cuja geração foi sobrescrita antes do drain. O fast gate permite
isso no corpo selected de prefill e nos primeiros 47 layers de decode.
`qw-ts` captura router/dense/HC de prefill, mas perde selected; em decode
retém essencialmente o último layer e o head. Não usar seus totais como
tempo integral. `qw-coarse` conserva os intervalos completos do caminho final; o CSV com
GPU markers separa espera exposta. `qw-ts-sync` (rollback existente do
transporte) **não recuperou** os records perdidos: o merge continua
assíncrono. `qw-ts-merge-sync` usa o rollback existente do merge apenas
como diagnóstico dos mesmos kernels: completou 10 chunks M64 e abortou
por timeout no gate 497. Retém up/down (480 chamadas de cada/rank), mas
perde o primeiro kernel do produtor, gate projection. Descartaram-se
todos os frames do chunk incompleto. Qualquer retenção incompleta é
explicitada; não reescalonar cegamente histogramas parciais. O E2E de
rollback não é o baseline final nem evidência de otimização.

TS por dispatch serializa o trabalho (`ALL_COMMANDS`) e pode alterar overlap.
Baselines sem profiling e coarse/gates de baixa perturbação são a autoridade
para E2E. Diferenças entre runs de cache, temperatura e instrumentação não
são ganhos. ISA e recursos são os compilados pelo RADV desta máquina, não
um palpite a partir do GLSL. Occupancy reportada pelo compilador é um teto,
não occupancy ativa medida; não há contadores de tráfego DRAM ou stalls.

**COMMON** significa mecanismo válido também com dois 8700G/DDR5-8000.
**TEMP-HW-IMBALANCE** marca compute/espera dependentes do par provisório.
Não extrapolar 1,5 t/s do DeepSeek para o par definitivo, nem interpretar
as diferenças do worker como regressão do código. Kernels no líder são a
referência primária; E2E do par confirma a direção e o teto de Amdahl atual.
Predições para o par homogêneo são estimativas, nunca medições.
O rótulo do desbalanceamento observado não isola CU/cache/clock/contensão
como causas individuais; não explica por si só todos os fatores de slowdown.

## 2. Convenções de bytes e teto

DDR5-8000, dois canais de 64 bits: teto nominal **128 GB/s**; DDR5-7200:
115,2 GB/s. GB usa 10^9, GiB usa 2^30. Bandwidth de pesos = bytes lógicos
necessários ao operador / tempo de kernel. Cache, reloads, metadata,
ativações e stores tornam isso diferente do tráfego DRAM real.

Q4_K tem 144 B/256 elementos; cada projeção de um expert DeepSeek
4096×2048 ou 2048×4096 ocupa **4.718.592 B**. Pair lê duas projeções;
down lê uma. Decode: bytes exatos requerem contar experts owned realmente
selecionados; 50/50 de armazenamento não garante 3 slots por token/rank.
Batch T4: usar `sum_e ceil(count_e/4)` para leituras lógicas de pesos por
tile; não usar o limite superior do grid nem assumir tiles cheios. Esses
bytes podem ser atendidos por cache entre tiles consecutivos do mesmo
expert. O mínimo de DRAM frio é a soma dos **weights distintos por chunk**;
a roofline física de batch usa esse mínimo, e apresenta bytes/tile apenas
como bandwidth lógica. Sem contadores não se decide quanto reuso o cache
já forneceu. O roofline não obriga reler DRAM por tile.

Q8_0 tem 34 B/32 elementos. Cada projeção Qwen 2560×640 ou 640×2560:
**1.740.800 B**. Nominal de cinco slots owned/camada/rank: cada gate/up/down
48×5×1.740.800 = **417.792.000 B/token**, conjunto **1.253.376.000 B/token**.
Este é um normalizador nominal, não contagem exata de rotas ou medição de
DRAM. Reuso de cache entre tokens também não é garantido.

Roofline de memória: `t_min = bytes/BW`; teto de economia de um hotspot
`Δ_max = t_atual − t_min`, usando bytes do mesmo contrato. Teto absoluto
de Amdahl para removê-lo: `speedup = wall/(wall − t_hotspot_critico)`.
Não somar economias de campanhas que atacam o mesmo tempo, nem aplicar
frações do líder ao wall do worker. Para o par homogêneo, informar economia
em ms no líder e uma faixa E2E condicionada à remoção da espera provisória.

Não há roofline de compute numérica validada para os shaders neste ensaio:
clocks e mistura de DP4/FP32/FP64, loads e occupancy variam. ISA demonstra
o mecanismo; DDR + stream/dense existentes oferecem o teto verificável de
memória. Um kernel com baixa bandwidth lógica não é automaticamente
memory-bound.

## 3. DeepSeek: leitura estrutural

### M=1 Q4_K

O caminho final ainda usa pair/sum6 **Q4_K × F32**, com Wave32, dois waves
por workgroup e quatro linhas por wave. Pair `(256,1,6)` e sum6 `(512,1)`:
ownership descarta slots remotos, preservando ordem de soma/route weight.
O loop avança por 32 valores, redecodifica escala/min/FP16 do mesmo bloco
256 oito vezes, carrega nibbles por byte e acumula em FP32. Esse caminho
foi escrito como implementação correta para batches pequenos do support
model; não herdou automaticamente as otimizações IQ2/Q2.

Mecanismo plausível: quantizar x/mid com o Q8_K canônico já existente,
percorrer blocos 256 com escala/min uma vez, loads de palavras e DP4,
geometry NR/Wave32 que mantenha ocupação. Para M=1 não há reuso entre
tokens: remover decode redundante de metadata e melhorar issue/geometry
é mais útil que rowlists. Não dequantizar os 145 GiB de experts em F16
residentes: ultrapassaria o envelope de memória e aumentaria bytes.

Risco: Q4×Q8_K troca o contrato F32 de decode; não será bit-exato a ele.
Exigir oráculo canônico, tie handling do quantizador, clamp/SwiGLU e route
weight uma vez, ownership, soma em ordem e trajetória/logits no par. A
qualificação de prefill Q8_K não qualifica automaticamente decode.

### Batch Q4_K

Já há gather/rowlists, tile-build T4, pair Q4_K×Q8_K com DP4, quantização
exata de x/mid e down T4 seguido de combine por slot. A proposta não pode
ser apenas “usar grouped/DP4”: isso já é produção. Oportunidades restantes
são pack de **metadata** e fatoração inteira de escala, além de geometry
NR/tile guiada pela ISA e preenchimento real dos tiles. Os nibbles dos
weights já são carregados em u32 e reutilizados entre os quatro tokens;
os words Q8_K de ativação também já são reutilizados entre as linhas NR8.
Não propor introduzir novamente esses mecanismos.

T8 só pode reduzir leituras se os histogramas mostrarem ocupação útil e
VGPR/occupancy permitirem. LDS de weights, coopmat e pair maior não são
wins presumidos: o histórico IQ2 já rejeitou staging em LDS e fusões por
pressão de registros. Reusar sua infraestrutura é COMMON; transportar
seus percentuais de ganho para Q4 não é evidência.

### Dense, HC, atenção e indexer herdados

O inventário final preserva os tipos/shapes das famílias não-expert do
DeepSeek anterior: Q8 dense/shared/head, F16 HC/compressor/indexer.
Os timestamps confirmam matvec/kslice/groups Wave32, shared lane-split + down K-slice, RMS wide, F16 wide,
flash multi-head + reduce no decode e coopmat Q8 + atenção coopmat no
prefill. Só o tail M=11 cai em atenção dense replicada. O teto de reabrir
essas campanhas deve ser calculado com seus novos tempos, não com o
percentual que ocupavam no modelo IQ2/Q2.

A coleta desktop **não exercita top-512 do indexer DeepSeek M=1**: a janela
tem aproximadamente 259 comprimidos ratio-4, abaixo do limiar 512. Não há
claim de ótima global em contextos longos. O despacho direto de selected
IDs e a redução MH continuam válidos por código/pesos, mas o regime
indexed longo pede profiling separado dentro do envelope autorizado.

## 4. Qwen: leitura estrutural

### Experts Q8_0 selected

O shader real é `vk_matvec_q8_0_f32_selected`, gate e up separados, SwiGLU,
down e weighted reduce. Uma Wave32 por linha, 4 waves/WG; grid gate/up
`(160,M×10,1)`, down `(640,M×10,1)`. Seleção de experts por BDA, slots
remotos sentinel retornam. K=2560 possui 80 blocos Q8; K=640 possui 20:
no down só **20/32 lanes** têm um bloco útil. Cada lane decodifica 32
bytes quantizados e acumula F32. Nenhum reuso explícito entre tokens do
mesmo expert no batch. Shared já faz gate+up+SwiGLU fundidos e kslice down
com **split 50/50**: não propor refazer esse trabalho.

Mecanismo prioritário de batch: gather expert-major/rowlists + tile de
tokens, manter o weight/dequant para várias ativações, partial por slot e
combine na mesma ordem. Pair+SwiGLU pode compartilhar a carga de x e
eliminar materializações; não reduz os bytes dos dois weights. Tiled down
deve preencher lanes/blocos e reusar a matriz entre tokens. Escolher NR/T
pela ISA e pelas rotas; agrupar sem concentração de rotas não dá ganho.

M=1 é outra campanha: melhorar o aproveitamento K=640 e loads, mas seu
teto no líder é a bandwidth já atingida. DP4 com ativações quantizadas
introduz contrato numérico novo; **640 não é múltiplo de 256**, portanto
não reutilizar cegamente Q8_K floor(K/256) e perder 128 elementos.
Geometry/load mantendo F32 tem menor risco que uma nova quantização.

### Compute replicado

GDN/QSA heads permanecem replicados. Os dois ranks calculam QKV, controle,
recorrência/estado, QSA attention e projeções output completos. Shared e
vocab já estão partidos. Candidato COMMON: particionar **o caminho inteiro
por heads**, com estados locais e output K-slice, e um ATTENTION gate antes
do HC. Partir só `ssm_out` deixa o compute anterior duplicado e adiciona
um gate: não é a campanha proposta.

Esse novo gate tem custo exposto e risco de ordenação, ownership de estado,
rollback e reduções; o teto é metade do compute elegível menos comunicação.
GDN tem 36 camadas, QSA 12. HC continua replicado por depender do resultado
reduzido; eliminar sua replicação exige mais gates e não tem ganho provado.

### PLE Q8 ativo

16 linhas de 160 dimensões por token, **170 B/linha**, 2720 B lógicos/token.
Staging desquantizado F32 = 10240 B/token. Estatísticas existentes confirmam
pread de cada linha e ausência de tabela residente. Lookup/hash é muito
menor que staging/I/O; não confundir `address_write_us` do profiler host
(que inclui preparação/leitura) com DMA puro.

Pool persistente, agrupamento de fadvise e sidecar já são opções existentes,
não implementações novas. Esta auditoria só mede o caminho final. Não foi
criado sidecar de 50,66 GiB, aquecido o arquivo inteiro ou mudado o storage.
Mount compress=zstd permite amplificação de pequenas leituras; só a opção
de mount não demonstra que cada extent deste arquivo está comprimido.
Cache bounded exige hit rate de linhas/páginas: sem essa evidência, não
prometer ganho nem recomendar residência integral.

## 5. Materializações, dispatch e memória

DeepSeek M512: mid global 24 MiB, slots down globais 48 MiB; down escreve
partials e combine lê na ordem dos 6 slots. Stores de gate/up de diagnóstico
estão desligados no T4 normal. A memória de weights domina o tráfego.
Qwen M64: gate/up 3,2768 MB juntos, mid 1,6384 MB, slots down 6,5536 MB;
incluem slots remotos zerados. Essa materialização custa menos que ler
dezenas de GB de weights por chunk. Fusion só entra se reduzir o custo
integral, conservar a ordem numérica e não derrubar occupancy.

Qwen decode tem 2217 dispatches/1845 barriers por token no profiler host;
prefill M64 tem 2133/1773. Contar dispatches não mede o tempo economizável:
os scopes host de gravação têm cerca de milissegundos, enquanto os gates
aguardam GPU/peer. Não propor “reduzir launch overhead” com teto igual ao
wall dos gates. Não atribuir todas as lacunas entre submits ao driver.

Placement com economia verificável: DeepSeek mapeia o head Q8 completo,
embora cada rank calcule metade: liberar **0,262 GiB/rank** de metade
inutilizada. Qwen mapeia shared completo, apesar do compute split: liberar
**0,1167 GiB/rank**; head Qwen já foi partido no placement. Token embedding
completo é usado para lookup nos dois ranks, não duplicação inútil.
Dense/HC/GDN replicados não são bytes inúteis enquanto ambos os ranks
os calculam. PLE mmap de 50,66 GiB não significa 50,66 GiB de GTT residente.

O objetivo dessas economias pequenas é folga de arena/admissão. Sem pressão
ou paging medidos no timed interval, seu ganho direto E2E é **0 comprovado**.
Não confundir range reservado/headroom com bytes físicos residentes.

## 6. Ressalva de qualificação TP observada

`qw-base-r2` abortou no prefill, layer index 1 (reportado layer 2), seq146,
M64. Ambos os ranks rc1; nenhum ring reset. Todos os campos de framing
(session/epoch/op/proposal/layer/seq) coincidem, mas os digests de rota são
`10634798511719292488` e `11985429193045039620`. O hash incorpora IDs e
bits dos pesos: **isso não prova IDs diferentes**, pode ser drift dos
pesos ou estado/ordenação. O guard detectou a diferença e abortou.

O handoff vigente já registrava uma falha rara do header guard no mesmo
binário; o caso atual acrescenta o campo divergente. Uma segunda ocorrência em `qw-gates` foi layer47/seq96, digests
`8190252285255714577` e `14819419932944956704`, também sem resets.
Causa não resolvida, sem evidência para atribuir a DDR5-7200 ou ao 8500G. Não marcar esta falha
como TEMP-HW-IMBALANCE. Tempos/trajectórias de runs OK continuam úteis para
performance, mas não constituem qualificação de estabilidade. Nenhum fix
foi feito. Campanhas que alterem reduções, estados ou overlap devem
requalificar digest e logits além do benchmark.

Terceira divergência: `qw-gates-r2`, layer2/seq627, após 13 chunks completos,
digests `14662104370896368422` / `1199795266556121603`. Quarto FAIL:
`qw-ts-merge-sync`, timeout de fast RDMA gate seq497 (worker layer16),
após 10 chunks completos e um parcial. Esse rollback altera overlap;
não diagnosticar a causa do timeout como falha do caminho final.
Todos os statuses registraram **ring_delta=0 nos dois ranks**. Os três
digests, incluindo o baseline default, são **COMMON-RISK não resolvido**
(**[RESOLVIDO em 2026-10-10: causa raiz = RAM do líder a 8000 MT/s;
ver §10.10]**);
o timeout é limitação da coleta diagnóstica. A auditoria terminou sem
inferências vivas, sem reboot nesta fila e com ambos os ranks drenados.

## 7. Resultados quantitativos e campanhas

### 7.1 Baseline e denominadores

| Caminho final, sem TS | Prefill t/s | Geração CLI t/s | Wall por avaliação de decode | Wall prefill inteiro |
|---|---:|---:|---:|---:|
| DeepSeek r1/r2 | 26,08 / 26,25 | 1,48 / 1,48 | 720,7 / 720,7 ms | 39,69 / 39,43 s |
| Qwen r1/r3, OK | 12,03 / 11,99 | 5,92 / 6,03 | 180,2 / 176,9 ms | 81,38 / 81,65 s |
| DeepSeek `ds-ts` | 26,27 | 1,50 | **711,1 ms** | 39,40 s |
| Qwen `qw-coarse` | 11,98 | 5,78 | **184,54 ms** | 81,72 s |
| Qwen código curto controle | 10,25 | 5,84 | 182,65 ms | 3,805 s (39 tokens) |
| Qwen código curto markers/reader2 | 10,16 | 5,88 | 181,41 ms | 3,839 s (39 tokens) |

Qwen r2 é FAIL e não entra na média. Stdout dos controles OK permanece
igual por modelo: DeepSeek md5 `fcc8bca29387e2f898e2cac955fdb82d`;
Qwen `34ce421f7f83e7e937cc466a06d8ccf8`. Isso verifica a saída desta amostra,
não qualifica numericamente um kernel futuro nem elimina o risco do §6.
O código curto tem md5 `b39aa0cdbec4c08c10456df0dae7f362` nos dois runs;
a diferença de ~0,7% na geração não é otimização nem A/B de candidato.

Nas tabelas abaixo, L=8700G, W=8500G. `%wall L/W` divide **cada rank pelo
mesmo wall do par**, não pelo total de kernels daquele rank. Uma fração
pequena em L não implica kernel eficiente: L pode estar esperando W.
Usa-se o wall do próprio perfil para fechar as contas. Prefill equivalente
M512/M64 distribui o tail proporcionalmente pelos tokens; não é uma nova
execução de shape nem uma medição individual de wall de chunk.

### 7.2 DeepSeek decode — kernels reais, 15 avaliações

| Kernel/família | Shape efetivo / grid dominante | ms/token L / W | %wall L / W | Bytes lógicos/token L / W; BW efetiva |
|---|---|---:|---:|---|
| Q4 pair + SwiGLU | K4096→2048, 6 slots; `(256,1,6)` | **64,452 / 393,943** | **9,06 / 55,40%** | **1,266 / 1,169 GB; 19,64 / 2,97 GB/s** |
| Q4 down + sum6 | K2048→4096; `(512,1)` | **34,949 / 165,086** | **4,91 / 23,22%** | **0,633 / 0,584 GB; 18,11 / 3,54 GB/s** |
| Q8 matvec plain | q_b-half, q_a, KV, vocab-half | 15,501 / 28,162 | 2,18 / 3,96% | 1,355 GB/rank; 87,4 / 48,1 GB/s |
| Q8 K-slice | output_b + shared down, K/2 | 10,681 / 17,230 | 1,50 / 2,42% | 0,958 GB/rank; 89,7 / 55,6 GB/s |
| Q8 grouped | output_a-half | 8,266 / 15,873 | 1,16 / 2,23% | 0,767 GB/rank; 92,7 / 48,3 GB/s |
| Shared gate+up+SwiGLU | half-width 1024; 1 WG/row | 4,241 / 7,339 | 0,60 / 1,03% | 0,383 GB/rank; 90,4 / 52,2 GB/s |
| F16 wide | HC/router/compressors; gx1024/256/512 | 8,668 / 12,557 | 1,22 / 1,77% | Famílias no inventário; bytes por chamada não recuperados, BW N/D |
| Flash MH4 | 32 heads/rank, HD512; `(16,13)` predominante | 3,811 / 13,561 | 0,54 / 1,91% | KV compartilhado entre heads/tiles; reload DRAM N/D |
| Flash reduce | splits→32 heads/rank | 1,043 / 2,018 | 0,15 / 0,28% | Partials, sem pesos; não usar KV×heads como bytes DRAM |
| RMS wide | n16384/4096/1024, múltiplas chamadas | 1,705 / 1,745 | 0,24 / 0,25% | Ativações F32; tráfego agregado exato N/D |
| HC split norm | n16384→4096 | 0,463 / 1,036 | 0,07 / 0,15% | Somente ativações, ordem de redução existente |
| **Total kernels** | inclui kernels pequenos omitidos acima | **155,043 / 661,361** | **21,80 / 93,00%** | Não somar bytes de caches como footprint residente |

As rotas completas de `ds-selected` dão **2012 slots L / 1858 W em 15
avaliações**, média 134,13 / 123,87 slots/rank/token (43 layers). O perfil
TS é outra repetição com a mesma saída; os bytes usam essas rotas, sem
prometer identidade bit a bit de todo route weight entre repetições.
O desbalanceamento de trabalho é 8,3%, muito menor que a diferença de
tempo. **TEMP-HW-IMBALANCE:** o MoE W leva 559,0 ms contra 99,4 ms L;
nenhuma recomendação de split decorre desse desbalanceamento.

**Roofline M=1 L:** 1,899 GB / 128 GB/s = **14,83 ms** para pair+down.
Tempo atual 99,40 ms, BW conjunta 19,1 GB/s; teto de economia de memória
**84,57 ms**, antes de quantização, ativações, reduções e compute. O
shader atual tem issue/decode de metadata, não evidência de saturação da
DRAM. O teto físico W é 15,22 ms, mas a sua eficiência atual não orienta
geometry. Dense+shared Q8 L soma 3,463 GB/38,689 ms = **89,5 GB/s**:
mínimo nominal 27,1 ms; prática medida 89–114 GB/s. Sua margem é pequena
comparada à do Q4 M=1, e não suporta uma campanha ampla de reescrita.

### 7.3 DeepSeek prefill — batch já agrupado

Wall equivalente M512 do `ds-ts`: **19.489,9 ms**. Tempos totais PF / (1035/512):

| Kernel | Grid/shape dominante M512 | ms/M512 L / W | %wall L / W |
|---|---|---:|---:|
| Q4 pair Q8_K T4 | `(128,896)`; NR8, rowlists owned | **2232,99 / 6929,90** | **11,46 / 35,56%** |
| Q4 down Q8_K T4 | `(256,896)`; NR8 por wave, 2 waves/WG | **1186,60 / 3650,25** | **6,09 / 18,73%** |
| Q8 coopmat | gx64/128/256/2048, gy4 | 1188,93 / 2782,20 | 6,10 / 14,28% |
| F16 tiled | gx128/256/512/4096, gy16 | 849,18 / 2599,92 | 4,36 / 13,34% |
| Attention coopmat | n_q256/rank, `(16,64)` | 194,45 / 722,70 | 1,00 / 3,71% |
| Q8→F16 conversion | cache de pesos da coopmat | 166,22 / 576,07 | 0,85 / 2,96% |
| RMS F16 | várias dimensões/rows | 129,88 / 192,22 | 0,67 / 0,99% |
| HC expand | canais HC×4 | 92,65 / 108,75 | 0,48 / 0,56% |
| Q8_K exact quantize | x/mid, blocos256, FP64 | 83,95 / 367,65 | 0,43 / 1,89% |
| Q8 token-tile | geometries existentes | 80,59 / 242,88 | 0,41 / 1,25% |
| Attention dense tail | M11, heads completos | 66,58 / 227,93 | 0,34 / 1,17% |
| **Total kernels** | 3 chunks físicos | **6592,33 / 19043,07** | **33,82 / 97,71%** |

Kernels dos chunks reais, sem inventar wall individual:

| Tokens/posição | Total L / W ms | Pair L / W ms | Down L / W ms |
|---|---:|---:|---:|
| 512 / 0 | 6338,04 / 18404,65 | 2219,97 / 6881,95 | 1180,88 / 3626,51 |
| 512 / 512 | 6441,41 / 18469,58 | 2218,02 / 6856,78 | 1177,53 / 3610,43 |
| 11 / 1024 | 546,84 / 1621,04 | 75,96 / 269,95 | 40,28 / 141,99 |

O terceiro grupo inclui head final; os dois primeiros incluem embedding
do respectivo chunk. Tail não tem o mesmo custo/token dos chunks grandes.
Não atribuir o tail completo à regressão da atenção ou à mudança Q4.

| Rotas/bytes no prefill inteiro, 1035 tokens | L | W |
|---|---:|---:|
| Assignments owned | 139911 | 127119 |
| Experts distintos somados por layer/chunk | 7758 | 7881 |
| Tiles T4 / T8 | 38536 / 21904 | 35386 / 20409 |
| Preenchimento dos slots T4 | 90,77% | 89,81% |
| Pair: leituras lógicas/tile | 363,671 GB | 333,944 GB |
| Down: leituras lógicas/tile | 181,836 GB | 166,972 GB |
| BW lógica pair / down | 80,57 / 75,81 GB/s | 23,84 / 22,63 GB/s |
| Pesos distintos: mínimo frio pair+down | 109,821 GB | 111,562 GB |
| Mínimo físico frio pair+down | 858,0 ms @128 GB/s | 968,4 ms @115,2 GB/s |

O teto de memória L é 6912,64−858,0 = **6054,7 ms no prefill inteiro**,
ou 2995 ms/M512. É um limite frouxo; DP4/FP32 e reuso já existente no cache
impedem tratá-lo como ganho provável. T8 reduz o número de tiles **43,16%
L / 42,32% W**; reduz leituras lógicas, não prova redução de DRAM ou igual
redução de tempo. A ISA NR8/T4 já ocupa 144 VGPR, 7 waves/SIMD e 51,5 KiB
de código. Testar pack de metadata e NR4/T4 antes de aumentar T;
T8 só merece experimento se não perder occupancy e respeitar as rotas.

O loop atual aplica `dotPacked4x8 * scale` em cada um dos oito words do
grupo32. A ISA confirma **516 `v_mul_lo_u32` no pair / 260 no down**, além
dos 512/256 DP4. Somar os oito dots inteiros e multiplicar por escala uma
vez pode eliminar **até 448/224 multiplicações estáticas**, mantendo a
contribuição inteira do grupo. Com q4≤15, |q8|≤128 e scale≤63, o limite
absoluto por grupo é32×15×128×63=3.870.720, dentro de int32; o oráculo
deve confirmar o contrato antes de combinar com mudanças de geometry.
Esse alvo não requer nova quantização nem promete reduzir bytes de DRAM.

Para dense/F16/attention PF, o inventário fornece footprints, mas TS não
fornece reloads de cada tile, tráfego de conversão nem bytes de KV efetivos.
Assim **BW/roofline DRAM desses agregados são N/D**, não `pesos×M/tempo`
apresentado como medida física. A atenção CM de 256 VGPR/26 KiB LDS pode
ter teto de occupancy, mas seu tempo L é 1% do wall atual. Não há nova
evidência que justifique abrir essa campanha antes de MoE.

### 7.4 Gates/espera e tráfego TP

| Perfil/fase | Gates | Payload/rank | Host serviço L / W | %wall L / W |
|---|---:|---:|---:|---:|
| DS TS prefill inteiro | 215 | 1089,880 MB | 25710,55 / 615,91 ms | 65,26 / 1,56% |
| DS TS decode, por avaliação | 86 | 1,409 MB | 530,67 / 5,17 ms | 74,63 / 0,73% |
| Qwen coarse PF, equiv. M64 | 48 por chunk físico | 31,457 MB/M64 | 3637,97 / 17,99 ms | 68,10 / 0,34% |
| Qwen coarse decode | 48 | 0,49152 MB | 100,39 / 10,20 ms | 54,40 / 5,53% |

DS PF L: header **25129,47 ms**, CQ220,30, copy114,62, post1,88;
W: header7,92, CQ252,35, copy75,94, post3,31. O header é principalmente
espera pelo peer. Qwen PF CQ L1745,36/W5,78 ms/M64; decode CQ47,90/4,36
ms/token. CQ também contém o desbalanceamento do produtor. **Não calcular
BW RDMA dividindo esses payloads por essas esperas.** Link local observado
25 Gbit/s, máximo unidirecional 3,125 GB/s: mínimos só de serialização
DS PF348,76 ms inteiro/decode 0,451 ms; Qwen M6410,066 ms/decode 0,157 ms.
Headers, latência, registros/copy/merge e duplex não estão nesses mínimos.
BW de wire isolado não foi medida; não há evidência de rede saturada.

Markers de GPU permitem medir parte da espera realmente exposta:

| Amostra válida | Intervalo exposto GPU L / W | Host transporte T7→T11 L / W | Diferença L / W |
|---|---:|---:|---:|
| DS decode, **6 tokens completos** | **562,41 / 47,70 ms/token** | 538,70 / 5,20 | **23,70 / 42,50** |
| Qwen PF, **13 M64 completos** | **3729,50 / 43,18 ms/M64** | 3696,27 / 18,01 | **33,23 / 25,17** |
| Qwen decode curto, **14 avaliações completas** | **107,02 / 21,69 ms/token** | 100,53 / 7,60 | **6,48 / 14,09** |

DS L: espera exposta ATTN66,41 + FFN496,00; W23,45 +24,24 ms/token.
O sétimo token desse run não foi flushado no CSV ao terminar. O CSV
`ds-gates` sem GPU markers contém só decode (14 tokens +1 record), não PF;
`gpu_valid=0` nele não significa zero espera GPU. Producer/merge_ms zero
no DS não são duração zero dos kernels: apenas endpoints de exposição
foram instrumentados. Qwen batch producer_ms também não foi instrumentado
nesse caminho Q8; merge está válido, 1,172/0,937 ms/M64 L/W.
**Não somar tabelas de runs diferentes para fechar
um único token.** TS DS L kernels+host service ≈685,7 de 711,1 ms; W≈666,5.
O residual inclui lacunas/host/limites do profiling, não um kernel perdido
identificado. O perfil GPU gate mostra o teto observável para investigar
signal/release/merge, sem assumir que todo residual seja eliminável.

No Qwen PF instrumentado, `batch_moe` L4770,12/W3476,34 ms/M64 menos
espera GPU dá **1040,62/3433,15 ms de trabalho local e fronteiras host**.
Subtraindo router (~139/156 ms) e shared (~28/95), selected tem **residual
superior ~874/3182 ms/M64**. Não é tempo de kernel puro nem gate projection
medido. No decode Qwen longo, a coleta GPU gate **não chegou ao decode**
por FAIL no PF: coarse completo+host service sustentam os tempos de kernels.
O complemento curto fechou a separação de espera no **mesmo caminho final**:
producer GPU MoE **14,566/60,354 ms/token**, merge GPU **0,095/0,097**,
exposição **107,015/21,693**, transporte host**100,533/7,599** (14 avaliações).
Producer é subconjunto do coarse, não adicionar aos kernels. No mesmo run,
coarse top 15 avaliações soma **59,762/152,593 ms/token**, host PLE 9,260/3,102;
kernel+exposição+stage dá~176,0/177,4 de 181,4 ms wall. É aproximação entre
amostras 14/15 com residual 4–5 ms, não fechamento exato token a token.
O CSV contém 48 gates PF M39+672 gates decode válidos/rank, descartados
4 records L/3 W do token seguinte. A exposição decode de contexto longo
permanece N/D; não misturar as duas janelas para alegar ótimo da attention.

Todo o excesso L causado por W atrasado nas tabelas é
**TEMP-HW-IMBALANCE**, não uma campanha para eliminar compute correto,
alterar split ou aumentar spin. O residual do líder e os bytes/protocolo
podem sustentar uma campanha COMMON; o residual maior de W não define
o objetivo da campanha.

### 7.5 Qwen decode — coarse completo do caminho final

Wall do perfil: **184,54 ms/avaliação**. As três projeções selected usam
o mesmo shader `vk_matvec_q8_0_f32_selected`, com K2560→640 gate/up e
K640→2560 down; grids M1 `(160,10)` / `(640,10)`. GDN/QSA/HC usam Q8 token-tile
ou matvec das dimensões do inventário; os intervalos incluem os auxiliares
do stage. Valores abaixo não vêm do TS incompleto.

| Stage | ms/token L / W | %wall L / W | Bytes lógicos/payload por rank; BW L / W |
|---|---:|---:|---|
| GDN QKV | 9,362 / 18,749 | 5,07 / 10,16% | 1,003 GB; 107,1 / 53,5 GB/s |
| GDN control z/alpha/beta | 5,549 / 10,504 | 3,01 / 5,69% | 0,611 GB; 110,1 / 58,2 GB/s |
| GDN ssm_out | 5,599 / 12,227 | 3,03 / 6,63% | 0,602 GB; 107,5 / 49,2 GB/s |
| GDN recurrence | 3,060 / 3,836 | 1,66 / 2,08% | Estado108 MiB, R+W226,49 MB; 74,0 / 59,0 GB/s (payload de estado) |
| MoE gate | **4,690 / 17,440** | **2,54 / 9,45%** | 417,792 MB **nominais**; 89,1 / 24,0 GB/s |
| MoE up | **4,159 / 16,559** | **2,25 / 8,97%** | 417,792 MB nominais; 100,5 / 25,2 GB/s |
| MoE down | **4,491 / 18,732** | **2,43 / 10,15%** | 417,792 MB nominais; 93,0 / 22,3 GB/s |
| HC attn + HC FFN | 8,792 / 22,974 | 4,76 / 12,45% | ≥668,47 MB matrizes up/down; ≥76,0 / 29,1 GB/s por stage (auxiliares à parte) |
| QSA proj + out | 5,955 / 12,916 | 3,23 / 7,00% | 635,044 MB Q/K/V/output; 106,6 / 49,2 GB/s |
| QSA attention | 0,692 / 1,472 | 0,38 / 0,80% | KV+Q, replay/cache por head N/D |
| Logits half-head | 2,981 / 4,737 | 1,62 / 2,57% | 337,715 MB; 113,3 / 71,3 GB/s |
| MoE router F32 | 2,346 / 4,413 | 1,27 / 2,39% | 251,658 MB; 107,3 / 57,0 GB/s |
| Shared total (já split) | 1,696 / 4,704 | 0,92 / 2,55% | 125,338 MB pesos half; 73,9 / 26,6 GB/s, inclui router/auxiliares |
| QSA indexer + select | 0,842 / 1,595 | 0,46 / 0,86% | 39,322 MB BF16 de q/k + ativações; stage BW não isola topk |
| PLE GPU | 0,368 / 1,382 | 0,20 / 0,75% | 34,816 MB key/value + auxiliares; tabela host separada |
| **Total coarse top** | **61,251 / 153,580** | **33,19 / 83,22%** | Não inclui host PLE como kernel |

Qwen selected conjunto nominal **1,253 GB /13,34 ms L ≈94 GB/s**.
Piso DDR 9,79 ms; teto de memória **3,55 ms**, cerca de 1,9% do wall atual,
mesmo antes de compute/ativações. À banda prática 110 GB/s, sobra ~1,95 ms.
Não usar a eficiência W (~23,8 GB/s) para prometer 2× no líder. Ajuste de
K640/load pode ser um braço de uma campanha batch, mas não prioridade
isolada de decode. Quantizar ativações para DP4 seria novo contrato; a
auditoria não tem evidência para justificar esse risco aqui.

GDN/QSA principais somam **~30,4 ms/token L** incluindo recorrência/atenção;
o máximo de partir compute 50/50 é ~15,2 ms menos novo gate. Peso Q8 dessas
projeções ≈2,215 GB GDN +0,635 GB QSA, hoje lidos pelos dois ranks.
Não é preciso otimizar esses matvecs, que já atingem107–110 GB/s, para
deixar de executar metade deles. Novo caminho por heads exige 8/16 heads
QK GDN e 24/48 value heads por rank, QSA12/24 query heads e 1/2 KV heads,
estados locais, output K-slice F32/Q8_0, redução ATTN antes do HC.
Os knobs legados de output split são Q5_K/Q6_K×Q8_K e não equivalem a
esse contrato final Q8_0×F32; não recomendar simplesmente ativá-los.

### 7.6 Qwen prefill — selected sem reuso explícito

Wall equivalente M64: **5342,24 ms**. Coarse top / (979/64):

| Stage, caminho final | ms/M64 L / W | %wall L / W |
|---|---:|---:|
| MoE **incluindo espera** | **4720,04 / 3466,24** | **88,35 / 64,88%** |
| GDN | 294,66 / 1113,09 | 5,52 / 20,84% |
| QSA | 104,29 / 363,04 | 1,95 / 6,80% |
| HC attn | 105,89 / 164,93 | 1,98 / 3,09% |
| HC FFN | 56,72 / 164,92 | 1,06 / 3,09% |
| PLE GPU | 5,14 / 17,71 | 0,10 / 0,33% |
| Logits | 4,17 / 4,95 | 0,08 / 0,09% |
| **Total top** | **5300,06 / 5305,72** | **99,21 / 99,32%** |

Chunks reais: média dos 15 M64 tem MoE4717,78/3464,94 ms, GDN292,95/1115,36,
QSA96,59/352,17; tail M19 tem MoE1435,23/1048,53, GDN113,11/296,41,
QSA146,52/270,84 ms. O tail usa outro regime de attention e não se deve
reduzir todo prefill a um kernel M64.

| Selected M64 — TS diagnóstico com merge síncrono, 10 chunks completos | ms/chunk L / W | Bytes nominais / BW lógica L / W |
|---|---:|---|
| Up, grid `(160,640)` | **253,308 / 987,200** | 26,739 GB/rank; 105,6 / 27,1 GB/s |
| Down, grid `(640,640)` | **258,843 / 1074,461** | 26,739 GB/rank; 103,3 / 24,9 GB/s |
| Gate | **N/D: primeiro record sobrescrito** | Não preencher copiando o tempo de up |
| Selected total no caminho final | **≤~874 / ≤~3182 ms** pelo residual do §7.4 | ~80,216 GB/rank nominais; não é timestamp puro |

O bound residual L é16,4% do wall atual; W59,6%. O diagnóstico síncrono
tem outra ordenação e não oferece E2E válido. A coleta batch real mostra
**624 layers/chunks completos**, nos dois ranks:640 assignments/layer,
experts distintos globais médios**121,68**, faixa**53–227**. Amplificação
de rows T4**1,3835×**, T32**6,2385×**. Um gather expert-major T4 reduziria
leituras lógicas de weights por**~2,89×** frente às640 projeções selected;
reuso ideal por expert teria**~5,26×**. Isso não reduz FLOPs F32 dos dots.
T32 desperdicia demasiados slots nesta distribuição; não há evidência
para começar por um grouped WMMA grande com padding.

Piso frio de pesos distintos, global:121,68×48×5,2224 MB ≈30,50 GB/M64.
Metade nominal/rank ≈15,25 GB, ou**119 ms L** a 128 GB/s; ownership real
por layer/chunk não foi integralmente dumpado no Qwen. Esse é piso de
memória **estimado**, não bytes exatos: os dumps de rotas Qwen persistem
só o último layer. Reload e cache atuais não foram medidos. Teto frouxo
selected L ~874−119=**755 ms/M64**, antes de compute/gather/combine.
Uma redução local de 25–45%, **~200–400 ms/M64**, é uma hipótese plausível
de campanha; depende de manter acumulações por token e occupancy, sem
converter o contrato Q8_0×F32 para Q8_K.

Outros kernels PF completos retidos pelo TS assíncrono:
router F32 **138,96/156,40 ms/M64**, Q8 token-tile **430,48/1530,74**,
recorrência col4 **46,69/146,06**, QSA online H4 **21,02/61,47**. Não
somar estes números aos coarse top. Router usa512 saídas×M64; footprint
251,658 MB, mas relê pesos por row: logical stream16,106 GB, ~116 GB/s L.
Floor frio 1,97 ms, compute roof N/D. Tiling F32 de tokens mantendo router
host e ordem do dot oferece teto ~137 ms; alvo plausível50–90 ms/M64,
com risco de ties/route digest. Em M1 ele já é bandwidth-bound.

GDN/QSA elegível replicado soma **398,95 ms/M64 L**; metade 199,48 ms é o
teto bruto do split por heads. A recorrência mantém estado em registros
ao longo de **todo chunk**, R+W226,49 MB por chunk (não 64× nem 16× isso),
mas ainda faz todos os updates. Novo ATTENTION gate por 48 layers adiciona
31,457 MB/M64: wire floor10,07 ms e custo de signal/merge além disso.
Um alvo líquido120–170 ms/M64 é plausível; HC (~162,6 ms L) permanece
replicado porque depende do resultado reduzido. Não recomendar split de
HC com mais gates sem teto e mecanismo demonstrados.

### 7.7 PLE — lookup, staging, I/O e cache

| Final `qw-coarse` | ms L / W | %wall L / W | Bytes/op |
|---|---:|---:|---|
| Host stage PF, equiv. M64 | **44,809 / 41,300** | 0,84 / 0,77% | 174080 B Q8 lidos; 655360 B F32 produzidos |
| Host stage decode | **10,271 / 0,710** | 5,57 / 0,38% | 2720 B Q8; 10240 B F32 |
| Write F32 PF | 0,035 / 0,023 | <0,001% | 655360 B |
| Write F32 decode | 0,003 / 0,002 | <0,002% | 10240 B |

Lookup/hash tem ordem de microssegundos ou menor por token; 15904 preads
de linhas no run inteiro leem2,704 MB lógicos, não 2,704 MB físicos do
dispositivo. Stage throughput lógico Q8 PF L**0,00389 GB/s**, decode
**0,000265 GB/s**; não é BW do NVMe. Pagecache/readahead/fadvise/extent
dominam o contrato host, impossibilitando roofline de storage com esses
bytes. Write timing arredondado e UMA/cache também não são PCIe BW.

READ_PROFILE=1 mistura31 chamadas PF+decode: médias por chamada
create 0,203 ms, fadvise 22,649, wait 4,225, soma thread-pread 33,265,
dequant 0,061, total 27,079. **Não são médias de decode**. READ_PROFILE=2
do retry,13 chunks PF completos:

| Reader PF M64, perfil parcial válido | L | W |
|---|---:|---:|
| Total médio | 48,231 ms | 47,181 ms |
| Fadvise médio | 47,750 ms | 46,778 ms |
| Fração fadvise / total | **99,00%** | **99,15%** |
| Create / join | 0,201 / 0,279 ms | 0,181 / 0,221 ms |
| Soma thread-pread | 1,558 ms | 1,119 ms |
| Total min–max/chunk | 22,506–120,655 ms | 10,304–150,772 ms |

Os preads são paralelos; **não somar soma thread-pread a join/total**.
O complemento isolou também o reader de **15 avaliações de decode**:

| Reader decode curto, caminho final | L | W |
|---|---:|---:|
| Host staging | **9,260 ms/token** | **3,102 ms/token** |
| Reader total | 9,244 ms/token | 3,088 ms/token |
| Fadvise | **8,991 ms/token (97,27%)** | **2,885 ms/token (93,42%)** |
| Create / join | 0,193 / 0,058 ms | 0,156 / 0,046 ms |
| Soma thread-pread / dequant | 0,026 / 0,0024 ms | 0,029 / 0,0017 ms |
| Stage / wall curto181,41 ms | **5,10%** | **1,71%** |

O diagnóstico confirma fadvise como custo serial de decode nesta amostra,
não só no PF. Sustenta estudar fadvise agrupado/assíncrono bounded,
incluindo comparação com opção existente sem fadvise no regime warm/cold,
e pool existente, mantendo os mesmos 170 bytes e dequant por linha. Pool
sozinho economizaria ~0,2 ms por chamada. Eliminar o intervalo advisory
sem deslocar I/O para join teria teto **8,99 ms/token L** na amostra curta;
o stage inteiro tem teto9,26 ms. Alvo provável **2–6 ms/token**, condicionado
a equivalência das linhas e ausência de amplificação/latência transferida
ao pread. O longo mede stage 10,27 ms, mas não foi decomposto com reader2;
não atribuir exatamente97,27% a ele nem prometer o mesmo hit-rate.
Não atribuir a assimetria de stage somente ao 8500G: cache/layout/I/O
também variam. Classificação **COMMON, benefício dependente do storage/
cache**, não uma proposta de kernel para o hardware provisório.

Sem hit-rate de linhas/páginas, lookup cache/LRU não entra na lista de
campanhas. A tabela inteira50,664 GiB mais arena64,544 GiB excede96 GB;
residência integral inviável. Sidecar sem compressão só após evidência
de amplificação física de I/O, inexistente nesta coleta. Não recomendar
criar51 GB de cópia apenas por uma opção de mount.

### 7.8 ISA, geometry e occupancy dos candidatos

Todos os hot kernels abaixo são **Wave32**. Valores do RADV no 8700G;
scratch e spill são zero. `waves/SIMD` é máximo compilado, não contador de
ocupação ativa. SGPR alocados 108 nesta captura.1025 executáveis/specializações
nos artefatos; os conjuntos de recursos compilados coincidem entre L/W
em 209 famílias/specializações comuns DS e 204 Qwen. Portanto a diferença
de tempo não é explicada por VGPR/LDS diferente nessa compilação.

| Pipeline real/diagnóstico | VGPR | LDS B | Máx waves/SIMD | Evidência ISA/mecanismo |
|---|---:|---:|---:|---|
| DS Q4 pair M1 F32 | 64 | 0 | 16 | 6644 B código; SALU732/SMEM80; loads u8; **0 DP4** |
| DS Q4 sum6 M1 F32 | 64 | 0 | 16 | 1260 B código; SALU149/SMEM15; **0 DP4** |
| DS Q4 pair Q8_K NR8/T4 | **144** | 0 | **7** | 51532 B código; **512 DP4 estáticos**, metadata/words e NR são candidatos |
| DS Q4 down Q8_K NR8/T4 | 96 | 0 | 10 | 26788 B código; **256 DP4 /260 mul_lo estáticos** |
| Q4 DP4 packed microbench, existente | 64 | 1024 | 16 | 3924→3424 B; instr 631→572; loads byte 40→32/word 1→3; 8 DP4 |
| Q8_K quantize exact | 32 | 4096 | 16 | FP64 canônico; mudar ties custa contrato por ganho pequeno |
| Dense Q8 plain/groups/K-slice | 64 | 0 | 16 | F32 dots; já89–110 GB/s nas shapes úteis |
| Dense Q8 coopmat | 64 | 0 | 16 | 4 WMMA estáticos; cache F16 de pesos |
| F16 wide | 64 | 1024 | 16 | Geometry herdada continua vencedora nas shapes medidas |
| HC split norm | 80 | 17408 | 12 | Redução existente; ~0,46 ms/token L |
| DS flash MH4 | 112 | 0 | 9 | Reuso KV por multi-head; recurso alto, ganho E2E marginal |
| DS PF attention CM | **256** | **26624** | **4** | 24 WMMA; pressão alta mas fração atual pequena |
| Qwen selected Q8 F32 | 64 | 0 | 16 | 5448 B código; VMEM108/SMEM11; 0 DP4, 1 wave/row; K640 só 20 lanes |
| Qwen Q8 token-tile | 80 ou 112 | 0 | 12 ou 9 | Especializações RR/TR distintas; não transportar único VGPR para todas |
| Qwen GDN col4 | 64 | 5120 | 16 | 4552 B; estado local por coluna, updates token-ordered |
| Qwen QSA online H4 | 96 | 0 | 10 | 11496 B; etapa pequena no decode e~21 ms/M64 TS |
| Qwen shared fused | 64 | 0 | 16 | 1384 B; pair+SwiGLU já feito para shared |
| Router F32 | 64 | 0 | 16 | 576 B; batch repete loads sem tile de tokens |

Os recursos de shaders novos são **N/D, pois não foram implementados**.
Critério de campanha: conservar pelo menos o occupancy do caminho de
referência ou provar que o reuso compensa sua queda; medir ISA/recursos
após compilação. Contagem estática de DP4/SALU/SMEM não é contador de
instruções dinâmicas, saturação SALU ou stall observado.

### 7.9 Wins herdados Q2 e microbenches atuais do líder

Somente executáveis já existentes; nenhuma reconstrução.

| Teste/shape | Resultado novo no 8700G | Decisão no Q4 |
|---|---|---|
| M20 dense Q8 scalar/uvec4,6 shapes | Scalar89–114 GB/s; uvec4 pior em todas.4096→129280:4941,9/5201,8 us | Manter loads/geometry atuais; não generalizar pack vencedor do Q4 para Q8 |
| M22 groups RR 1/2/4/8,8 grupos, K4096→512/grupo | 160,891/168,028/213,908/225,481 us | RR 1 continua melhor |
| M22 K-slice1024 de K2048,out4096 | RR 1 45,711 us; RR 2 45,952; RR 4 53,930; RR 8 85,772 | RR 1 continua melhor; **BW corrigida97,5 GB/s**, impressa195 conta o K completo |
| M19 F16 narrow/wide,131-dispatch chain | 16384→24:4,09/1,26 ms; →4:3,69/0,61; 4096→256:4,02/2,47; →64:1,42/0,76; 1024→512:2,20/1,31 | Wide continua vencer todas; não reabrir HC por baixo rendimento W |
| M24 flash,384 keys | MH1/2/4/8:219,2/178,1/192,7/217,9 us | MH2 ganha7,6% sobre MH4 nesta shape, mas teto L<~0,4 ms/token |
| M24 flash,1024 keys | 380,2/281,1/290,3/362,7 us | MH2 ganha3,2%; <0,1%wall atual. Não é campanha principal |
| Q4 DP4 packed,K2560,N248320,M1 | Mediana GPU4,801→3,410 ms; 357,581 MB,74,5→104,9 GB/s | Demonstra mecanismo word-load/metadata **1,41× neste micro**, não ganho real MoE |

Q4 packed tem weights sintéticos constantes e quantização de ativação
fora do intervalo. Resultado bit-exato desse micro (maxdiff 0) não valida
decode Q4×F32 versus Q4×Q8_K do modelo. Sua geometry não exercita selected
BDA/ownership. É suporte para abrir a campanha, não um protótipo E2E.

A campanha anterior IQ2/Q2 M=1 Q8_K dedicado foi **neutra**, e o probe
de leitura daquela distribuição atingiu 92 GB/s; não importar o seu
speedup hipotético. IQ2 tinha custo de pack de codebook e o kernel final
já atingia 75–86 GB/s; Q4 tem nibbles diretos e nesta coleta atinge 19,1 GB/s
no líder. Essa diferença e a ISA justificam reabrir o alvo **Q4**, sem
declarar que 105 GB/s do head contíguo é o teto prático de selected/BDA.
O teto prático de leitura pura no padrão Q4 real não foi isolado.

Os microbenches revalidam dense/groups/K-slice/F16wide **nas shapes
medidas**. PF dense CM, HC e indexer têm dispatch/ISA/tempo novo, mas não
A/B de todos os rollbacks herdados: não se declarou ótimo global.
Não há evidência de regressão desses caminhos que justifique campanha
antes dos hotspots demonstrados; o caso indexed longo segue N/D.

M24 tem witness numérico limitado: o diagnóstico split-count 1 sobrescreve
o buffer de referência antes da comparação dos MH. O maxdiff constante
não permite declarar MH2 bit-exato contra o MH1 original. BW impressa do
M24 usa bytes lógicos duplicados por head e escala inadequada; não foi
usada como BW DRAM nesta auditoria. Atenção M=1 longa/indexed >512
comprimidos não foi exercitada; não se declarou ótima global.

### 7.10 Memória, arena e intermediários — teto de campanha

Admission DS planeja~81,42 GiB, sendo weights~80,759 GiB, graph~0,5,
KV~0,09, spec~0,06 e TP~0,01. Guard de toda a fila: máximo local
**80,861 GiB**, mínimo MemAvailable **5868 MiB**, acima dos guards. DS
baseline peak 80,844 GiB. Qwen baseline peak 63,498 GiB/coarse63,542 GiB;
arena planejada64,544 GiB inclui ranges/alinhamento, mais8 GiB de headroom
de endereçamento e~2,12 de reserva contextual. Não somar reservas como
se todas fossem GTT residente. O máximo/mínimo observado são locais;
statuses guardam drenagem remota, não monitoramento contínuo de peak W.

Campanha de placement: DS head-half **281313280 B=0,262 GiB/rank**;
Qwen shared-half **125337600 B=0,1167 GiB/rank**. Down K-slice contém
faixas por row, exigindo layout/BDA/stride corretos para liberar bytes;
não basta desmapear metade contígua. DS shared full permanece necessário
ao prefill com outro particionamento; não classificá-lo como peso inútil.
Sem paging/arena stall no intervalo, essas economias têm **0 ms de ganho
E2E demonstrado** e ficam fora do ranking de performance.

Materializações Qwen M64: gate/up+mid+downslots somam 11,469 MB; uma escrita
e uma leitura de tudo seriam 22,94 MB, piso ~0,18 ms a 128 GB/s. Metadata,
gather/combine e reload de x adicionam bytes, mas não mudam isso para
centenas de ms. DS mid 24 MiB+downslots 48 MiB: ida/volta 151 MB, piso ~1,18 ms
por M512. Não é teto absoluto de fusion (latência/cache contam), mas mostra
que economia de tráfego desses buffers, isolada, não explica os hotspots.
Fusion pair/SwiGLU entra associada a reuso de weights; buffers preservam
slots/ordem e risco numérico. Dispatch/arena/HC fusion genéricos não têm
teto mensurável suficiente para ganhar prioridade nesta coleta.

## 8. Campanhas ordenadas — mecanismo, teto e ganho provável

A ordem combina espaço economizável no 8700G, evidência do mecanismo e
risco. **Nenhum candidato teve A/B E2E nesta auditoria.** No par atual,
otimizar só L pode produzir 0 de ganho por continuar esperando W. Aplicar
a mesma mudança COMMON aos dois ranks e medir o par confirma o ganho;
não se troca split nem se escolhe geometry para o 8500G.

Para tornar o E2E futuro explícito sem inventar baseline homogêneo,
usa-se uma **análise de sensibilidade**, com walls de referência
DS decode 180–230 ms, PF M512: 7–9 s; Qwen decode 90–120 ms, PF M64: 1,5–2,0 s.
São envelopes de planejamento a partir de compute L, fronteiras host e
gates medidos; **não previsão de t/s de dois 8700G**. Economia E2E provável
abaixo é redução de latência `Δ/W_ref`, sob esse envelope e sem
interferência entre campanhas. Throughput é `1/(1−redução)`; não somar
as porcentagens. Se o wall homogêneo medido for outro, recalcular.
Mesmo no par homogêneo, cada gate aguarda o rank com mais assignments
owned naquele layer/token. A soma de kernels L não é, sozinha, um baseline
E2E homogêneo; o envelope inclui margem para essa variabilidade de rotas
e fronteiras, mantendo o split50/50.

| Ordem / campanha COMMON | Mecanismo concreto | Teto verificável no líder | Alvo provável condicionado / E2E sensibilidade | Risco / condição de êxito |
|---|---|---|---|---|
| **1. DS Q4 M1: Q4_K×Q8_K packed DP4** | Quantizador canônico para x/mid; escala/min por bloco 256; nibble loads de words; 4 rows/WG Wave32; selected/BDA e ordem 6 slots preservados. Braço metadata F32 pode servir de controle numérico | Pair+down 99,40 ms; floor 14,83; **Δ≤84,57 ms/token** antes da quantização; ≤37–47% do wall de referência | Atingir 45–65 GB/s, incluindo 2–5 ms de quantização como orçamento: **~50–65 ms/token**; **22–36% E2E** condicional. Metadata F32 tem ganho N/D, não prometer a mesma faixa | **Alto numérico**, mudança de ativação; médio TP/ownership. Oracle Q8_K, logits/ties/SwiGLU/routeweight e TP antes de E2E. Recursos atuais 64 VGPR/16 waves; packed micro64/16 sem spill, novo shader N/D |
| **2. Qwen Q8 batch: expert-major T4, pair e tiled down** | Gather rowlists do selected existente; 4 tokens por weight/dequant; pair+SwiGLU com slots preservados; tiled down K640 sem desperdiçar 32 lanes; reuso explícito, BDA owned | Selected residual≤~874 ms/M64 L; cold nominal floor 119; **Δ≤~755 ms/M64** (≤38–50% E2E ref), compute bound ainda N/D. Logical reads até 2,89× menos com rotas atuais | Redução local 25–45%: **~200–400 ms/M64**, **10–27% E2E** condicional. No par atual W é crítico, candidato precisa ganhar nos dois; não extrapolar sua BW baixa para L | **Médio/alto numérico**, se ordem F32 mudar; médio TP/rowlists. Manter Q8_0×F32, zero sentinel, redução por slot. Atual 64 VGPR/16 waves; novo pair/tile recursos N/D. Não começar com T32 padding 6,24× |
| **3. Qwen: particionar caminho GDN/QSA por heads 50/50** | QKV/control/recurrence/attention/states locais; output K-slice Q8_0×F32; um ATTENTION gate/layer antes do HC; indexer global preservado | Elegível ~30,4 ms/token / ≤399 ms/M64. Metade **≤15,2 ms/token/199,5 ms/M64**, menos wire 0,157/10,07 ms e signal/merge; teto bruto E2E ≤13–17% decode/10–13% PF ref | Líquido **10–13 ms/token**, **8–14% E2E**; **120–170 ms/M64**, **6–11% PF** condicional | **Alto TP/estado/ordenação**. Ownership de heads, rollback/transactions e redução; não ativar knobs Q5/Q6 legados. GDN col4 64 VGPR/5 KiB LDS/16 waves, QSA 96/10. Digest unresolved deve entrar no critério de qualificação |
| **4. DS Q4 batch: escala inteira/metadata + NR/T geometry** | Fatorar escala após 8 DP4 por grupo (até 448/224 mul_lo a menos); pack scales/min em words; NR4/T4 em pair/down, ambos hoje NR8; T8 só após ocupação/cache/ISA | MoE 3419,6 ms/M512 L; floor frio 424,7; **Δ≤2995 ms/M512** (frouxo; ≤33–43% E2E ref). T8 −43%tiles é teto lógico, não ganho de DRAM | **10–25% do MoE **, **~350–850 ms/M512**, **4–12% E2E** condicional | **Baixo numérico no braço inteiro** sem overflow; médio se geometry mudar redução. Preservar canônico DP4/Q8_K/soma; médio TP/rowlists. Pair atual 144 VGPR/7 waves; não recomendar LDS/coopmat sem vencer benchmark real |
| **5. PLE: reader/staging bounded, fadvise e pool** | Coalescer advisory por páginas/janelas ou async limitado; comparar opção existente sem fadvise warm/cold; pool persistente só para create; mesmos bytes/dequant/linhas e flush antes do consumer | Curto: fadvise **8,99 ms/token L**, 97,27% do reader; stage **9,26 ms**, longo10,27 ms. PF reader 99% fadvise/≤44,8 ms stage. Max E2E atual curto **5,0%** só advisory, ref **7,5–10%** | **2–6 ms/token**, **2–7% E2E ref ** se staging exposto; PF 20–40 ms/M64, **1–3%ref **. Reader decode agora medido; eficácia de coalescer/remover advisory ainda não medida | **Baixo numérico**, médio I/O/lifecycle/ordem. **COMMON dependente de cache/storage**, não 8500G. Pool puro só ~0,2 ms; não cache sem hitrate, nem sidecar/residência 51GiB |
| **6. Qwen PF router F32 token-tile** | Reusar weights entre 4–16 tokens com infraestrutura tiled F32; saída logits/hostroute/readback na mesma fronteira; não migrar router inteiro para GPU como parte desse alvo | ~139 ms/M64 L; piso frio 1,97; **Δ≤~137 ms/M64** (≤7–9% E2E ref), compute floor N/D | **50–90 ms/M64**, **2,5–6% E2E** condicional; no par atual teto de ordem~3%, não medido | **Alto numérico em ties/digest**, baixo/médio TP se fronteira inalterada. Atual 64 VGPR/16 waves; tiles novos N/D. M1 já 107 GB/s: sem campanha M1 |
| **7. DS gate: reduzir intervalo de release/retomada** | Isolar wake/service/release CPU→GPU e merge CB; reuso de CB/sinais/serviço persistente mantendo 86 gates, payload, epochs e ordem. Só avançar se braço causal reduzir o residual L | **Residual exposto−host 23,70 ms/token**; não é totalmente eliminável. Teto bruto 3,3%wall atual ou10–13%ref | **6–12 ms/token**, **~1–2% par atual no máximo**, **3–7% E2E ref **; hipótese de mecanismo, confiança menor que1–4 | **Alto TP/ordenação**, numérico baixo se ordem mantida. Não remover ATTENTION gate/reduções corretas. W residual 42,5 não é alvo: **TEMP-HW-IMBALANCE**. Producer/merge duration ainda não isolados |

Os máximos acima são do tempo elegível L. O teto Amdahl do **par provisório**
seria maior para remover kernels W: DS MoE decode ~78,6%wall, PF~54,3%;
Qwen selected decode ~28,6%, PF≤~59,6%; GDN/QSA decode ~32,5%, PF~27,6%.
São limites de remoção completa, fisicamente inalcançáveis, marcados
**TEMP-HW-IMBALANCE** e **não utilizados para priorizar ou prometer ganhos**.
O E2E medido atual confirma a localização crítica, não o speedup de
implementações inexistentes. O retorno do worker a 8700G exige baseline
novo para converter ΔL em percentuais definitivos.

**Não abrir agora:** Qwen experts M1 como grande rewrite (roof 3,55 ms);
dense/groups/K-slice/shared DS (microbenches e 89–114 GB/s sustentam wins);
F16 wide/HC (microbench mantém vitória); attention MH2 isolado (<0,4 ms/token);
Q8_K quantizador FP64 por ~0,43%wall PF; fusion apenas de intermediários;
dispatch genérico; placement como ganho de t/s. Placement fica backlog de
capacidade (DS0,262/Qwen0,1167 GiB/rank, ganho E2E0 demonstrado).
Contexto longo indexed permanece **não avaliado**, sem claim de ótimo.

## 9. Artefatos e reprodução da análise

- [Fila e flags por label](artifacts/final-performance-20261007/queue-profile.queue),
  [estado final](artifacts/final-performance-20261007/state-profile/),
  [logs/statuses L+W](artifacts/final-performance-20261007/runs/).
- [Complemento decode, controle e markers](artifacts/final-performance-20261007/queue-decode.queue),
  [estado final complementar](artifacts/final-performance-20261007/state-decode/),
  [CSV GPU gates Qwen curto](artifacts/final-performance-20261007/gates/qw-short-leader.csv).
- [Índice dos25 labels e veredictos](artifacts/final-performance-20261007/run-index.tsv).
- [Perfis JSON](artifacts/final-performance-20261007/profiles.json) e
  [TS/coarse/shapes TSV](artifacts/final-performance-20261007/profiles.tsv).
- [Resumo de evidências](artifacts/final-performance-20261007/evidence-summary.json),
  [rotas DS completas](artifacts/final-performance-20261007/ds-routes.json),
  [payloads/famílias GGUF](artifacts/final-performance-20261007/tensor-families.csv).
- [ISA JSON](artifacts/final-performance-20261007/isa.json),
  [recursos TSV](artifacts/final-performance-20261007/isa.tsv),
  [ASM/stats/properties originais](artifacts/final-performance-20261007/isa/).
- [Gates DS](artifacts/final-performance-20261007/gates/),
  [CSV/rotas Qwen L](artifacts/final-performance-20261007/leader-diagnostics/),
  [CSV/rotas Qwen W](artifacts/final-performance-20261007/worker-diagnostics/).
- [Hashes antes](artifacts/final-performance-20261007/hashes-before.txt) e
  [depois](artifacts/final-performance-20261007/hashes-after.txt),
  [worker drenado/hash final](artifacts/final-performance-20261007/worker-after.txt).

Regerar somente derivados, sem inferência:

```bash
python3 docs/audits/artifacts/final-performance-20261007/analyze_profiles.py
python3 docs/audits/artifacts/final-performance-20261007/analyze_isa.py
python3 docs/audits/artifacts/final-performance-20261007/analyze_evidence.py
```

Referências de código para atribuição: [CLI](../../ds4_cli.c),
[TS/recursos](../../vulkan/vk_pipeline.c),
[executor/PLE/TP](../../ds4.c),
[Q4 M1](../../vulkan/shaders/vk_moe_pair_swiglu_q4k.comp),
[Qwen selected](../../vulkan/shaders/vk_matvec_q8_0_f32_selected.comp),
[GDN col4](../../vulkan/shaders/vk_gdn_recurrence_prefill_col4.comp).
Fontes permanecem com o WIP anterior; não houve build/commit/fix nesta auditoria.
## 10. Execução pós-auditoria — status completo (atualização 2026-10-09)

Seção de acompanhamento (o restante do documento permanece o retrato
read-only de 2026-10-07).  Cada campanha da ordem do §8 tem estado,
evidência e o que falta.  Protocolo de execução: uma tarefa por vez,
documentação ao terminar cada uma e passagem imediata para a próxima
([PROMPT-2026-10-09-audit-completo.md](../handoffs/PROMPT-2026-10-09-audit-completo.md)).

### 10.1 Quadro geral

| # | campanha | estado | binário/handoff | falta |
|---|---|---|---|---|
| 1 | DS Q4 M1 Q8_K packed/DP4 | **DONE, default ON** | `f4e15a68a04d4ec4` / [HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md](../handoffs/HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md) | nada |
| 2 | Qwen Q8 batch T4 expert-major | **DONE, default ON** | `f4ae51b903974bc8` / [HANDOFF-2026-10-08-qwen-moe-t4.md](../handoffs/HANDOFF-2026-10-08-qwen-moe-t4.md) | nada |
| 3 | Qwen GDN/QSA por heads | **TODAS as etapas DONE/PROMOVIDAS** (2026-10-10) | final `ba35171820dae879` / [stage2.txt](../audits/artifacts/qwen-gdn-split2-20261009/stage2.txt), [qsa.txt](../audits/artifacts/qwen-qsa-split-20261009/qsa.txt), [qsa-decode](../audits/artifacts/qwen-qsa-decode-20261010/RESULTADO.txt) | nada |
| 4 | DS Q4 batch escala/metadata/geometry | **DONE** (escala + metadata words; NR4 descartado; T8 condição não atendida) | `8f14011e7f4f419a` / [words.txt](../audits/artifacts/deepseek-q4k-words-20261009/words.txt) | nada |
| 5 | PLE reader/staging | **MEDIDA e FECHADA sem ganho** | [artefatos](../audits/artifacts/qwen-ple-20261008/perf-ab.txt) | condicional p/ par homogêneo/servidor não aplicável (par TEMP-HW-IMBALANCE; sem evidência de hit-rate) |
| 6 | Qwen PF router F32 token-tile | **DONE, default ON** (bit-exato) | `8f14011e7f4f419a` / [t4.txt](../audits/artifacts/qwen-router-t4-20261009/t4.txt) | nada |
| 7 | DS gate release/retomada | **MEDIDA e FECHADA sem alavanca** | §10.3 | nada |

**Binário final `ba35171820dae879` (L+W), nada commitado.**  Defaults
promovidos: M1 Q8_K (DS), escala Q4 batch + metadata words, T4 expert-major
(Qwen), router F32 token-tile TP-EP, **split GDN decode+prefill** e
**split QSA prefill batched + decode M=1** — todos com kill switch `=0`
onde aplicável.  A flake de digest do fast-RDMA (§6) foi **fechada** como
corrupção transiente de RAM do líder (v. §10.10); a T3 passou **24/24** e
o QSA decode M=1 mediu **+6,6%** (§10.11).  Ver o resumo consolidado no
§10.12.

### 10.2 #1 DS Q4 M1 — DONE/PROMOVIDO

Q8_K canônico + DP4 packed (escamas inteiras por 32-group), selected/BDA,
6 slots em ordem.  Paridade **62/0 L+W** (mid bit-exato; TP 50/50 e
60/40); M31: par FP32 2,94→0,75 ms (3,93×), down 1,61→0,47 (3,41×),
expert 4,55→1,22 (3,72×).  E2E ABBA: geração **1,51→6,29 t/s (4,17×)**,
prefill neutro, 6/6 OK, trajetória ON×OFF 16/16 top8 8/8 drift
0,254–0,349.  Default com kill switch `DS4_VK_MOE_Q4K_M1_Q8K=0`.

### 10.3 #4 e #7 DeepSeek — escala + metadata words promovidas; NR4/T4 medido; gates fechados

- **Escala inteira** nos 4 shaders Q4_K (8 DP4 somados e uma multiplicação
  por `sc`): bench 256 tok **72,0→63,2 ms (−12,2%)**, E2E prefill
  **26,43→29,50 t/s (+11,6%)**, stdout md5 `fcc8bca2…` = baseline
  (bit-exato); M31 neutro.
- **Metadata words (2026-10-09, DONE/promovido)**: `q4ksm` dos 4 shaders
  Q4_K (pair/down batch T4 + pair/sum6 M1) passou a ler os 12 bytes de
  `scales[]` como três `u32` alinhados em vez de 2–3 `u8` + shifts.
  Bench 256 tok **62,8→55,9 ms (−11,0%)**; M31 M=1: par Q8K 0,946→**0,728
  ms (−23%)**, sum6 0,725→**0,441 (−39%)**, expert 1,672→**1,169
  (−30%)**; paridade Q4_K **122/0** e erros do oráculo idênticos ao
  baseline.  E2E no par 50/50 (3 runs/braço): prefill **29,25→30,97 t/s
  (+5,9%)**, geração neutra e `stdout md5 fcc8bca2…` **idêntico nos 6
  runs** (bit-exato).  Sem kill switch (bit-exato).
- **NR4/T4 (medido e descartado)**: NR0 8→4 no pair/down batch baixa
  VGPRs 144→112/96→80 e o bench isolado 62,8→60,0 ms, mas **não é
  bit-exato no batch** (o E2E mudou de atrator, md5 `e024bae9…` nas duas
  repetições) e **não adiciona ganho** com as words (55,9 ms nos dois
  casos).  Revertido.  **T8**: não tentado — dobraria os acumuladores por
  tile (pressão que já dá 144 VGPR/7 waves no NR8) e exigiria um segundo
  conjunto de descritores; a condição de ocupação do audit não se
  verifica.
- **#7**: perfil novo dá residual exposto−transport 16,09 ms/token L e
  34,24 W; `GATE_SERIALIZE=1` leva a 15,17 sem mudar o wall.  Mesmo
  veredito da Campanha 3: sem alavanca causal → fechado.

Artefato: `docs/audits/artifacts/deepseek-q4k-words-20261009/words.txt`;
handoff [HANDOFF-2026-10-09-deepseek-q4k-metadata-words.md](../handoffs/HANDOFF-2026-10-09-deepseek-q4k-metadata-words.md).

### 10.4 #2 Qwen batch T4 — DONE/PROMOVIDO

`vk_qwen_moe_tile_build_q8` + pair T4 + down T4 **bit-exato** + bridge
`ds4_gpu_qwen_moe_q8_0_t4_batch_tensor` no batch TP-EP.  Bench M64
32,94→20,79 ms (1,585×); paridade Qwen batch-only **15509/0** com
`diff=0`; E2E prefill **11,93–12,15→14,33 t/s (+19–20%)**, geração
inalterada e stdout md5 `34ce421f…` idêntico ao baseline.  Default com
kill switch `DS4_QWEN_MOE_Q8_T4=0`.  Bug de integração encontrado e
corrigido: grade do down com 4 rows/WG vs `(n_embd+127)/128` (só 80/2560
linhas escritas; paridade mascarada por valores velhos) — lição: teste de
escrita ausente precisa zerar a saída antes.

### 10.5 #5 PLE — medida e fechada

A/B (default vs `DS4_QWEN_PLE_FADVISE=0` vs `_GROUP=1`, 2 runs/braço):
geração 5,86/5,885/5,86 t/s (**≤0,5%**), stdout idêntico.  O fadvise por
linha custa 9,5–12,5 ms/call, mas removê-lo só desloca o I/O para o wait
do pread (total 9,3 líder / 2,6 worker) e o stage está escondido atrás do
worker (líder) e do GPU (worker); `batch_ple` = 0,08% do coarse PF.
Condição do audit ("staging exposto") não se verifica no par atual.
Opcional para o par homogêneo/servidor: reader bounded/pool sem fadvise,
depois de hit-rate de linhas/páginas.

### 10.6 #3 Qwen GDN/QSA por heads — etapa 2 (histórico; promoção final no §10.10/§10.11)

> **ATUALIZAÇÃO 2026-10-10**: o prefill GDN/QSA e o decode QSA M=1 foram
> promovidos a default (v. §10.10 e §10.11); o texto abaixo é o registro
> histórico da etapa 2.

Perfil pós-T4 re-ranqueou: **GDN+QSA = 1409,6 ms/M64 no worker (31,8%)**
e 372,6 no líder; no decode, GDN ≈ 23,6 L / 45,3 W ms/token.

**Etapa 1 (concluída, opt-in)**: braço Q8_0×F32 do ssm_out K-slice +
**4 bugs de geometria do split legado corrigidos** (que só valia para
`owned <= qk_heads`): `heads_per_block` min→gcd (16→8, 3 blocos), q/k com
o mesmo ponteiro no frontend (K lido do Q), `z` sem janela por bloco,
v/decay/beta com offset local em buffers globais (rank 1 lia heads
errados).  Depois dos fixes: ON×ON determinístico; **OFF×ON 16/16 tokens,
top8 8/8, drift 0,174**; decode **+1,69%** (5,625→5,72 t/s).

**Etapa 2 (2026-10-09, DONE no decode / prefill opt-in)**: artefato
[stage2.txt](../audits/artifacts/qwen-gdn-split2-20261009/stage2.txt) e
`docs/audits/artifacts/qwen-gdn-split2-20261009/`.  Decode: row-split das
projeções QKV (V; Q/K replicados), z, alpha/beta e do conv por janela de
heads, reutilizando o gate ATTN; conv ganhou
`ds4_gpu_qwen_gdn_conv_window_tensor`; projeções ganharam o row-window
`qwen_vulkan_gdn_project_rows`.  **A/B no par: 5,665 → 6,175 t/s (+8,8%)**,
prefill neutro, stdout md5 idêntico nos 4 runs, ON×ON drift 0,000 e
OFF×ON 16/16 top8 8/8 drift 0,174; perfil longo +13,2% de geração.
**PROMOVIDO a default** (kill switch `DS4_QWEN_DENSE_GDN_SPLIT=0`);
aceite pós-promoção 6,08/6,12 vs 5,70/5,65 e 6,15 vs 5,61 no binário
final.  Gates novos: conv window 44/0, split window (persistente+col4 vs
full) 36/0; os 5 gates GDN verdes.

**Prefill (batch)**: implementado (recorrência com `head_base`/
`head_stride`/`qk_head_base` nos shaders decode/prefill/col4 + RMS;
ssm_out K-slice Q8_0 batched + gate por camada/chunk) e validado por
paridade, mas **opt-in** (`DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=1`): o A/B
E2E deu 0/3 OK com o split ON vs 2/2 OFF, todas as falhas na flake
COMMON-RISK do fast-RDMA (digest de rota MoE divergente, §6), que o
split agrava ao adicionar 36 exchanges por chunk.  O front-end batch
segue replicado (o row-split lá exige layout compacto por rank —
próximo passo).  O modo MTP `direct_banks` fica replicado e falha alto
com o split ativo.

**Etapa 3 (2026-10-09, DONE no prefill batched / opt-in)**: split QSA
12/24 query heads + K-window do output no grafo batched, com o KV cache
**full e replicado** (K/V/indexer replicados; só as query heads e a
output projection são particionadas) e o gate ATTN por camada/chunk.
Shaders de atenção batched ganharam `q_head_offset`/`kv_group`;
`attn_q` usa o row-window de 6144 linhas, a atenção roda com 12 heads e
`kv_group=12`, e o output usa o K-slice Q8_0 compacto (k_off 0/3072) +
exchange.  **Oráculo novo `tests/test_qsa_head_window`** (2 kernels):
janela vs replicado **bit-exato (0,000e+00)**; a ilha
`test_qsa_head_ownership` (decode split-K 12Q+1KV local) segue PASS.
**E2E no par: prefill 14,63 → 15,12 t/s (+3,7%)**, geração neutra;
perfil W: `qsa_proj_attn_q` 200→81 ms/M64 (**−60%**), QSA total
295→167 (−43%); a output projection só cai 11% (o kslice tiled é
limitado por banda de peso — um kslice toktile recuperaria ~25 ms/M64).
**Trajetória**: prompt curto OFF×ON **16/16 idênticos drift 0,000**;
longo ON×ON e OFF×OFF 16/16, OFF×ON primeira divergência no step 1 em
near-tie (m=0,14, drift pré 0,205).  **Opt-in**
(`DS4_QWEN_DENSE_QSA_SPLIT=1`), como o prefill do GDN, pela flake de
transporte (que atingiu ~50% dos runs nos dois braços).  **Decode M=1**
fica para a próxima etapa (janela de KV head no split-K raw + o mesmo
plumbing M=1; mecanismo já provado pela ilha).  Artefato:
`docs/audits/artifacts/qwen-qsa-split-20261009/qsa.txt` e
[HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md](../handoffs/HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md).

**Falta (etapa 3+)**: decode M=1 da QSA; kslice toktile da output;
requalificar o prefill do GDN; promoção final do conjunto (T3).

### 10.7 #6 Qwen PF router F32 token-tile — DONE/promovido (2026-10-09)

O mecanismo (GEMM F32 token-tiled `vk_matvec_f32_toktile.comp`, TM=8/16,
R=4, LDS) já estava qualificado/promovido no single-node desde
2026-09-12; a campanha integrou-o no bridge TP-EP: o router
`ffn_gate_inp` [2560→512] do `qwen_vulkan_moe_batch_tp` passou do matvec
F32 genérico para `ds4_gpu_matmul_f32_rows4_tensor` (toktile para
`n_tok>=16`, rows4 abaixo; mesma aritmética por lane/subgroupAdd ⇒
bit-exato).  A fronteira host (readback, top-k, remap, digest, gate)
ficou intacta.

**Resultados no par 50/50** (prompt 979 tok, 2 runs/braço): prefill
**14,22 → 14,63 t/s (+2,9%)**; o estágio `batch_moe` do líder cai
**~180 ms/chunk M64** (3923 → 3744 ms), consistente com o alvo do audit
(router ~139 ms/M64 L → ~40).  Geração neutra.  Kill switch
`DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0` (rows4 baseline).
Caveat: a flake do §6 derrubou 3 de 6 runs; o A/B usa os válidos.
Artefato: `docs/audits/artifacts/qwen-router-t4-20261009/t4.txt`;
handoff [HANDOFF-2026-10-09-qwen-router-t4-tp.md](../handoffs/HANDOFF-2026-10-09-qwen-router-t4-tp.md).

### 10.8 Ordem de execução restante (para completar o audit)

1. **#3 etapa 2**: QKV/control/conv row-split por heads — **DONE no
   decode** (promovido, +8,8%); prefill implementado/paridade OK e
   **PROMOVIDO em 2026-10-10** (+1,98%) após o fechamento da flake.
2. **#3 etapa 3**: QSA 12/24 + 1/2 KV — **DONE/PROMOVIDO no prefill
   batched** (+2,36%; combo GDN+QSA +4,88%, oráculo bit-exato); decode
   M=1 **promovido em 2026-10-10** (ver §10.11).
3. **#3 etapa 4**: qualificação/promoção — decode GDN promovido;
   prefill GDN/QSA **promovidos (T3 DONE, 2026-10-10)**; **QSA decode
   M=1 promovido (2026-10-10, +6,6%)**.
4. **#6**: router F32 token-tile — **DONE/promovido** (bit-exato, +2,9%
   prefill no par; ver §10.7).
5. **#4 restante**: metadata words — **DONE/promovido** (−11% bench,
   +5,9% prefill E2E bit-exato); NR4/T4 medido e descartado (não
   bit-exato e sem ganho com as words); T8 condição de ocupação não
   atendida (ver §10.3).
6. **#5 (condicional)**: reader bounded sem fadvise no par
   homogêneo/servidor — **não aplicável/medido** (o par atual é
   TEMP-HW-IMBALANCE e o stage está escondido; §10.5 fechou o A/B do
   par com ≤0,5%).
7. Consolidar: **resumo final no §10.9** + RESUME.

Critérios: preservar 50/50, kernels portáveis ao par 8700G/8000,
bit-exatidão quando possível, fila destacada, Xorg, admissão real,
guards 82 GiB/5000 MiB, drenagem dos dois ranks, nada commitado sem
pedido do usuário.

### 10.9 Resumo consolidado da execução (2026-10-09)

Execução contínua da ordem do §8 em 2026-10-08/09, uma tarefa por vez,
com documentação a cada etapa (protocolo do
[PROMPT-2026-10-09-audit-completo.md](../handoffs/PROMPT-2026-10-09-audit-completo.md)).
**Binário final `8f14011e7f4f419a` (líder+worker)**; nada commitado;
ambos os ranks drenados; Xorg vivo.

| # | campanha | estado final | resultado principal |
|---|---|---|---|
| 1 | DS Q4 M1 Q8_K packed/DP4 | DONE, default ON | 1,51→6,29 t/s (4,17×) |
| 2 | Qwen Q8 batch T4 expert-major | DONE, default ON | bench 1,585×; prefill +19–20% |
| 3 | Qwen GDN/QSA por heads | **TODAS as etapas DONE/promovidas** (2026-10-10) | **GDN decode +8,8%**; **GDN prefill +1,98%**; **QSA prefill +2,36%** (combo +4,88%); **QSA decode M=1 +6,6%**; oráculos bit-exatos |
| 4 | DS Q4 batch escala/metadata/geometry | **DONE** | escala +11,6%; **words −11% bench / +5,9% prefill E2E bit-exato**; NR4 descartado; T8 não aplicável |
| 5 | PLE reader/staging | MEDIDA e FECHADA | ≤0,5%, sem ganho no par atual |
| 6 | Qwen PF router F32 token-tile | **DONE, default ON** | prefill **+2,9%**; MoE líder −180 ms/M64 |
| 7 | DS gate release/retomada | MEDIDA e FECHADA | sem alavanca causal |

**Mudanças promovidas (default ON, binário da T3 `d796ea62645c0a1d`; final vigente `ba35171820dae879`
L+W):** split GDN etapa 2 no decode (`DS4_QWEN_DENSE_GDN_SPLIT=0`), split
GDN no prefill (`DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=0`), split QSA 12/24 no
prefill batched (`DS4_QWEN_DENSE_QSA_SPLIT=0`), **split QSA M=1 no decode
(`DS4_QWEN_DENSE_QSA_SPLIT_DECODE=0`)**, metadata words Q4_K (sem
switch), router F32 token-tile no bridge TP-EP
(`DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0`).  A flake de digest do §6
foi fechada como **RAM do líder** (ver §10.10) e não bloqueia mais nada.

**Pendências explícitas:** (a) kslice toktile da output QSA (~25 ms/M64 W)
— o QSA decode M=1 foi concluído/promovido (§10.11); (b) requalificação
pós-flake do prefill GDN/QSA — **feita** na T3 (24/24 e +4,88% combo);
(c) front-end batch do GDN row-split (exige layout compacto por rank);
(d) T8 do Q4_K (condição de ocupação não atendida).

**Handoffs 2026-10-09:**
[HANDOFF-2026-10-09-qwen-gdn-split-etapa2.md](../handoffs/HANDOFF-2026-10-09-qwen-gdn-split-etapa2.md),
[HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md](../handoffs/HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md),
[HANDOFF-2026-10-09-deepseek-q4k-metadata-words.md](../handoffs/HANDOFF-2026-10-09-deepseek-q4k-metadata-words.md),
[HANDOFF-2026-10-09-qwen-router-t4-tp.md](../handoffs/HANDOFF-2026-10-09-qwen-router-t4-tp.md).
**Evidências:** `docs/audits/artifacts/qwen-gdn-split2-20261009/`
(`stage1.txt`, `stage2.txt`, `qsa-analysis.txt`, runs/filas),
`docs/audits/artifacts/deepseek-q4k-words-20261009/` (`words.txt`,
runs/filas), `docs/audits/artifacts/qwen-router-t4-20261009/` (`t4.txt`,
runs/filas), e os artefatos das campanhas 1/2/5 já citados no §10.

### 10.10 Fechamento da flake de route-digest e T3 (2026-10-09/10)

**Causa raiz da COMMON-RISK do §6 = corrupção transiente de 1 bit na RAM
do líder** (8700G/EXPO 8000), **não software**.  `memtest_stress.sh`
reproduziu: 2 erros/~128 TiB (bit 30) e um ajuste intermediário piorou
para 9 erros/~129 TiB (bits 29/61/47); bits variando de posição ⇒
sinalização marginal.  Worker 8500G limpo em ~172+ TiB.  Com a RAM a
**7800 MT/s**, o mesmo teste passou **~326 TiB sem 1 erro** (gate ≥300
TiB).  A instrumentação (route trace + checksums in-stream kinds 5–12)
mostrou IDs de rota idênticos, `kind 6` bit-exato e `kind 8` já
diferente, merge do MoE (kind 12) byte-exato e digests espelhados ⇒
corrupção local de dado, transporte/QSA-batched/HC/nobarriers
inocentados.  Evidência:
`docs/audits/artifacts/qwen-routeflake-20261009/memtest/RESULTADO.txt`.

**Bateria de aceitação** (binário `69b02a890ab51666` L+W, prompt 979 tok,
admissão real, guard ligado): 2 baterias de 4 runs por braço (base,
`DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=1`, `DS4_QWEN_DENSE_QSA_SPLIT=1`)
intercalados = **24/24 rc=0**, 0 header-guard/desync/timeout,
`ring_delta=0/0`, dmesg sem reset; md5 base 8/8 `34ce421f…` (baseline
oficial) e gdn/qsa 8/8 `8287c62a…`.  Artefato
`docs/audits/artifacts/qwen-accept-20261009/ACCEPT.txt`.

**T3 (etapas 3 + promoção) DONE**: A/B pré-promoção combo 15,49 vs base
14,77 t/s (**+4,88%**), md5 4/4; isolados QSA +2,36% (t=6,17) e GDN
+1,98% (t=4,36), n=8/braço.  Defaults flipados para ON com kill switch
`=0` em `ds4.c` (`DS4_QWEN_DENSE_QSA_SPLIT` e
`DS4_QWEN_DENSE_GDN_SPLIT_PREFILL`; QSA entrou na allowlist de flags).
Pós-promoção: default 15,50 t/s md5 `8287c62a…`; kill switches 14,74 t/s
md5 `34ce421f…`; 8/8 OK, ring 0/0.  **Binário final `ce3818e96353a3c1`
L+W**, nada commitado.  Auditoria §8 executada até T3; **T7
(consolidação) e QSA decode M=1** ficam para a próxima sessão, junto com
kslice toktile da output QSA e o front-end batch do GDN row-split.


### 10.11 QSA decode M=1 (etapa 4, T3+) — PROMOVIDO (2026-10-10)

Kernel `vk_qwen_attention_indexed_tiled_raw_splitk.comp` estendido com
`kv_head_base`/`kv_heads_total` (janela local 12Q+1KV lendo o cache full
`[slot][n_kv][HD]`); API `ds4_gpu_qwen_attention_indexed_tiled_raw_splitk_tensor`
estendida; ilha `test_qsa_head_ownership` com prova
`attention_window_fullcache` bit-exata (0,000e+00 em sel=64/512/2017).
Plumbing M=1 em `qwen_vulkan_full_attention_device`: Q row-window,
split_q_gate/norm/RoPE 12 heads, raw split-K com KV head local, epílogo
12 heads, output Q8_0 K-window + ATTN gate; K/V + cache full/replicados.
**A/B (gen 32, 3+3 intercalado)**: 6,657 vs 6,243 t/s (**+6,6%**),
md5 idêntico, 6/6 OK.  **Promovido a default** (kill
`DS4_QWEN_DENSE_QSA_SPLIT_DECODE=0`); pós-promoção 32/32 tokens,
top8 8/8, max|dlogit| 0,518 (limite 1,5), 6/6 OK.  Binário
`d796ea62645c0a1d` L+W.  Artefato
`docs/audits/artifacts/qwen-qsa-decode-20261010/RESULTADO.txt`.


### 10.12 Resumo final consolidado (2026-10-10) — T7

**Binário final `ba35171820dae879` (líder+worker), nada commitado.**
Xorg vivo, admissão real, 50/50, zero ring resets nas campanhas finais.
A flake COMMON-RISK do §6 foi fechada como **RAM do líder** (memtest:
2–9 erros/h a 8000 MT/s, ~326 TiB limpos a 7800; worker limpo em ~172+
TiB) — ver §10.10 e `docs/audits/artifacts/qwen-routeflake-20261009/memtest/RESULTADO.txt`.

| # | campanha | estado | resultado principal | kill switch |
|---|---|---|---|---|
| 1 | DS Q4 M1 Q8_K packed/DP4 | DONE default ON | 1,51→6,29 t/s (4,17×) | — |
| 2 | Qwen Q8 batch T4 expert-major | DONE default ON | bench 1,585×; prefill +19–20% | `DS4_QWEN_MOE_Q8_T4=0` |
| 3 | Qwen GDN/QSA por heads | **DONE, 4 etapas promovidas** | GDN decode +8,8%; GDN prefill +1,98%; QSA prefill +2,36% (combo +4,88%); QSA decode M=1 +6,6% | `DS4_QWEN_DENSE_GDN_SPLIT=0`, `DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=0`, `DS4_QWEN_DENSE_QSA_SPLIT=0`, `DS4_QWEN_DENSE_QSA_SPLIT_DECODE=0` |
| 4 | DS Q4 batch escala/metadata/geometry | DONE default ON | escala +11,6%; words −11% bench / +5,9% prefill E2E | — |
| 5 | PLE reader/staging | medida/fechada | ≤0,5%, sem ganho no par atual | — |
| 6 | Qwen PF router F32 token-tile | DONE default ON | prefill +2,9%; MoE líder −180 ms/M64 | `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0` |
| 7 | DS gate release/retomada | medida/fechada | sem alavanca causal | — |

**Qualificação numérica final:** aceitação Qwen TP (base + GDN-prefill +
QSA-prefill) **24/24** com zero digest/desync/timeout, `ring_delta=0/0`,
md5 determinístico por braço (base = baseline oficial `34ce421f…`); QSA
decode M=1 pós-promoção com trajetória **32/32 tokens, top8 8/8,
max|dlogit| 0,518** (limite 1,5), 6/6 OK.

**Hashes (16, vigentes):** `ds4`=`ba35171820dae879`;
`ds4.c`=`aa4ecfd6d0998b80`; `ds4_vulkan.c`=`49a19bac9884dabd`;
`ds4_gpu.h`=`9acb9db21450d700`; `ds4_tp.c`=`72cc831a5a46dd07`;
`vk_qwen_attention_indexed_tiled_raw_splitk.comp`=`7438f17f381857b6`;
`vk_matvec_q8_0_kslice_toktile.comp`=`681c2773aca9d2cb`;
`tests/test_qsa_head_ownership.c`=`6062c9a4155dfb2f`.

**Pendências explícitas (fora do escopo desta auditoria):**
1. T8 do Q4_K (condição de ocupação não atendida).

**Extras pós-T7:** o kslice toktile da output QSA (pendência 1 original)
foi implementado e promovido em 2026-10-10 — +1,00% prefill (t=5,29),
bit-exato no `test_kslice`; binário `6a50a78e777142ef`; kill switch
`DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE=0`; artefato
`docs/audits/artifacts/qwen-kslice-toktile-20261010/RESULTADO.txt`.
O front-end batch do GDN row-split (pendência 2) também foi implementado e
**promovido** em 2026-10-10: +9,3% prefill (4+4/4+4 intercalado),
trajetória bit-exata (32/32, max|dlogit| 0,000), 18/19 runs ON OK (1
falha = canário conhecido de RAM); binário `ba35171820dae879`; kill switch
`DS4_QWEN_DENSE_GDN_SPLIT_FRONTEND=0`; artefato
`docs/audits/artifacts/qwen-gdn-fe-20261010/RESULTADO.txt`.
