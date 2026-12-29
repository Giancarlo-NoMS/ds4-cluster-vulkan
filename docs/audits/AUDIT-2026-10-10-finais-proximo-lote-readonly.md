# Quants finais no cluster — auditoria do próximo lote

Data: 2026-10-10. Escopo: **DeepSeek V4 Flash 0731 Q4_K nos experts** e
**Qwen3.8 Flash Next Q8_0 + PLE**, EP/RDMA, **50/50**. Documento para
implementação futura; nenhuma alteração de código, build ou default nesta
auditoria. Binário vigente, confirmado nos dois ranks: `ba35171820dae879`.

**Decisão:** há oportunidades adicionais de prefill. O próximo lote deve
atacar (1) os acessos/reuso do MoE Q8 do Qwen, (2) o GEMM F16 batched do
DeepSeek e (3) o trabalho mascarado da atenção coopmat do DeepSeek; depois,
(4) liberar batch físico maior do Qwen com fragmentação correta e (5)
resolver suas caudas. Coopmat inteiro para Q4_K merece um protótipo
condicional; coopmat F16 nos dense Q8 do Qwen exige uma campanha numérica
própria. **Não promover WMMA indiscriminadamente nem repetir o T8/NR4 já
descartado.** Ganhos E2E desses novos candidatos continuam por demonstrar.

## 1. Referência usada e o que já foi concluído

O [audit de 07/10](AUDIT-2026-10-07-finais-performance-readonly.md), em
especial §10.12, é a referência do primeiro lote. Esta auditoria inclui os
extras pós-T7: K-slice token-tile da QSA e front-end GDN batch dividido.
Os percentuais das campanhas anteriores têm baselines distintos; não se
somam para prever o ganho do próximo lote.

| Família | Estado efetivo auditado | Evidência anterior |
|---|---|---|
| DS experts M=1 | Q4_K × Q8_K, DP4, metadata em words | geração 1,51→6,29 t/s; words aceleraram também M=1 |
| DS experts prefill | gather/rowlists, T4/NR8, DP4, escala inteira fatorada, metadata em words | prefill 26,43→29,50→30,97 t/s nas campanhas correspondentes |
| DS dense/atenção PF | dense Q8 e atenção coopmat ativos no TP; raw de ring linearizado | herança qualificada de setembro, presente nos perfis dos finais |
| Qwen experts PF | Q8_0 × **F32 direto**, expert-major T4, pair gate/up, down tiled, reduce na ordem dos slots | bench 32,94→20,79 ms; PF +19–20% |
| Qwen dense | GDN e QSA por heads, output K-slice + gate; GDN front-end V/z dividido | combo PF +4,88%; front-end adicional +9,3% |
| Qwen QSA output PF | K-slice token-tile Q8_0 | +1,00% PF; bit-exato |
| Qwen router PF | F32 token-tile também no bridge TP | +2,9% PF |
| Qwen PLE / DS release de gate | medidos e fechados | nenhuma alavanca causal E2E demonstrada |

Controle mais recente do **binário vigente**, Qwen, prompt chat 979 tokens,
gen16/ctx2048: default **17,22–17,30 t/s PF** e **6,84–6,91 t/s geração**,
4/4 OK; kill do front-end **15,72–15,86 t/s**. Fonte:
[runs6 da promoção](artifacts/qwen-gdn-fe-20261010/runs6/).
DeepSeek 30,97 t/s é a referência da campanha words, em binário anterior
com o mesmo caminho DS; **não houve novo baseline DS no binário vigente**.

Hardware da campanha: líder 8700G; worker provisório 8500G, ambos 96 GB.
A referência documental exige RAM do líder a **7800 MT/s**, após a causa
raiz de corrupção a 8000. Não foram alterados nem revalidados clocks nesta
sessão. Não transformar a espera pelo worker em defeito de rede nem ajustar
o split para compensá-lo. Mecanismos devem servir ao futuro par homogêneo.

## 2. Método e limites de evidência

Foram inspecionados os seletores, wrappers e shaders atuais, os resultados
do primeiro lote, as rotas capturadas em 07/10 e os **perfis corretos do
front-end GDN de 10/10**. O protótipo anterior `fe-on-1`, que produzia
estado incorreto, foi excluído: o perfil adotado vem de `runs4/fe3-on-*`,
binário `de5b11ceec4bcd8a`, com front-end explicitamente ligado, stdout
`8287c62a…` e admissão real. São **3 runs OK, 45 chunks M64 por rank**;
`fe3-on-3` é FAIL e não entra nas médias. Essa implementação corresponde
ao default promovido; isso não torna seus tempos uma nova medição do
binário final.

Novo experimento: três labels do **microbenchmark M17 existente**, via
`vk-queue.sh --detach`, sem carregar GGUF. Artefatos em
[final-performance-next-20261010](artifacts/final-performance-next-20261010/):

- [offline-analysis.json](artifacts/final-performance-next-20261010/offline-analysis.json)
  e [offline-summary.txt](artifacts/final-performance-next-20261010/offline-summary.txt):
  perfis por rank/chunk e recálculo de tiles das rotas reais;
- [queue-micro.queue](artifacts/final-performance-next-20261010/queue-micro.queue),
  `state-micro/`, [micro-summary.json](artifacts/final-performance-next-20261010/micro-summary.json):
  parâmetros, logs, guards e resultados do M17;
- `hashes-before.json`, `hashes-after.json` e
  [VERIFICACAO.txt](artifacts/final-performance-next-20261010/VERIFICACAO.txt):
  **319 hashes de fontes, shaders e executáveis iguais antes/depois**.

Os tempos M17 são medianas de **5 submits com espera**, medidos pelo
relógio host. O braço CM inclui a conversão do cache comprimido F32→F16;
não são timestamps GPU puros. Os três labels passaram com rc0, zero
não-finitos, guards 82 GiB/5000 MiB e sem fault GPU registrado no postrun.
Pico observado ≤197.263.360 B de GTT, mínimo MemAvailable ≥89729 MiB.
Não houve reconstrução de executáveis nem alterações de pesos, serviços
ou transporte. Nenhum modelo foi executado nesta sessão.

Os perfis coarse abrangem gates e podem conter GPU ociosa. `scope=child`
nunca se soma de novo a `scope=top`. O TS assíncrono do Qwen continua com
a limitação de retenção descrita no audit anterior; rollback síncrono não
serve como autoridade E2E. Campos de profiling cujo nome cita Q5/Q6 não
identificam o quant final: o inventário de tensores confirma Q8_0 nesses
alvos. Roofline usa bytes lógicos e não mede tráfego DRAM real.

## 3. O que o perfil pós-lote muda no ranking

### 3.1 Qwen: compute e espera precisam de atribuição separada

Médias dos **45 chunks completos M64**, ms/chunk; tail19 separado:

| Escopo | Líder | Worker | Interpretação |
|---|---:|---:|---|
| soma top | 3635,7 | 3637,8 | intervalo coarse; não soma de kernels ativos |
| `batch_moe` | 2541,3 | 2437,8 | ~67–70% do intervalo, inclui fronteira host, gates e shared |
| GDN total | 692,9 | 624,3 | inclui output e gate |
| QKV projection | 75,3 | 276,5 | compute do front-end ainda relevante no worker |
| control `attn_gate`/z | 30,8 | 117,7 | Q8_0 final, metade das linhas por rank |
| GDN recurrence | 29,2 | 86,4 | col4/persistente, estado em ordem de tokens |
| GDN ssm_out | **551,8** | **134,1** | **inclui exchange**; 551,8 não é tempo puro de GEMM |
| QSA total | 232,5 | 215,8 | custo cresce com a posição do chunk |
| QSA `attn_q` | 21,7 | 79,9 | janela Q de 12 heads |
| QSA attention | 23,2 | 70,9 | consumidor H4; não o WMMA antigo |
| QSA output projection | **179,0** | **43,9** | **inclui exchange**; atenção não é o único predecessor da espera |
| HC attn + FFN | 150,5 | 329,0 | replicado; projeções Q8 token-tile |
| shared gate/up | 18,7 | 78,2 | já dividido; outro candidato a reuso regular |
| shared down | 6,7 | 24,7 | já dividido |

O código delimita `batch_gdn_ssm_out` incluindo
`qwen_vulkan_gdn_ssm_out_tp_exchange`; a QSA faz o mesmo com
`qwen_vulkan_attn_output_tp_exchange`. Portanto **não usar a metade dos
551,8 + 179,0 ms do líder como economia de kernels**. Isso recompensaria
uma campanha pelo tempo de espera que outro estágio determinou.
Referências: `ds4.c:63413` e `ds4.c:70002`.

O tail19 tem top ~1461/1464 ms L/W. Só a QSA ocupa **294,5/286,1 ms**,
apesar de o chunk ter menos de um terço das linhas de um M64. O seletor
ordered-batch e o split QSA exigem `M % 16 == 0`; M19 volta a projeções
e atenção token a token. É uma oportunidade real, mas remover **toda** a
QSA desse tail teria teto de apenas ~0,52% do PF deste prompt de 979
tokens. Caudas pesam mais em prompts curtos e turnos incrementais.

### 3.2 Rotas: T8 e WMMA precisam de seletor híbrido

DeepSeek: reconstrução dos arquivos `routes-ds/*.i32` do audit de 07/10,
todos os 43 layers, dois chunks M512 por rank; estatística de rotas, não
nova medição do modelo pós-otimização.

| M512 real | L | W |
|---|---:|---:|
| assignments owned | 138538 | 125654 |
| tiles T4 | 37835 | 34619 |
| tiles T8 | 21284 | 19725 |
| tiles T16 | 13268 | 12555 |
| preenchimento T4 / T8 / T16 | 91,54 / 81,36 / 65,26% | 90,74 / 79,63 / 62,55% |
| assignments em experts com ≥16 entradas/chunk | **80,36%** | **78,20%** |

T8 eliminaria **43,75/43,02% das leituras lógicas por tile** no M512;
isso não demonstra a mesma redução de DRAM ou tempo. O Q4 NR8/T4 já tem
pressão alta de VGPR, e NR4/T4 não somou ganho às words e mudou o atrator.
**T8 com a mesma estrutura e o dobro de acumuladores continua descartado.**
Uma organização diferente, com faixa grande/cauda separadas, tem
justificativa: ~80% dos assignments chegam a experts grandes, enquanto
no tail M11 **nenhum expert atinge 16 entradas**. Não despachar WMMA de
16 tokens para todos os experts e todas as caudas.

Qwen: os dumps `.selected.u32` disponíveis são o **último layer de cada
chunk**, conforme `qwen_debug_dump_batch_router` no fim do grafo, não um
histograma de todos os 48 layers. Os 13 snapshots M64 do run parcial
`qw-router-r2` mostram:

| Último layer, 13 chunks válidos | L | W |
|---|---:|---:|
| preenchimento T4 / T8 / T16 | 81,52 / 63,67 / 42,72% | 74,51 / 53,19 / 33,84% |
| redução de tiles T4→T8 | 35,98% | 29,97% |
| assignments em experts com ≥16 entradas | 62,20% | 60,21% |

A concentração oferece espaço para um híbrido, mas esse recorte **não
autoriza porcentagem global do MoE Qwen**. Capturar counts/offsets de
todos os layers no próximo baseline é parte da campanha Q1.

## 4. Inventário de coopmat: disponível não significa aplicável

| Alvo final | Caminho atual | Oportunidade/remarcação |
|---|---|---|
| DS dense Q8 PF regular | Q8→F16 por chamada + x→F16 + CM 16×64 | reduzir conversão/materialização; contrato F16 já qualificado |
| DS grouped output_a | conversão por grupo + CM strided, output_b normal | grupos/buffers já suportados; não propor integrar de novo |
| DS attention PF | CM em n_q≥16, HD512, ring/topk/cmask | podar blocos sem queries visíveis; depois avaliar custo das duas passadas |
| DS experts Q4 PF | T4 Q4_K×Q8_K DP4, **sem CM** | candidato INT8 WMMA, preservando escala/min por grupo32 |
| DS compressor/indexer F16 PF | GEMM SIMT tiled 2×32 | geometry com F32 preservado primeiro; CM F16 como comparação posterior |
| Qwen dense/shared/GDN Q8 PF | token-tile Q8×F32; K-slices específicas | default global CM é desligado para a família Qwen |
| Qwen experts Q8 PF | T4 Q8×F32 direto, selected BDA | CM INT8 exigiria quantizar ativações; outro contrato |
| Qwen QSA | H4 online, janela 12 heads, cache BF16 full/replicado | WMMA antigo exige offset=0 e kv_group=0; fica fora do split atual |
| GDN recorrência | col4/persistente, updates em ordem | não é GEMM comum; CM implica mudar a formulação recorrente |

O engine chama `ds4_gpu_set_q8_coopmat(family == DEEPSEEK4)`
(`ds4.c:20090`). O override global `DS4_VK_Q8_COOPMAT=1` pode habilitar
algumas projeções Qwen contíguas, mas **não é promoção qualificada do
Qwen final**; K-slices têm outro seletor. Q5/Q6 INT8-WMMA e IQ4 transient
WMMA da árvore não atendem automaticamente matrizes Q8_0 finais.

O [WMMA F16 shared-down antigo](../handoffs/HANDOFF-2026-09-07-qwen-wmma-prefill.md)
falhou o gate numérico e não deu ganho E2E. A
[atenção WMMA Qwen antiga](../handoffs/HANDOFF-2026-09-12-qwen-attention-wmma-dense.md)
foi 1,34× mais lenta que a referência daquela campanha; depois o H4 SIMT
foi promovido. Nenhum desses resultados é autorização para habilitar o
candidato no Qwen Q8 final, nem prova de impossibilidade de outro desenho.

## 5. Próximo lote recomendado, em ordem de execução

Antes dos candidatos, fazer **R0**: baseline/profile por modelo no binário
vigente, sem substituir o binário. Qwen: marcadores completos do corpo
T4, counts por layer e espera dos gates separados. DeepSeek: TS de PF
pós-words, shapes do F16 e buckets de atenção. Manter uma execução sem
profiling como autoridade. Essa coleta recalibra os tetos; não precisa
aguardar o par homogêneo para investigar mecanismos comuns.

| Ordem | ID | Campanha | Contrato pretendido | Por que entra |
|---:|---|---|---|---|
| 1 | Q1 | MoE Q8 T4: cargas/decode e reuso de ativações; híbrido T8 condicional | **F32 direto preservado** | maior massa restante do Qwen; evita nova quantização |
| 2 | D1 | GEMM F16 batched: RR/TR e hoist por shape | **F32 de ativação preservado** | família grande após o MoE otimizado; ainda 2×32 fixo |
| 3 | D2 | atenção CM: limite de visibilidade e blocos completamente mascarados | contrato do **CM atual** preservado | mecanismo verificado por código e M17 novo |
| 4 | Q2 | batch físico 128 com fragmentação dos gates e retenção dos splits | sem nova numérica de GEMM | remove limite estrutural; risco de transporte maior |
| 5 | Q3 | caudas QSA ordered/split + tiles adequados para pequenos M | sem padding de tokens reais/estado | cobertura incompleta; relevante em prompts curtos |
| condicional | D3 | Q4_K INT8-WMMA híbrido em experts grandes | Q8_K canônico, ordem float controlada | ~80% dos assignments M512 em experts ≥16 |
| condicional | Q4 | CM para dense Q8 Qwen, isolado por shape/window | **nova numérica a qualificar** | front-end regular grande; wrappers existem, qualificação não |
| posterior | D4 | conversão Q8→F16 por tile no dense CM | arredondamento do CM vigente | remove scratch DRAM; protótipo M30 já existe |

Os IDs são **rótulos deste plano**, não novas flags implementadas. Não há
ganho novo E2E medido em Q1–Q4/D1–D4. Alvos de microbenchmark abaixo são
critérios para decidir se integrar, não previsões de throughput.

### Q1 — melhorar o T4 Q8_0×F32, antes de trocar de contrato

Fontes: `ds4_vulkan.c:6227`, `ds4.c:65151`, shaders
`vk_qwen_moe_pair_q8_0_f32_t4.comp`,
`vk_qwen_moe_down_q8_0_f32_t4.comp`,
`vk_qwen_moe_tile_build_q8.comp`.

O T4 lê cada bloco de peso uma vez e o reutiliza para quatro entradas;
o loop interno ainda converte `qs[i]` para float dentro do loop de cada
entrada. **Confirmar primeiro na ISA se o compilador já faz o hoist**.
Se já fizer, essa subcampanha termina como nula. Se não:

1. Desenhar hoist explícito por pequeno pacote de elementos, reusando os
   floats de peso nos quatro acumuladores e mantendo a sequência dos
   32 produtos dentro de cada dot. Comparar pacote4/8 com referência.
2. Avaliar duas linhas por wave com o **mesmo lane→bloco**, para reusar x
   entre linhas. Medir VGPR/occupancy, tanto gate/up K2560→640 quanto down
   K640→2560. Não repetir o down row-per-lane rejeitado no primeiro lote.
3. Avaliar cargas compactas respeitando **stride34** do Q8_0: blocos
   alternam alinhamento de 2/4 bytes. Não reinterpretar todo endereço como
   `u32` alinhado. Planejar head/body/tail, provar bounds e medir ISA.
4. Somente depois, tile híbrido T8 para experts com contagem suficiente,
   T4/pequeno para tails. Tile-build, pair e down devem compartilhar a
   mesma geometria; `TILE_M=4` é constante nos três hoje.

Down K640 ocupa só 20/32 lanes no contrato atual. Preencher as outras
lanes alterando a distribuição do dot **altera a ordem F32**, não é uma
otimização automaticamente bit-exata. Lanes auxiliares para load/prefetch
são hipótese separada e também precisam demonstrar ganho.

O wrapper despacha grid.y pelo limite `n_pairs`, e os shaders retornam
quando tile_id≥tile_count. Há workgroups vazios. Dispatch indireto/count
compacto pode ser medido junto ao mecanismo; não fazer readback host do
count por camada só para reduzir o grid. O teto desse overhead deve ser
medido, não equiparado a todos os ms de `batch_moe`.

Gate de entrada: **≥10% no corpo do expert completo** como alvo de
engenharia, incluindo gather/tile-build/pair/SwiGLU/down/reduce nas rotas
reais M16/32/64/128 e caudas. Exigir memcmp T4-referência, IDs/weights
intactos, quantização de ativação ausente, slot remoto zero e weighted
reduce na mesma ordem. Só integrar vencedor que não comprometa recursos.

Coopmat F16/INT8 fica fora desta primeira etapa: F32 direto é parte do
contrato do quant final Qwen. Preservar gate/up, SwiGLU e down como uma
cadeia, evitando avaliar apenas um GEMM quente.

### D1 — F16 batched do DeepSeek: geometry antes de CM lossy

O PF final usa `ds4_gpu_matmul_f16_tensor` → `vk_matvec_f16_tiled.comp`,
**2 linhas ×32 tokens**, enquanto o fold HC F16×F16 tem seu próprio
toktile4×8 já promovido. São famílias diferentes; não integrar outra vez
o fold HC. Referência de código: `ds4_vulkan.c:10566–10645`.

Shapes elegíveis do inventário final: compressor gate/kv
4096→512/1024, indexer `attn_q_b` 1024→8192 e router 4096→256.
Separar os tempos por shape; HC16384→24 e projeções minúsculas não devem
herdar automaticamente a geometry dos grandes GEMMs.

Primeiro protótipo: tornar o tiled F16 parametrizável em RR/TR ou criar
variante do mesmo dot, com sweep RR2/3/4, TR8/16/32, hoist de pesos e
reuso de x entre linhas, mantendo F32 e a redução vigente. O mecanismo
Q8/BF16 de register tile é reusável; seus percentuais não são evidência
para F16. Alvo de engenharia: **≥15% no agregado F16 elegível**.

Depois comparar CM F16, se necessário: pesos já são F16, mas a entrada
F32 passaria a F16. Somar conversão + GEMM e qualificar logits/rotas;
matriz de pesos F16 não significa operação atualmente F16×F16. Não
arredondar compressor/indexer sem validar a seleção top-k e o estado KV.

Teto histórico, **anterior às words**: F16 tiled 849 ms/M512 L e 2600 W;
dense CM 1189/2782, atenção CM 194/723. Economia hipotética de 15% do
F16 seria 127/390 ms por M512. Recalcular com R0: esses números não são
percentuais garantidos do wall pós-lote, nem previsão do par homogêneo.

### D2 — evitar computar keys invisíveis dentro do CM DeepSeek

Achado confirmado em `vk_attn_prefill_cm.comp:294`: o número de blocos
comprimidos é `ceil(n_comp/16)`, independentemente de `comp_hi` de cada
query. A visibilidade e a lista top-k são aplicadas depois do QK. Raw já
usa a união das janelas; compressed ainda percorre todo o prefixo
armazenado nas duas passadas.

Experimento novo M17: NQ256, 64 heads, HD512, raw128, window128, ratio4,
cache comprimido F32, pos0=0 ou2048. NC é controlado pelo env; a string
do harness imprime **“128raw+512c” mesmo com NC64**, por literal fixo.
Parâmetros da fila e linha de conversão são a autoridade.

| Fixture | NC | máximo comprimido visível | tiled ms | CM+conversão ms |
|---|---:|---:|---:|---:|
| início pos0=0 | 512 | 64 | 22,091 | **11,462** |
| início pos0=0, prefixo físico reduzido | 64 | 64 | 22,130 | **3,146** |
| continuação pos0=2048 | 512 | 512 | 109,660 | **9,958** |

A redução da fixture inicial preserva as chaves causalmente visíveis;
os witnesses do oráculo impressos e os erros integrais contra tiled são
iguais nos dois braços iniciais: max_abs1,715e-4, RMS1,479e-5,
zero não-finitos. **Não há memcmp integral entre processos**, nem kernel
novo: 11,462→3,146 ms (3,64×, −72,6%) mede uma sensibilidade ao NC físico,
não uma otimização implementada. O tiled fica igual porque já poda essas
keys. Esse é um mecanismo suficiente para abrir D2.

Implementação proposta, em passos independentes:

1. No regime sem top-k/cmask, calcular no WG o maior `comp_hi` das queries
   válidas e limitar a travessia a `ceil(max_hi/16)`. Queries de cauda não
   entram na união. Preservar máscaras individuais no último bloco.
2. No wrapper, limitar também a conversão F32→F16 ao máximo prefixo
   necessário do chunk, com padding zero até16. Guardar stride original
   quando há cmask; **não reduzir n_comp sem ajustar a ABI da máscara**.
3. Com top-k/cmask, pular um bloco só se nenhuma query válida o usa. Medir
   custo de produzir bitmap/união; top-k por query pode preencher quase
   todos os blocos do grupo. Preferir salto por bloco ascendente; gather
   de IDs individuais pode mudar o agrupamento do PV.

Gate esperado contra **CM atual**, além do oráculo FP32: determinismo e
memcmp se a ordem das operações válidas ficar idêntica. Não assumir
exatidão por remover blocos: validar atualização de softmax, padding,
barreiras, sink e stores. Casos obrigatórios: zero raw/comp visível,
caudas1/15/17, nblk ímpar, raw de ring, visibilidade ratio4/128, cmask
positivo/negativo e top-k não contíguo. O bug histórico de barreira em
nblk ímpar precisa continuar coberto.

O modelo normalmente já passa um prefixo comprimido limitado ao chunk;
a fixture NC512 no início maximiza o desperdício e **não é shape E2E
medido do prompt final**. O ganho real vem da diferença entre o limite
do chunk e o limite de cada tile de16 queries, e de contextos indexed
esparsos. Portanto D2 tem evidência forte de mecanismo e teto E2E ainda
pequeno/incerto. No perfil antigo L, remover atenção CM inteira teria
teto~1% do wall; atualizar esse teto depois das words.

Só depois de D2 considerar CM online de passada única, tile64 de keys e
alteração da divisão das 512 dimensões. Hoje o CM tem dois QK e alta
pressão de registros; passada única exige rescale do acumulador e muda
o contrato de redução. Isso é pesquisa posterior, não extensão bit-exata
da poda. Long-context precisa de profiling próprio.

### Q2 — batch128 depende de fragmentação, não de uma flag maior

O TP fixa auto-cap64 (`ds4.c:56026`). O override numérico aceita até128,
mas o gate fast tem mensagem máxima **1 MiB**, 64 rows e ring4
(`ds4_tp.c:1069`); cada row Qwen tem **10240 B**, mais header por mensagem.
M64 leva655360 B; M128 leva**1310720 B**, antes do header.

`qwen_vulkan_tp_dense_gate_transport_ready` rejeita `cap>fast_rows`,
mensagem maior que1MiB e ring que não caiba no slab. **Aumentar
FAST_MAX_ROWS para128 sozinho não resolve o limite de mensagem.**
M128 pode desligar os splits densos ou cair em caminho conservador;
compará-lo assim a M64 misturaria batch, transporte e compute replicado.

Proposta: manter compute M128 e fragmentar o payload em duas mensagens
de64, com header completo e offset/rows por fragmento, ring e slab
dimensionados/negociados. Reduzir apenas depois de receber todos os
fragmentos, antes da próxima camada dependente. Preservar digest,
epoch/seq/role e ownership; erros não podem consumir payload parcial.

O wire de ativação por token não cai com M128; caem o número de
rounds/handshakes por layer e o número de batches de compute. Experts
podem reaproveitar pesos entre mais assignments. A contagem de gates
não fornece economia temporal por si só. Comparar M32/64/128 com os
mesmos splits ativos, counts/tilefill e relógios completos, incluindo
warmup e cauda. Usar primeiro a infra já prevista de fragments/limits;
não abrir protocolo paralelo apenas para essa campanha.

Aceitação: transporte fragmentado validado por testes de ordem/cauda/
mismatch, traj same-arm e cross-arm, profiles completos, ring_delta0/0.
E2E ≥2% sustentado como alvo de campanha; se ganho≤ruído, manter cap64.
Prompts curtos, longos e incrementais: GDN não é independente da
segmentação de tokens, portanto repetir comparação de estado final.

### Q3 — caudas sem regressar ao QSA token a token

`qwen_vulkan_qsa_ordered_selector_eligible` e
`qwen_vulkan_qsa_head_split_enabled` exigem M16..128 e múltiplo de16.
No prompt atual a cauda M19 perde o caminho batched/split QSA. O GDN tem
outros seletores; não presumir que toda a cauda perde também seu split.

Implementar primeiro o suporte a **M arbitrário válido** no ordered
selector/attention e na janela QSA: dispatch arredondado, guards por row,
buffers dimensionados, cache-write apenas para tokens reais. Kernels
já possuem bounds, mas é necessário provar o grafo inteiro e os gates.
Alternativa de fallback: prefixo16 + cauda3, com offset/position
corretos; isso muda os limites da recorrência GDN se aplicado ao grafo
inteiro e exige validação independente.

Não preencher a sequência com tokens fictícios para usar WMMA ou split:
eles alterariam estado/cache/PLE. Caudas de materialização podem ser
zeradas em scratch, sem avançar tokens do modelo. Cobrir M1/2/3/7/11/
15/16/17/19/31/33/63/65, sobretudo continuação e REPL. Dense/shared
K-slice em M<32 ainda usa variantes próprias; medir selector pequeno-M
se o perfil demonstrar custo. A campanha vale pela cobertura e por
prompts curtos; no PF longo atual o teto é restrito.

## 6. Pesquisa condicional com coopmat

### D3 — INT8 WMMA para Q4_K×Q8_K, com experts grandes

Esta é a melhor hipótese de **CM novo nos experts DeepSeek**. Q4 usa
nibbles0..15; Q8_K usa int8. Operando UINT8×SINT8→SINT32 serve ao dot
inteiro, se a propriedade for confirmada no dispositivo. Não passar
os bytes Q4 diretamente como uma matriz INT8.

Preservar a matemática por bloco256:

`isum = Σ_g scale[g] × dot32(q4[g], q8[g])`

`summs = Σ_g min[g] × (bsums[2g] + bsums[2g+1])`

`float_contrib = (xd × wd) × isum − (xd × wmin) × summs`

Há oito grupos de32 por bloco256, com scales/min diferentes. **Não
somar K256 inteiro em WMMA e aplicar uma única escala.** Dois K16 por
grupo32 produzem um dot32 inteiro; aplicar sc/min e reduzir os grupos
em INT32 antes da escala float, respeitando a sequência de blocos e a
redução canônica do shader atual. Inteiros cabem no intervalo validado
do Q4 (grupo escalado≤3.870.720 em módulo).

Protótipo só down inicialmente, para controlar registros; gather de
mid quantizado em layout16×K para experts com ≥16 entradas, tail no
DP4 atual. Decodificar Q4 por tile em LDS/scratch bounded, conservar
Q8_K exato e route_weight uma vez. Comparar o custo integral de
gather/repack/decode/barriers/WMMA/store/combine com down DP4, e depois
estender ao pair se vencer. Não materializar todos os experts em INT8
ou F16 residentes.

A ISA e o footprint precisam demonstrar que esse desenho resolve a
pressão que inviabilizou T8 comum. Bit-exatidão contra DP4 é **objetivo
a provar**, não consequência automática da WMMA inteira: o epílogo
float e a ordem de redução podem mudar. Exigir oráculo Q4×Q8_K e E2E
antes de promoção. Se não houver economia integral≥10%, encerrar.

### Q4 — CM nas projeções regulares Q8 do Qwen

Priorizar, para ilha, janelas front-end QKV **2560→4096 Q/K** e
**2560→3072 V local**, z **2560→3072**, QSA Q **2560→6144** e output
compacto **3072→2560**. São GEMMs regulares com M64, weights maiores
e sem irregularidade de routing. Esses alvos continuam distintos do
MoE T4 e da recorrência.

F16 WMMA é viável pela geometria, mas introduz round de pesos
dequantizados e das ativações F32, além de outra ordem de acumulação.
Não usar “pesos Q8 têm8 bits” como prova de que todos os produtos
scale×int8 cabem exatamente em F16. INT8 WMMA requer uma quantização
de ativação que o contrato atual não faz. A camada final K640 do MoE
também não é múltiplo de256: floor(K/256) perderia128 elementos.

Primeira ilha deve usar pesos/ativações reais capturados e comparar:
toktile atual, CM+conversões, e memória extra fria/quente. Wrapper
por shape/window com flag própria, sem o override global que muda
várias famílias simultaneamente. Prefixo do input continua o mesmo
nos dois ranks e a soma parcial usa o gate vigente. Integrar apenas
um alvo por vez se passar trajetória/logits/estado GDN e digest.

O potencial principal é nas projeções front-end, não no kernel QSA
WMMA antigo nem em trocar GDN recorrente por GEMM. A atenção QSA H4
mantém interesse em contextos longos, mas seu custo médio atual L
23,2 ms/M64 é pequeno. Tune HG2/3/4/6 com **12 heads locais** antes
de redesenhar WMMA; grupo não pode atravessar a fronteira GQA.

### D4 — dense Q8 CM sem dequantizar matriz inteira a cada chamada

O caminho vigente de `ds4_gpu_matmul_q8_0_tensor` aloca scratch e grava
uma matriz F16 completa por chamada; output_a faz isso por grupo.
Isso já aparece como 166/576 ms/M512 L/W no perfil histórico. Cache
F16 integral de todas as matrizes é inadequado para a margem do DS.

**Já existe** `vk_matvec_q8_0_coopmat_tile.comp` no microbench M30:
decode Q8 por tile K128 em LDS, C16×16, pensado para verify2..6.
Não é integração do PF principal. Adaptar/reavaliar esse mecanismo
para C16×64 ou geometry16/32/64 tokens poderia remover writes/reads
globais de F16. Não transportar resultado da banda verify para M512.

Comparar memória/tempo de conversão **mais GEMM**, LDS/barriers/VGPR
e recarga de Q8 por token-tile. O kernel F16 atual lê cache transiente
com4 acumuladores; o tile em LDS pode reler pesos compactos mais vezes.
Preservar RNE/conversão e ordem do CM atual; fallback por shape.
Economia da conversão é um teto parcial, não da operação inteira.

## 7. Decode e frentes que ficam fora deste lote

O DeepSeek pós-M1 deixou de ser dominado pelo Q4×F32. Perfil de 08/10:
dense Q8 plain/K-slice/groups **27,45 ms/token L e61,01 W**; MoE M1
24,59/32,86. Os microbenches do primeiro audit já mantiveram scalar
loads, RR1 em groups/kslice e F16 wide. Reabrir por uma ISA nova ou
shape longa demonstrada; **não porque o worker é mais lento**.

Qwen decode permanece no selected Q8×F32, com GDN/QSA split promovidos.
Q1 pode produzir um mecanismo de load/hoist reutilizável em M1, mas
T4/T8 não dá reuso entre tokens em M1. Só abrir decode se o perfil
novo mostrar teto no líder e o micro completo selected/BDA vencer.
WMMA de16 tokens com15 colunas vazias não é essa campanha.

Manter fora da lista imediata:

- PLE cache/LRU/sidecar/residência integral sem hit-rate/I/O exposto novo;
  o A/B existente ficou≤0,5% no par atual.
- HC dividido com gates adicionais, fusion genérica e remoção indiscriminada
  de barreiras. Custos pequenos/espera não demonstram ganho causal.
- Q4 NR4/T4 e T8 duplicando acumuladores: decisão anterior preservada.
- Remoção de guards de digest. A RAM causou a campanha de flakes; houve
  ainda um canário no A/B do front-end. Fail entra no relatório mesmo
  quando sua assinatura parece conhecida; não descartá-lo automaticamente.
- Cache F16 residente de experts ou alteração do quant/split como
  substituto da otimização dos artefatos finais.

Contextos longos seguem uma lacuna: o audit final curto não exercitou
top512 DeepSeek acima do limiar nem a atenção Qwen esparsa longa. M17
atual limita NC≤512 e top-k sintético256; **não qualifica** o consumidor
DeepSeek top512 em cache com milhares de comprimidos. Preparar futura
coleta headless de prefill/continuação e decode indexed, com admissão
real, shapes/dispatch counts, sem extrapolar os tempos de ctx2048.

## 8. Plano de validação e critérios de fechamento

Toda campanha começa no binário vigente e termina com resultado
positivo **ou negativo** documentado. Não implementar Q1–Q4/D1–D4
nesta sessão; este documento é a especificação da próxima execução.

1. **R0 e identidade:** hashes L/W, quant/shards, split50, clocks/driver,
   flags efetivas, batch físico, payload/fragments e admissão real.
   Logar os paths realmente usados, inclusive tails e fallback.
2. **Ilha:** oráculo independente e comparador da produção; shapes
   reais, pesos não constantes, experts raros/frequentes, ownership,
   odd/tails, redispatch2×, NaN/Inf e scratch envenenado onde pertinente.
   Para contratos exatos, exigir memcmp antes da tolerância E2E.
3. **Recursos:** ISA compilada no8700G, WMMA/DP4 realmente emitidos,
   VGPR/LDS/spill e máximo waves/SIMD. Esses dados não medem occupancy
   ativa nem stalls; nenhum percentual de gain é derivado só da ISA.
4. **Custo completo:** quantização/repack/gather/conversão, kernel,
   combine/gates; custo frio por sessão e steady state. Não antecipar
   conversões para fora do timer para produzir ganho artificial.
5. **Modelo no par:** ABBA, mínimo4 runs válidos/braço, primeiro mesmo
   prompt final, depois corpus chat/código/curto/incremental/long-context.
   Separar runs de profile dos controles sem instrumentação. Reportar
   todos os FAIL, reason, digest, resets e número de retries.
6. **Numérica:** same-arm determinístico, frontier argmax/top8/top32,
   logits e trajetória32 tokens, além de estado GDN/KV/seleção quando
   afetados. Mudança de contrato exige oráculo e documentação próprios;
   margem near-tie não dispensa investigar drift novo.
7. **Promoção:** economia E2E sustentada além da variância, kill switch,
   ambos os ranks com binário/flags iguais. Se integração perder o
   ganho da ilha, conservar default e fechar como negativa.

Na CLI gen16 tem15 avaliações de decode: usar
`wall_eval=(16/15)×1000/TPS`. Ganho de throughput é
`wall_old/(wall_old−delta)`; não somar reduções de candidatos
sobrepostos, nem computar Amdahl com waits como se fossem kernels.
Para o futuro par homogêneo, reportar economia em ms no líder e medir
o wall real quando disponível; não prometer t/s a partir do worker.

Runs de modelo futuros somente por `vk-queue.sh --detach`, uma run
por vez, drenagem dos dois ranks. X vivo:82GiB/5000MiB e ctx≤2048;
headless:85GiB/3000MiB. Não trocar serviço/clocks para coletar um
baseline. O harness `tp-final-run.sh` exige Xorg: esta sessão registrou
X ausente no resume e fez apenas microbenches, sem contornar esse guard.

## 9. Entrega e retomada

Auditoria concluída, código preservado. A próxima implementação deve
seguir **R0 → Q1 → D1 → D2 → Q2 → Q3**, atualizando os tetos após cada
ganho; D3/Q4/D4 entram apenas quando suas ilhas justificarem integração.
A poda CM é a oportunidade nova com evidência experimental mais direta;
MoE Q8 e F16 batched têm massa maior e por isso precedem-na no ranking.

O [RESUME](../handoffs/RESUME.md) e o
[handoff desta auditoria](../handoffs/HANDOFF-2026-10-10-finais-proximo-lote-readonly.md)
registram a entrega. Nenhuma campanha deste documento está implementada
ou promovida; nenhum commit foi criado.

## 10. Implementação — Q1 concluída (2026-10-10)

Primeira campanha do §5 executada e promovida.  Binário final
`7f30046fa73c9f08` L+W (backup do vigente `ds4.pre-q1hoist` =
`ba35171820dae879`).  Handoff:
[HANDOFF-2026-10-10-qwen-q1-hoist.md](../handoffs/HANDOFF-2026-10-10-qwen-q1-hoist.md);
artefatos: [qwen-q1-hoist-20261010](artifacts/qwen-q1-hoist-20261010/).

### 10.1 ISA (etapa 1 do Q1)

O ACO (gfx1103) **não** hoista `float(qs[i])` do loop das entradas: a
referência tem 256 `v_cvt_f32_i32` no pair (4 tokens × 32 × 2 matrizes) e
128 no down, re-materializados por entrada.  Portanto a subcampanha não
era nula.  ISA em `artifacts/qwen-q1-hoist-20261010/isa/`.

### 10.2 Implementação

Shaders novos `vk_qwen_moe_pair_q8_0_f32_t4_hoist.comp` e
`vk_qwen_moe_down_q8_0_f32_t4_hoist.comp` com spec constants `PK`
(pacote de conversão de pesos, etapa 1) e `RROWS` (linhas por wave com o
mesmo lane→bloco, reusando x — etapa 2).  A ordem i=0..31 por token e o
epílogo `d*dot` foram preservados; a ilha prova **memcmp diff=0** contra
o T4 nos quatro variantes (pk4/pk8 × r1/r2).  A produção usa PK=8/RROWS=2
com kill switch `DS4_QWEN_MOE_Q8_T4_R2=0`; o log ganhou `hoist=r2|off`.

### 10.3 Resultado E2E (fecha o gate de ≥10% do Q1 no corpo)

- Microbench M64: pair+down 20,82 → **16,16 ms (1,288×)**, bit-exato;
  pair 12,07→10,10, down 8,75→6,06.  VGPRs: 256/112, sem spills.
- Par 50/50, prompt 979 tok, gen16: **18,66 vs 17,29 t/s = +7,9%
  prefill** (ABBA 4+4), geração neutra, 8/8 OK e stdout md5 `8287c62a…`
  idêntico em todos os braços.  Pós-promoção (default × kill) reproduz:
  18,68/18,63 vs 17,24/17,32.  Trajetória gen32: 32/32 tokens,
  max|dlogit| 0,000.  Curtos/código: md5 idêntico (neutro/+2,6%).
- Itens 3 (cargas compactas stride34) e 4 (T8 híbrido) do Q1 não foram
  feitos; o teto restante desses itens deve ser medido na ISA antes de
  retomar.

### 10.4 Próximo

Ordem do §5 preservada: **D1** (GEMM F16 batched do DeepSeek: RR/TR,
hoist por shape, F32 de ativação preservado) é a próxima campanha.
Nenhum ganho de D1–D4 foi medido; nenhum commit foi criado.

## 11. Implementação — D1 concluída (2026-10-10)

Segunda campanha do §5 executada e promovida.  Binário
`8838d43fe1ff6885` L+W (backup `ds4.pre-d1f16` = `7f30046fa73c9f08`).
Handoff: [HANDOFF-2026-10-10-deepseek-d1-f16.md](../handoffs/HANDOFF-2026-10-10-deepseek-d1-f16.md);
artefatos: [deepseek-d1-f16-20261010](artifacts/deepseek-d1-f16-20261010/).

### 11.1 Implementação

`vk_matvec_f16_tiled_rr.comp` generaliza o tiled F16 promovido (2 linhas ×
32 tokens) para uma tile `RR×TR` com spec constants, preservando a ordem
de acumulação por (linha, token), o tail escalar e a árvore
`subgroupAdd` (bit-exato por construção).  O wrapper
`ds4_gpu_matmul_f16_tensor` escolhe **expansão → 3×32** e **contração →
3×16**; kill switch `DS4_VK_F16_TILED_RT=0` volta ao 2×32.  O fold HC
F16×F16 (4×8) fica intocado.

### 11.2 Resultado

- Microbench novo (`DS4_MB_F16T_ONLY`, M64/128/512): memcmp integral
  `diff=0` nas 9 geometrias; agregado elegível **23,68 → 17,13 ms
  (1,38×, −27,7%)** — compressor gate 4096→512 1,42×, kv 4096→1024
  1,70×, indexer q_b 1024→8192 1,13×, router 4096→256 1,64×.  O shape
  ímpar/com tail 660→129 também é exato.  HC 16384→24 não herda.
- E2E no par (ABBA 4+4, 979 tok): **32,62 vs 31,00 t/s = +5,2%
  prefill**, geração neutra, 8/8 OK, stdout md5 `fcc8bca2…` idêntico;
  trajetória gen32 32/32 tokens, max|dlogit| 0.
- CM F16 não foi necessária (alvo de ≥15% batido no microbench e +5,2%
  E2E).

### 11.3 Próximo

**D2** (poda compressed no CM) em execução; depois Q2 (batch128
fragmentado) e Q3 (caudas QSA).  Nenhum commit criado.

## 12. Implementação — D2 concluída (2026-10-10)

Terceira campanha do §5 executada.  Binário final
`e5ef0ba595161065` L+W (backup `ds4.pre-d2cm` = `8838d43fe1ff6885`).
Handoff: [HANDOFF-2026-10-10-deepseek-d2-cm-prune.md](../handoffs/HANDOFF-2026-10-10-deepseek-d2-cm-prune.md);
artefatos: [deepseek-d2-cm-20261010](artifacts/deepseek-d2-cm-20261010/).

### 12.1 Implementação

O shader `vk_attn_prefill_cm.comp` passou a publicar `comp_union[4]`
(união de `comp_hi` das 16 linhas, **subgroupMax em fluxo uniforme**) e a
limitar a travessia compressed a `ceil(união/16)`; com top-k/cmask ou a
flag 32 a união fica `n_comp`.  O wrapper CM converte apenas o prefixo
F32→F16 `min(n_comp,(pos0+n_q)/ratio)` padded a 16 quando não há
top-k/cmask e `pos0 >= first_kpos`, mantendo o `n_comp` original (ABI da
máscara).  Kill switch `DS4_VK_ATTN_PREFILL_CM_PRUNE=0`.

### 12.2 Resultado

- Fixture da auditoria (NC512, só 64 visíveis): CM+conversão
  **11,462 → 3,61 ms (−69%)**, igual ao controle NC64 (3,54 ms); erros
  vs tiled idênticos aos históricos (max_abs 1,715e-4, rms 1,382e-5).
- Matriz M17 (default/window/topk/cmask/tail NQ2045) sem regressão;
  paridade CM isolada 254/0.
- E2E no par (ABBA 4+4, 979 tok): 32,81 vs 32,66 t/s = +0,5% (ruído),
  8/8 OK, stdout md5 idêntico; trajetória 32/32 max|dlogit| 0,000.
- **Correção no processo**: `subgroupMax` dentro de `if (l==0)` era UB
  de fluxo divergente e encolhia a união (drift de 0,636 ON×OFF);
  movido para fluxo uniforme.  Trim sem prune é inválido (leitura além
  do buffer → ring reset); os dois andam juntos.

### 12.3 Próximo

**Q2** (batch128 Qwen com fragmentação) e **Q3** (caudas QSA M
arbitrário) ficam como as campanhas restantes do §5, além dos
condicionais D3/Q4/D4.  Nenhum commit criado.

## 13. Escopo de Q2/Q3 levantado ao iniciar (2026-10-10)

As duas campanhas restantes do §5 foram iniciadas nesta sessão e tiveram o
escopo levantado; ambas exigem trabalho estrutural que não foi concluído.
Ficam registradas com os bloqueios exatos para a próxima execução.

### Q2 — batch128 com fragmentação (bloqueio: protocolo do fast gate)

- `ds4_tp_qwen_fast_limits` já entrega `rows=64`, `ring=4`,
  `max_msg=1 MiB`, e `ds4_tp_qwen_fragments_for_rows` já calcula
  fragmentos por linhas **e** por bytes (128×2560×4+header > 1 MiB → 2).
- O bloqueio é o wire: `tp_rdma_qwen_fast_gate_exchange` (ds4_tp.c:3228)
  usa **1 mensagem por gate** (seq → slot do ring, stride = max_message,
  header de 64 B sem campos de fragmento) e o `seq` é consumido pelo
  status sync (`tp_rdma_gate_sync`) e pela negociação
  (`DS4_TP_HELLO_QWEN_FAST_GATE`).  Fragmentar exige: header com
  `frag_index/frag_count/row_offset/rows`, 2 posts de recv por gate
  (seqs consecutivos) com a contabilidade de seq/sync dos dois ranks, e
  ring/slab redimensionados.  `qwen_vulkan_tp_dense_gate_transport_ready`
  (ds4.c:70105) já recusa `cap > rows` com a mensagem "M>fast-rows needs
  P1.3 fragmentation", e é onde o gate deve passar a aceitar `cap=128`
  com `frags=2` validado.
- Além do transporte, habilitar M128 exige subir o cap físico
  (`x->vulkan_batch_cap`/executor) e revalidar os splits densos
  (GDN/QSA/ATTN) nesse M.  Risco alto; exige ABBA com ring_delta 0/0 e
  traj same/cross-arm como no §5.

### Q3 — caudas QSA (bloqueio: drift determinístico documentado)

- Os seletores `qwen_vulkan_qsa_ordered_selector_eligible` (ds4.c:69125)
  e `qwen_vulkan_qsa_head_split_enabled` (ds4.c:69253) exigem M16..128
  múltiplo de 16 — mas o gate real é `qwen_vulkan_qsa_batched_enabled`
  (ds4.c:69005), que **desvia o grafo QSA inteiro** para token-wise fora
  do alinhamento.
- O comentário do próprio gate registra o bloqueio: **"M=127 mostrou um
  drift determinístico de projeção enquanto M=128 é exato"** nos kernels
  de row-reduction.  Os kernels de seletor/atenção têm guards por linha e
  suportam M arbitrário; o drift nasce nas projeções batched
  (`qwen_vulkan_gdn_project_rows_compact`/`qwen_vulkan_gdn_matvec_tensor`
  com `n_tokens` ímpar).
- Caminho recomendado (o do §5): provar o grafo inteiro com M arbitrário
  (ou o fallback prefixo16+cauda com offsets/posição corretos e
  validação independente dos limites da recorrência GDN).  Antes de
  mexer, reproduzir o M=127 no binário atual com um oráculo de projeção
  para localizar o kernel culpado.

Nenhuma alteração de código foi feita para Q2/Q3 nesta sessão; Q1/D1/D2
seguem promovidas e validadas.

## 14. Implementação — Q2 concluída (2026-10-10)

Quarta campanha do §5 executada e promovida.  Binário
`9a8c7a5450a82e7d` L+W (backup `ds4.pre-q2q3-promo` =
`e54a342a9575a7d7`).  Handoff:
[HANDOFF-2026-10-10-qwen-q2-frag.md](../handoffs/HANDOFF-2026-10-10-qwen-q2-frag.md).

- Fast gate com **2 mensagens por gate** (`msg_base = seq*2`), ring em
  mensagens, header por fragmento (`0xB16+frag`), validação de
  comprimento/ordem e montagem antes de retornar; hello negocia
  `qwen_fast_frags` (mismatch falha alto).  Kill
  `DS4_QWEN_RDMA_FAST_FRAG=0` volta ao protocolo de 1 mensagem.
- Auto-cap TP 128 quando há fragmentação.
- **A/B 3 runs/braço: M64 18,66 → M128 20,26 t/s (+8,6%)**, zero
  regressão da fragmentação no M64, stdout md5 `8287c62a…` idêntico nos 9
  runs (bit-exato E2E).  Pós-promoção: 20,61/20,63 default vs 18,75/18,74
  com `FAST_FRAG=0`; gate legado com M128 OK (20,39 prefill, geração 4,42
  — o fast gate é o ganho de decode).  Ring_delta 0/0.

## 15. Implementação — Q3 concluída (2026-10-10)

Quinta campanha do §5 executada e promovida.  Mesmo binário `9a8c7a5450a82e7d`.
Handoff: [HANDOFF-2026-10-10-qwen-q3-qsa-tails.md](../handoffs/HANDOFF-2026-10-10-qwen-q3-qsa-tails.md).

- O grafo QSA batched (projeções/cache/seletor ordered/atenção/split de
  heads) passa a aceitar M não múltiplo de 16 no intervalo 16..128;
  default ON com kill `DS4_QWEN_QSA_TAIL_M=0` (cauda token-wise).
- Trajetória M19 (979 tok = 15×M64 + M19): ON×ON/OFF×OFF bit-exatos;
  ON×OFF **32/32 tokens**, drift 0,155; o controle tudo-token-wise
  (`DS4_QWEN_QSA_BATCHED=0`) diverge no token 19 — a cauda batched é mais
  próxima do token-wise que o próprio caminho alinhado.  Throughput neutro
  e md5 idêntico.  Cobertura M17/19/31/33/63/65; M<16 segue token-wise.

## 16. Ilha D4 medida (2026-10-10) — candidato positivo

`DS4_MB_D4_ONLY=1` (microbench) comparou o mecanismo de D4
(`vk_matvec_q8_0_coopmat_tile`, dequant Q8 por K-tile em LDS + WMMA)
com o caminho vigente (`vk_q8_0_to_f16` global + `vk_matvec_q8_0_coopmat`)
e o toktile SIMD nos shapes dense do DeepSeek.  Resultado: o tile é
**bit-idêntico** ao caminho atual (varredura completa, diff 0) e
**1,24–2,2× mais rápido** que conversão+GEMM em M=64 (e 1,3–4,9× em
M=16/32), vencendo também o SIMD.  Artefatos:
[deepseek-d4-q8cm-20261010](artifacts/deepseek-d4-q8cm-20261010/).
A integração (contar a conversão x→f16, TP, shapes com stride/caudas)
fica como o próximo passo de D4, que segue posterior na ordem do §5.

## 17. Ilhas condicionais D3/Q4 (2026-10-10)

**Q4 (fechada como negativa para integração direta).**  Ilha
`DS4_MB_Q4_ONLY=1` mediu o CM f16 + conversões contra o toktile nos shapes
do front-end Qwen (M=64): 1,00× em QKV 2560→4096, 1,03× em V/z
2560→3072, 1,23× em QSA Q 2560→6144 (CM mais lento) e 0,78× no output
compacto 3072→2560 (CM 1,28× mais rápido); o erro máximo relativo do CM
é ~2,5% (arredondamento F16 de pesos e ativações contra o contrato F32
direto).  Artefatos: [qwen-q4-densecm-20261010](artifacts/qwen-q4-densecm-20261010/).
Sem ganho de massa e com drift novo, não se justifica a campanha numérica
própria agora.

**D3 (pré-check OK; probe cru escrito, run pendente).**  A propriedade
coopmat INT8 foi confirmada no 780M/RADV Phoenix
(`DS4_VK_DUMP_COOPMAT=1`): 16×16×16 com A=UINT8/B=SINT8/C=Result=SINT32
(scope subgroup, saturating=0), além de UINT8×UINT8 e SINT8×SINT8.  O
probe `vk_mb_d3_int8.comp` + arm `DS4_MB_D3_ONLY=1` comparam o mesmo dot
16×16 sobre K via coopmat INT8 (MODE=0) e via DP4 (MODE=1), com validação
cruzada; o run não foi executado (device lost de um bug do bench do D4, já
corrigido).  **Resultado final (2026-10-11): D3 encerra NEGATIVO.**  O dot
cru é 2,79× a favor do INT8 WMMA, mas a ilha **integral** (mesma tile
16×16, mesmo decode em LDS, mesmo epílogo por grupo32, oráculo CPU) deu
**0,165 vs 0,147 ms = 0,89×** — o store do fragmento + leituras LDS +
escala por grupo domina e o DP4 fica 12% mais rápido; o kernel DP4 de
produção é ainda mais otimizado.  Critério do §6 ("economia integral
<10% → encerrar") aplicado.  Artefato
[deepseek-d3-int8wmma-20261010](artifacts/deepseek-d3-int8wmma-20261010/).

### 16.1 Integração D4 (2026-10-10, fim do dia) — opt-in, M512 regride

O tile foi integrado no caminho CM dense Q8 (`matvec_q8_0_common_ex`)
atrás de `DS4_VK_Q8_CM_TILE` (default = caminho convertido).  E2E no par
(3+3, 979 tok): tile **28,83 t/s** vs conversão+CM **32,13 t/s** —
**10,3% mais lento em M=512**, apesar de bit-exato (trajetória ON×OFF
0,000).  Causa: o dequant do tile é repetido `ceil(M/16)` vezes, enquanto
a conversão global é única por chamada.  A ilha em M≤64 não extrapola.
Próximo passo do D4: variante **C16×64** (4 fragmentos B por workgroup,
dequant do A compartilhado por 64 tokens) antes de qualquer promoção.
Paridade CM 63/63 nos dois modos.  Binário final `2b591910032ba04f` L+W.

### 17.1 Probe D3 executado (2026-10-11) — INT8 WMMA 2,79× o DP4

`DS4_MB_D3_ONLY=1` (down 4096×16 entradas, K=2048): coopmat
UINT8×SINT8→SINT32 0,440 ms (304,9 GOP/s) vs DP4 com reuso 1,227 ms
(109,4 GOP/s) = **2,79×**, com **diff 0** entre os dois caminhos.  Folga
suficiente para o epílogo por grupo32 + decode em LDS; o protótipo do §6
fica justificado.  (O primeiro braço DP4 era ingênuo e media 13,7×;
corrigido para o mapeamento com reuso.)  Artefato
[deepseek-d3-int8wmma-20261010](artifacts/deepseek-d3-int8wmma-20261010/).

### 16.2 D4 C16×64: bug do local_size, correção e integração (2026-10-11)

O protótipo C16×64 saía zerado/nondeterminístico por **falta do
`layout(local_size_x = 32, ...)`** (workgroup de 1 lane → coopmat lixo).
Com a declaração: bit-exato vs o caminho convertido (`diff64=0` em todos
os shapes/M) e **1,35–3,32× mais rápido em M=512** (q_a 1,57×, kv 1,68×,
out_b 3,32×, q_b 1,35×).  Integrado como default
(`DS4_VK_Q8_CM_TILE=0` → convertido; `=16` → ilha C16×16), paridade CM
63/0.  **A/B E2E no par DS: 33,87 vs 32,87 t/s = +3,0% prefill**, 6/6 OK,
stdout md5 idêntico e trajetória 32/32 `max|dlogit| 0,000`.  D4 PROMOVIDO;
binário `7aa75a3d41244c3f` L+W.
