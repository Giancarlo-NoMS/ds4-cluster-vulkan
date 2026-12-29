# HANDOFF — Qwen full-chunk prefill e WMMA

Data: 2026-09-06  
Escopo: campanha de compute/prefill após o congelamento do TP-EP.  
Status: **full-chunk candidato implementado, medido apenas em modo
quarentenado e rejeitado para promoção; WMMA bloqueado para uma execução
segura posterior**.

## 1. Resultado executivo

O TP-EP não foi alterado. O caminho Qwen RDMA rápido, o receive ring, o merge
assíncrono e o caminho DeepSeek continuam congelados. Esta campanha introduziu
somente um seletor Qwen de lote grande e telemetria de geometria.

O candidato `DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1` faz uma coisa deliberadamente
limitada: aumenta a fronteira do lote causal do executor para um chunk inteiro
(512–2048 linhas depois da proteção final), preservando os kernels F2 v2 e o
transporte TP existentes. Ele **não** implementa ainda o consumidor grouped
M×K verdadeiro (count/scan/compact + tiles por expert). Portanto, o ganho de
2048 não pode ser atribuído somente ao MoE: a mesma fronteira agrupa QSA, GDN,
HC, MoE e o restante do grafo.

Os resultados exploratórios foram:

| contexto/lote | produção (cap 128) | candidato full-chunk | variação |
|---:|---:|---:|---:|
| 512 | 14,45 tok/s | 14,35 tok/s | −0,69% |
| 1024 | 14,73 tok/s | 14,66 tok/s | −0,48% |
| 2048 | 13,94/13,97 | 26,37/27,85 | +94% (somente 2 pares) |

O candidato de 2048 reduziu a repetição de batches, mas o perfil correspondente
registrou um command buffer de 644.133 dispatches/570.021 barreiras e provocou
GPUVM permission fault/reset no Radeon 780M. Uma execução de referência com
4096 também provocou page fault. O número de 2048 é, portanto, um sinal de
agendamento, não uma autoridade de performance ou correção. O candidato não é
promovido e permanece impossível de selecionar por engano no caminho padrão.

Não houve implementação WMMA. A consulta direta do dispositivo é válida e
mostra 14 combinações cooperative-matrix, todas 16×16×16/subgroup, incluindo
FP16×FP16→FP32. O microbenchmark Vulkan existente (`test_vk_microbench`)
causou um page fault/reset do driver; não há ACO ISA final válida desta
campanha. O resultado histórico de WMMA no commit `3fef21e` é apenas referência
arquivada, não evidência atual.

**Decisão:** full-chunk candidato = **REJECTED/QUARANTINED**; WMMA routed-MoE =
**TODO/BLOCKED** até existir um consumidor grouped M×K seguro e um microbench
Vulkan que sobreviva ao estado atual do driver.

## 2. Identidade, hardware e segurança

Modelo e inventário real, obtidos com
`./tests/qwen4exp_gguf_inventory --metadata`:

```text
layers=48, context=262144, embedding=2560
attention=24 Q / 2 KV, head/key/value length=256
experts=512, expert_used(top-k)=10, expert_ff=640, shared_ff=640
full_attention_interval=4, GDN state=128, PLE input row=160
```

Artefato: `Qwen3.8-Flash-Next-UD-Q2_K_XL`, 3 shards, aproximadamente 73,45 GiB
de arquivo. Os tipos routed efetivos são IQ2_XS/IQ3_XXS no gate/up e IQ4_NL
no down. O inventário terminou com `rc=0`, log
`/tmp/qwen-final-inventory.log`, SHA-256
`05befa40e8d6227d7bb2a3fc1e09dfba95f14604af92aa168b92d5520de0c390`.

Hardware local: Ryzen 7 8700G, Radeon 780M, RADV PHOENIX, uma NUMA, 8 cores
físicos/16 threads. O caminho TP, quando usado nos smokes, continua world=2,
leader `10.10.10.1`, worker `10.10.10.2`, porta `50052`, `rocep1s0f0`, GID 4,
50/50. Não houve terceira rank, mudança de ownership, alteração do fast RDMA,
MTP ou mudança em DeepSeek.

Hashes do rebuild final desta campanha:

```text
ds4       1a34245c2234cfc6a20c78c4fee71a944c572716b9c85a5561db8af1a4b6b442
ds4-bench 4c2bcb383680c8ebbb639a4d0118cd69317f6f3f20c603062a263369ac72c137
```

Comando de build: `make vulkan -j2`. O smoke curto final (`c64`, `Hello`,
`-n 1`) terminou `rc=0`, prefill 5,50 tok/s e geração 313,85 tok/s; log
`/tmp/qwen-final-smoke.log`, SHA-256
`4131b9d3ccd2aa390270c85c61ff2ed375916b952d0ef7c416baee426417ea42`.

Há eventos antigos no `dmesg`, inclusive o page fault do processo
`ds4-bench` em 2048 e resets subsequentes. O smoke final não adicionou um novo
page fault, mas deixou `VM memory stats ... non-zero when fini`. Esta condição
não é considerada uma sessão Vulkan limpa para promoção.

## 3. Tabela de prioridade reconstruída

| candidato | implementação atual | custo/evidência atual | decode | prefill | TP-EP | risco | evidência Metal/upstream | estado |
|---|---|---:|---|---|---|---|---|---|
| full-chunk grouped routed-MoE | F2 v2 block-major por batch; seletor experimental só amplia a fronteira | MoE histórico ~52,7% do prefill N=128; 512/1024 neutro, 2048 exploratório +94% | baixo | **alto** | alto, sem mudar transporte | alto (command buffer enorme) | `2ea3839` mostra reuso/packed RHS; PR991 é referência de scheduling | **REJECTED/QUARANTINED (primeiro candidato)** |
| dense prefill WMMA | não implementado | nenhum número atual seguro | nenhum | alto | indireto | médio | coopmat é usado upstream em formas densas | TODO |
| grouped-MoE WMMA | não implementado | rows/expert pequenos/assimétricos; quant IQ2/IQ4 não é int4 nativo | nenhum | alto | indireto | alto | só após agrupamento completo | TODO/BLOCKED |
| QSA scorer WMMA | não implementado | QSA/projeções aparece depois de MoE/GDN no perfil histórico | nenhum | médio/alto | indireto | médio | referência Metal separada | TODO |
| prefill-only GQA K/V sharing | não implementado como promoção | economia de banda potencial, sem A/B novo | nenhum | médio | nenhum | médio | referência Metal/QSA | TODO |
| loads QSA largos/vectorizados | variantes parciais existentes | QSA ainda serial por token no batch | nenhum | médio | nenhum | médio | referência Metal | TODO |
| Q4_0 routed-down | artefato atual usa IQ4_NL | sem resultado de qualidade/performance | baixo | médio | indireto | alto (qualidade) | experimento de formato separado | TODO |
| seletor/top-k long-context | top-10 determinístico atual | não medido nesta campanha | baixo | médio | alto se mudar payload | alto | heurísticas upstream, não copiadas | TODO |
| PLE cold-prefill | PLE gather/staging host-only | custo não isolado aqui | baixo | médio | indireto | médio | scheduling Metal | TODO |
| MoE/GDN stage dominante | F2 v2 já default; GDN ainda em laço por token | MoE 52,7%, GDN 34,3% no perfil histórico N=128 | alto | **alto** | alto | alto | plan_qwen §142.2/§142.6 | TEST/autoridade histórica |
| TP-EP fast RDMA/async merge | header+payload verbs, ring, merge assíncrono | RDMA 11,57 vs TCP 11,29 tok/s decode | alto | indireto | **FROZEN** | não tocar | handoff TP final | FROZEN |
| DeepSeek row-gate | caminho conhecido-good | positivo no controle histórico | alto | indireto | **FROZEN** | protegido | handoffs TP | FROZEN |

O ranking confirma a prioridade A do plano: eliminar work amplification no
prefill antes de escolher WMMA. A linha “MoE/GDN” usa o último perfil confiável
do plano; perfis novos foram interrompidos por falha do driver e não substituem
essa autoridade.

## 4. Hierarquia de batching atual

O caminho real é:

```text
prompt/chunk
  -> qwen_vulkan_executor_eval_batch (batch_cap; default 128)
  -> qwen_vulkan_moe_batch
  -> qwen_vulkan_moe_batch_tp (somente TP-EP)
       ou ds4_gpu_qwen_moe_batch_tensor (world=1)
  -> router F32 / top-10 / route weights
  -> local ownership + rowlists
  -> ds4_gpu_qwen_moe_selected_batch_tensor
       -> gate/up rowlist grouped (F2 v2 block-major)
       -> SwiGLU / Q8
       -> down rowlist grouped + reduce
       -> scatter/weighted reduce
  -> shared expert / HC combine
```

O F2 v2 atual reutiliza o peso por bloco dentro de cada expert e de cada
batch, mas continua recebendo uma lista por fronteira `n_tokens`. Ele não é o
consumidor grouped M×K da auditoria §142.20.

| variável | produção atual | candidato observado |
|---|---:|---:|
| chunk/context de teste | 512/1024/2048 | igual |
| `batch_cap` world=1 | 128 (autotune/default) | 512/1024/2048 explícito |
| `batch_cap` TP automático | 16, salvo override idêntico | override explícito do candidato |
| rows de compute local | `n_tokens` do batch | `n_tokens` de todo o chunk legal |
| assignments | `n_tokens × 10` | igual por chunk, agrupado na telemetria |
| rows/expert | contados por batch | contados por chunk candidato |
| dispatch logical geometry | 5 fases reported por batch | 5 por batch candidato |
| chamadas `batch_moe` por layer | uma por batch | uma por chunk |
| transport rows | payload independente `n_tokens × 2560` F32 | mesma API/payload; nenhum redesign |
| expert ownership | global→local por rank | inalterado |

Ponto crítico: tamanho da lista local para os kernels e tamanho do payload TP
são dimensões independentes. O candidato não aumentou nem reformatou o
protocolo de transporte.

### Geometria do consumidor F2 v2 que está em produção

O workgroup atual é `4 output rows × 1 expert`; a grade cobre
`expert_ff/4 × n_owned`. O shader usa `MAXM=32` entradas do rowlist por
chunk de trabalho. Para cada bloco de 256 elementos de K, ele carrega uma vez
os pesos de quatro linhas (gate+up: aproximadamente 592 B; down:
aproximadamente 72 B), percorre as entradas do expert no loop interno e mantém
`acc[4][32]` em LDS (aproximadamente 2 KiB). A ativação é lida do global por
fatia de 8 B por lane; não há uma barreira por entrada. As entradas seguintes
reutilizam o peso do bloco, mas a lista ainda é reconstruída para cada
`batch_cap` e não há uma tile M×K que atravesse todo o chunk.

Experts IQ3 e formas não suportadas continuam nos consumidores/fallbacks
legados. A telemetria `dispatches=5` é o número de fases lógicas do bridge,
não uma prova de cinco dispatches físicos por toda a camada; o profiler de
batch é a fonte para contagens Vulkan reais.

## 5. Geometria do modelo e histograma real

Para `R` tokens existem aproximadamente `R×10` assignments em 512 experts. A
telemetria `DS4_QWEN_GEOMETRY_TRACE=1` foi ligada somente ao bridge Qwen TP e
não muda a rota. Os logs principais são
`/tmp/qwen-fullchunk-geom-leader3.log` (SHA-256
`42e114fae8d684be71b74bcc187f1d1997acb11192235d76c3f519f60d7cc3a8`) e
`/tmp/qwen-geom-leader-128.log` (SHA-256
`34b0f78a05f5613d8fd2a917f8889dafadab3e361ebbe5d63122ccbb5e0cb75e`).

### Candidato, R=512, 48 camadas

| estatística por camada | valor médio | mediana | faixa observada |
|---|---:|---:|---:|
| assignments | 5120 | 5120 | fixa |
| experts touched | 234,5 | 247,5 | 125–360 |
| rows/expert p50 | 5,896 | 6 | 3–8 |
| rows/expert p95 | 111,479 | 86,5 | 36–333 |
| rows/expert máximo | 433,542 | 473,5 | até 509 |
| `<16` rows | 167,542 | — | — |
| `16–31` | 33,792 | — | — |
| `32–63` | 17,250 | — | — |
| `64–127` | 7,833 | — | — |
| `>=128` | 8,083 | — | — |
| rows padded ×4 | 5542,75 | — | — |
| rows padded ×32 | 10604 | — | — |
| row amplification ×4 | 1,083 | 1,083 | até 1,124 |
| row amplification ×32 | 2,071 | 2,103 | até 2,562 |
| unique expert-weight model | 419,762 MiB | 441,1 MiB | 222,78–641,6 |
| selected-rows4 model | 9156,25 MiB | 9125 MiB | — |

O p50 baixo e o p95/max alto mostram forte skew: apenas uma minoria de
experts alcança `M` suficiente para uma matriz 16-wide. O valor
`selected_rows4/unique` é aproximadamente 21,8× no modelo teórico da
telemetria; não é uma medição de transações DRAM.

### Produção, R=128

| estatística por camada | valor médio | mediana | faixa |
|---|---:|---:|---:|
| experts touched | 146,901 | 153,5 | 63–271 |
| rows/expert p50 | 3,161 | 3 | — |
| rows/expert p95 | 44,130 | 34 | até 125 |
| rows/expert máximo | 110,083 | 117 | até 128 |
| `<16`, `16–31`, `32–63`, `64–127`, `>=128` | 129,297; 8,854; 4,958; 3,661; 0,130 | — | — |
| row amplification ×4 / ×32 | 1,220 / 4,023 | — | — |
| unique / selected-rows4 model | 263,102 / 2289,062 MiB | — | ratio ≈8,70× |

Para o batch final de 84 rows do prompt TP, o candidato mediu `touched`
124,604, p50 2,625, p95 33,833, máximo médio 80, padding ×4 1085,
padding ×32 4220,667, amplificação ×4 1,292 e ×32 5,025. Isso reforça que
chunks pequenos não dão M suficiente de forma uniforme.

### Interpretação e limite da telemetria

`grouped_reread=1.000` significa que a fórmula contou cada expert tocado uma
vez dentro daquela lista candidata. O consumidor F2 v2 ainda é chamado por
batch; portanto não se deve ler esse campo como prova de que a GPU atual fez
uma única leitura de cada peso em todo o chunk. A instrumentação não conta
transações de cache/DRAM, e o campo `selected_rows4_weight` é um limite/modelo
de reread, não um contador de bytes observado.

## 6. Amplificação de trabalho e dispatches

O perfil host de referência `ctx=2048`, cap 128, executou 16 batches:

```text
por batch: 48 chamadas batch_moe (uma por camada)
total:     768 chamadas batch_moe para 2048 tokens
```

O candidato de 2048 executou um único batch:

```text
48 chamadas batch_moe, 1 por camada
```

Assim, a remoção de 16× das fronteiras de batch é real. Porém, ela também
concentra o restante do grafo: o perfil candidato registrou 644.133 dispatches
e 570.021 barreiras em um command buffer, contra aproximadamente 38.949
dispatches/33.957 barreiras por batch de 128. O número de dispatches cresce
principalmente por QSA/GDN/HC, não por um novo consumidor MoE.

No modelo lógico da telemetria, a razão de padding ×32 é 2,071 em R=512 e
4,023 em R=128. Padding ×4 é bem menor (1,083 e 1,220), mas ainda não elimina
o skew de experts. O peso reread teórico cai quando se agrupa experts no chunk;
no entanto, a ocupação/command-buffer cost passou a dominar antes de haver
prova de um benefício MoE puro.

## 7. Implementação do candidato full-chunk

Alterações Qwen-only em `ds4.c`:

1. `DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1` habilita o experimento.
2. `DS4_QWEN_FULLCHUNK_CHUNK` aceita agora somente `512..2048`; default do
   experimento é 512. O limite foi reduzido depois do fault em 4096.
3. O workspace usa a mesma estimativa por token do autotune existente, mais
   guarda fixa de 256 MiB e a margem de memória existente (4 GiB). Não há
   alocação proporcional ao contexto máximo.
4. O candidato torna o `batch_cap` explícito e impede que o clamp automático
   TP substitua o valor; os dois ranks precisam usar o mesmo ambiente.
5. `tokens_u32` passou a ser alocado pelo tamanho efetivo do batch (até 8192
   no executor geral), com cleanup comum também no token inválido.
6. A telemetria Qwen-only de rows/expert não altera buffers, rotas ou ordem de
   execução.

O design completo ainda necessário, conforme plan_qwen §142.6/P3, é:

```text
chunk legal
 -> counts[512]
 -> prefix-scan/offsets
 -> compact entries (token, slot, local expert)
 -> tiles M×K por expert, com peso reutilizado
 -> SwiGLU/quant no epílogo
 -> down + route weight + scatter determinístico
 -> partial token-major para o TP existente
```

Essa implementação não foi feita nesta campanha para não misturar uma mudança
de consumidor com o primeiro diagnóstico de batching e para não submeter outra
carga grande ao driver já instável.

## 8. Memória e limites testados

O startup reportou aproximadamente 0,88 MiB de scratch por token para o
workspace estimado. Com a guarda de 256 MiB, os valores projetados foram:

| target | projeção reportada | ação |
|---:|---:|---|
| 512 | 0,69 GiB | executado, sem fault novo |
| 1024 | 1,13 GiB | executado, sem fault novo |
| 2048 | 2,01 GiB | dois runs terminaram; perfil provocou fault/reset |
| 4096 | — | **bloqueado** depois de page fault em carga de referência |
| 8192 | — | não executado |

Os buffers incluídos na estimativa são row metadata/PLE, QSA/GDN/HC scratch,
router/selected/weights, Q8_K/Q8_0, expert mid/partial, shared e output.
O cálculo não inclui adequadamente o custo de milhares de comandos/descritores
Vulkan; essa é uma limitação importante revelada pelo fault. O limite 2048 é
uma barreira de segurança do experimento, não uma recomendação de produção.

## 9. A/B de prefill full-chunk

Os CSVs foram gerados por `ds4-bench`, sem tokens de geração, com
`prefill_tokens=ctx`. Cada linha é identificada abaixo pelos artefatos:

| arquivo | SHA-256 | resultado |
|---|---|---:|
| `/tmp/qwen-baseline-512-current.csv` | `d266ff8f05e37e0f03e26544c29bf80baa739881c18e1d4a7bd44194c9eea3ea` | 14,45 |
| `/tmp/qwen-fullchunk-512.csv` | `707ede3cea0349831409ad62329166d16d63edd466941724bc4a68ffbb5842a2` | 14,35 |
| `/tmp/qwen-baseline-1024-current.csv` | `4f36b2ba374ee3a712dd4b4402ec1e5463afc608419b5d98c7eb47673ca69722` | 14,73 |
| `/tmp/qwen-fullchunk-1024-current.csv` | `04ae4cafaa209f08f9543b1e30c5682539102558e985a7be2dd8f254def5c252` | 14,66 |
| `/tmp/qwen-baseline-2048-current.csv` | `dc1c3393b7ea8306cc914e28cf887daddd1ee3790ddcf1451ee4d507f9a91758` | 13,94 |
| `/tmp/qwen-baseline-2048-current2.csv` | `02c36bdc3ad656ea211399a6b13b3eea3bfdbb20251d6f0e2668cdb76d748e36` | 13,97 |
| `/tmp/qwen-fullchunk-2048-current.csv` | `11e44bb1bf4f3fc929f4ebc0e72ebb4d6b34e4db1dd9449cf2a08491acec26d3` | 26,37 |
| `/tmp/qwen-fullchunk-2048-current2.csv` | `84273f5180f71736cfc55cecce03e96242bac6d765d3f4fc1b72dc6bebae672a` | 27,85 |
| `/tmp/qwen-baseline-4096-current.csv` | `bdd778151246d50253a15a1c7f3ea4600ea802da7b21fb82bad4ffa3b506f200` | 12,92, **invalid** |

Isso não fecha o gate de promoção do plano (faltaram cinco repetições
intercaladas, profundidades 0/1k/8k/32k e A/B completo TCP/RDMA). A execução
4096 e o perfil de 2048 tiveram page fault/reset; repetir cegamente aumentaria
o risco sem produzir uma atribuição mais limpa.

## 10. Controle de geração e correção

O controle curto com cap 128 e o candidato cap 512 geraram a mesma sequência
visível no smoke, sem divergência imediata:

```text
/tmp/qwen-fullchunk-control-generation.log   SHA 1c6e85d618a32c4bdd5e185188cbe0e3110679fa9cdfa67594f457abd91b5819
/tmp/qwen-fullchunk-candidate-generation.log SHA af205856133d21ca9d607bb08f4e07c9f4f29b85f774d6ed98f8274b260a0cb6
```

O candidato TP-RDMA com prompt curto também terminou `rc=0`, saída `a`,
prefill 18,83 tok/s; a produção cap 128 terminou `rc=0`, saída `a`, prefill
19,06 tok/s. Os valores de geração desses smokes são de um único resultado e
não são autoridade.

Os testes CPU focados pós-rebuild passaram: `test_qwen4exp_loader`, `state`,
`qsa`, `gdn`, `hc`, `ple`, `output` e `moe`, todos `rc=0` (os testes reportam
`qwen4exp ...: ok`). O teste Vulkan de paridade completo não foi repetido
depois dos faults. Portanto, o estado correto é **smoke/paridade parcial,
promoção não autorizada**, não “full-chunk provado correto”.

Não houve alterações em seleção de experts, pesos, quantização, transporte,
DeepSeek ou kernels de decode.

## 11. Perfil pós-candidato e estágio dominante

### Produção cap 128, ctx 2048

Foram registrados 16 batches. Um batch tardio teve aproximadamente:

```text
batch pos=1920 n=128 total=10472,53 ms disp=43557 barr=38565
batch_attn_qsa: 12 chamadas, 17,18 ms host
batch_moe:      48 chamadas, 0,28 ms host
batch_attn_gdn: 36 chamadas, 0,18 ms host
```

### Candidato cap 2048

```text
batch pos=0 n=2048 total=75539,02 ms disp=644133 barr=570021
batch_attn_qsa: 12 chamadas, 553,20 ms host, 642048 disp/568320 barr
batch_moe:      48 chamadas, 25,91 ms host
batch_attn_gdn: 36 chamadas, 7,58 ms host
```

Esses tempos são host-side de gravação/encadeamento assíncrono; não são
medidas de duração GPU por estágio e não devem ser somados como se fossem
tempo de execução. O perfil de 2048 terminou associado a page fault/reset e é
inválido para throughput.

A última autoridade limpa do plano (`ctx=32768`, antes desta campanha) é:

| estágio prefill N=128 | fração histórica |
|---|---:|
| MoE | 52,7% |
| GDN | 34,3% |
| QSA projection | 5,8% |
| QSA output/attention | restante |
| HC | ~2,4% |

Conclusão provisória: reduzir 16→1 fronteiras é promissor, mas a forma atual
move o custo para um command buffer monolítico e não prova que o MoE grouped em
si ficou mais barato. O próximo perfil seguro precisa medir o consumidor MoE
isoladamente, não apenas o lote causal inteiro.

## 12. Cooperative-matrix properties da 780M

A consulta standalone `/tmp/ds4_vk_coopmat_props` usou apenas
`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` (sem modelo/dispatch):

```text
device=AMD Radeon 780M Graphics (RADV PHOENIX), result=0, count=14
```

Todas as entradas são `M=N=K=16`, `scope=3 (SUBGROUP)`. Mapeamento Vulkan dos
tipos: `0=FLOAT16`, `1=FLOAT32`, `3=SINT8`, `5=SINT32`, `7=UINT8`,
`9=UINT32`.

| entradas | A × B → C/R | saturating |
|---|---|---|
| 0 | UINT8 × UINT8 → UINT32 | não |
| 1–2 | UINT8 × UINT8 → SINT32 | não / sim |
| 3 | UINT8 × SINT8 → UINT32 | não |
| 4–5 | UINT8 × SINT8 → SINT32 | não / sim |
| 6 | SINT8 × UINT8 → UINT32 | não |
| 7–8 | SINT8 × UINT8 → SINT32 | não / sim |
| 9 | SINT8 × SINT8 → UINT32 | não |
| 10–11 | SINT8 × SINT8 → SINT32 | não / sim |
| 12 | FLOAT16 × FLOAT16 → FLOAT16 | não |
| 13 | **FLOAT16 × FLOAT16 → FLOAT32** | não |

O dump detalhado também está disponível no startup do `ds4` via
`DS4_VK_DUMP_COOPMAT=1`; a variável é somente diagnóstica. A propriedade real
não autoriza assumir tiles M=32/64/128: o dispositivo expôs somente 16.

## 13. WMMA microbench e ISA

O SPIR-V já existente `vulkan/shaders/spv/vk_mb_coopmat.spv` contém
`OpCapability CooperativeMatrixKHR`, `OpCooperativeMatrixLoadKHR`,
`OpCooperativeMatrixMulAddKHR` e `OpCooperativeMatrixStoreKHR`. Isso demonstra
que o shader fonte foi compilado com a extensão, não que o ACO atual emitiu uma
sequência útil no workload real.

Uma tentativa do `./tests/test_vk_microbench` produziu AMDGPU GPUVM
permission fault, timeout/reset do ring gfx e device wedged. Por segurança,
não foi repetida. Consequentemente:

```text
WMMA microbench atual: NOT VALIDATED
final ACO ISA atual:    NOT AVAILABLE
threshold sweep:        NOT RUN
Qwen WMMA A/B:          NOT RUN
TP-EP + WMMA A/B:       NOT RUN
```

O histórico do commit `3fef21e` reportou, em outra execução/estado de driver,
FP16 coopmat 16×16 com 1,554 ms/2764 GFLOP/s contra FMA 8,871 ms/484 GFLOP/s.
Esse resultado é somente referência histórica e não pode fechar o gate desta
campanha.

## 14. Decisão de adequação do WMMA routed-MoE

A geometria medida não é suficiente para selecionar WMMA automaticamente:

* em R=128, a maioria dos experts fica abaixo de 16 rows;
* em R=512, o p50 é aproximadamente 6 rows, embora o p95/max tenham caudas
  acima de 16/128;
* todos os tiles expostos são 16×16×16, então padding de experts pequenos pode
  dominar;
* IQ2_XS/IQ3_XXS/IQ4_NL são formatos GGUF de blocos, não matrizes INT4 nativas;
  reinterpretar bits como int4 seria incorreto;
* uma primeira implementação correta teria de dequantizar um tile para FP16,
  e o custo dessa conversão ainda não foi medido.

Assim, WMMA routed-MoE fica **adiado**. A sequência correta continua sendo:

```text
true full-chunk count/scan/compact + grouped M×K seguro
 -> histograma real após o consumidor
 -> microbench FP16 FMA vs cooperative matrix
 -> escolher gate/up ou down pelo perfil
 -> sweep 16/32/64/128 somente para prefill
```

WMMA denso permanece candidato independente; um resultado negativo no MoE
quantizado não invalida a infraestrutura para projeções FP16 limpas.

## 15. A/B TP-EP

Não foi feito um matrix de cinco repetições TCP/RDMA para o candidato. Isso foi
intencional: depois do fault em 4096 e do perfil inseguro em 2048, insistir em
world=2 multiplicaria o mesmo command-buffer de risco sem isolar MoE. O que foi
validado foi um smoke RDMA com a telemetria de rows/expert:

| modo | chunk | prefill | saída | estado |
|---|---:|---:|---|---|
| TP-RDMA produção | 128 | 19,06 tok/s | `a` | smoke `rc=0` |
| TP-RDMA candidato | 512 | 18,83 tok/s | `a` | smoke `rc=0` |
| TP-TCP candidato | — | — | — | não executado |

Os logs de líder/worker são
`/tmp/qwen-geom-leader-128.log`/`worker-128.log` e
`/tmp/qwen-fullchunk-geom-leader3.log`/`worker3.log`. O worker não registrou
fault novo nesta dupla. Isso não é uma promoção TP: o fast RDMA e o transporte
continuam exatamente como no handoff final, e a autoridade distribuída segue
world1 ~10,11, TP-TCP ~11,29, TP-RDMA ~11,57 tok/s em decode.

## 16. Source-diff protection map

Funções/áreas tocadas nesta campanha:

| símbolo/área | classificação | efeito DeepSeek |
|---|---|---|
| bloco de workspace e seletor `DS4_QWEN_EXPERIMENTAL_FULLCHUNK` em `ds4.c` | QWEN_ONLY | nenhum |
| `qwen_vulkan_executor_eval_batch` | QWEN_ONLY | nenhum; executor Qwen |
| `qwen_vulkan_report_grouped_geometry` | QWEN_ONLY | nenhum; chamado apenas pelo bridge Qwen TP |
| chamada de telemetria em `qwen_vulkan_moe_batch_tp` | QWEN_ONLY | nenhum |
| allowlist/política das variáveis Qwen | QWEN_ONLY | nenhum |
| dump `DS4_VK_DUMP_COOPMAT` em `vulkan/vk_setup.c` | SHARED_VULKAN, diagnóstico inerte por default | nenhum sem env |
| `ds4_tp.c`, ownership/row gate DeepSeek, framing RDMA | **não modificados nesta campanha** | preservados |

O worktree já estava sujo de campanhas anteriores e contém alterações
compartilhadas históricas; a tabela acima é o mapa desta campanha. Não houve
modificação semântica em `DEEPSEEK_PATH`. O build regenerou headers SPIR-V
existentes, mas nenhum shader MoE novo foi promovido.

## 17. Testes e segurança

Passaram após o rebuild, sem carga Vulkan longa: `test_qwen4exp_moe`,
`loader`, `state`, `qsa`, `gdn`, `hc`, `ple` e `output`. `git diff --check`
continua apontando apenas trailing whitespace preexistente em
`tests/test_vulkan_parity.c` (linhas 3924–3925), não introduzido pelo
full-chunk.

O caminho padrão permanece:

```text
Qwen Vulkan policy: prefill=auto_chunk/default
moe_rowlists=default grouped (F2 v2)
full-chunk candidate: OFF
```

O diagnóstico é explicitamente inválido para inferência se ligado. Não há
flag que o habilite implicitamente por world size, RDMA, Vulkan ou por ser MoE.
O limite 2048 e a rejeição por memória são guardas adicionais; não são uma
garantia contra bugs do driver.

## 18. Promoção/rejeição

### Full-chunk

**Rejeitado para default e mantido quarentenado.**

Motivos medidos:

1. 512 e 1024 não melhoraram prefill.
2. 2048 mostrou ganho grande, mas somente em dois pares não perfilados; o
   perfil introduziu 644k dispatches e terminou em fault/reset.
3. O ganho mistura todas as etapas do executor, não é atribuição MoE.
4. Não houve cinco repetições intercaladas, A/B TCP/RDMA completo, paridade de
   logits/estado em 16k ou teste patológico.
5. O candidate “full chunk” não é ainda o consumidor grouped M×K previsto no
   plano.

### WMMA

**Não implementado, não promovido e não selecionado.** Não existe threshold,
kernel Qwen, ACO ISA ou A/B de modelo nesta campanha. Isso é uma decisão de
segurança e de causalidade, não uma conclusão de que cooperative matrix nunca
será útil.

### DeepSeek/TP-EP

**Inalterados e congelados.** O fast RDMA Qwen continua sendo a autoridade
distribuída; nenhuma alteração experimental é default para DeepSeek.

## 19. Estado final da tabela

| área | estado final |
|---|---|
| TP-EP Qwen fast RDMA/async merge | FROZEN/PROMOTED (fora do escopo de mudança) |
| F2 v2 grouped block-major por batch | PROMOTED (baseline) |
| seletor bounded full-chunk 512–2048 | REJECTED/QUARANTINED |
| true full-chunk grouped M×K | TODO |
| cooperative-matrix capability query | TEST concluído |
| WMMA microbench com ACO final | BLOCKED/NOT VALIDATED |
| routed-MoE WMMA | TODO, depois de full-chunk |
| dense/QSA WMMA | TODO independente |
| GQA/KV, wide loads, Q4_0, long-context, PLE | TODO |
| DeepSeek path | FROZEN, sem mudança nesta campanha |

## 20. Única recomendação seguinte

Depois de recuperar uma sessão Vulkan/driver limpa, implementar **um
consumidor Qwen-only verdadeiro de full-chunk grouped M×K** (counts/scan/compact
32-bit, ownership local, tile com reuso de peso e limite seguro ≤2048), mantendo
o transporte e todos os kernels de decode congelados; só após esse A/B MoE puro
voltar ao microbench/WMMA.
