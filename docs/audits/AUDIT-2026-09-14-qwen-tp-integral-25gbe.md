# Auditoria dos planos TP–EP Qwen e plano de TP entre dois nós de 25 GbE

> **Atualização de direção e requisito, 15/09/2026:** a
> [referência de scaling EP](REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md)
> passa a orientar a implementação. Meta atual **1,2×–1,5× em prefill e
> geração**; EP é a linha principal e TP-expert permanece congelado.
> As metas e a sequência P0–P6 abaixo documentam o planejamento anterior.

Data: 14/09/2026. Escopo: Qwen3.8-Flash-Next-UD-Q2_K_XL, implementação `qwen4_exp`, Vulkan/8700G, dois ranks. Primário: **8700G + 96 GB**. Secundário: **8700G + 48 GB**, conforme informação do usuário; o upgrade futuro não é premissa deste plano.

**Atualização de requisito do usuário, 14/09/2026:** o objetivo final é **TP ≥1,5× o single-node**, substituindo o critério anterior de +10%. Para decode, usar a mediana do single-node contemporâneo no mesmo workload; o controle v19 de 15,11 t/s dá uma referência provisória de ≥22,665 t/s (≈22,67), ou ≤44,121 ms/token. Ganhos intermediários menores não encerram a meta. A revisão da implementação posterior está em [AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md](AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md).

## 1. Decisão

**TP em todas as grandes famílias de cálculo é tecnicamente viável neste modelo e o enlace de 25 GbE não o inviabiliza pelo volume de ativações. Não está demonstrado que TP puro nos experts seja superior a TP do denso com EP nos experts. Tampouco é vantajoso dividir literalmente cada operação.**

A recomendação é construir uma implementação com duas decisões independentes:

1. **Distribuir o denso de verdade:** projeções de entrada, cabeças e estado GDN/QSA, projeções de saída e head de vocabulário. Isso elimina trabalho que hoje continua replicado. É uma direção mais promissora que continuar acrescentando reduções para dividir somente a última projeção de cada bloco.
2. **Comparar os experts em EP e em TP:** manter EP como controle funcional e implementar TP por dimensão intermediária como candidato, com a mesma redução FFN já existente. O TP dos experts pode reduzir desequilíbrio no decode sem aumentar o número de coletivas, mas seu ganho incremental precisa pagar kernels menores, mais experts visitados por rank e um novo layout dos pesos.

O resultado desejado pode ser TP puro para as matrizes grandes ou TP denso + EP, escolhido por medidas. Router, RMSNorm, residual, controles pequenos e inicialmente HC/PLE devem permanecer replicados quando isso for mais barato. Isso é compatível com uma arquitetura TP; não é necessário distribuir cada multiplicação elementar para chamá-la assim.

**Não promover os splits ATTN/GDN atuais a default apenas porque suas ilhas passaram.** O GDN atual perde prefill e nem divide o decode. Há um plano detalhado abaixo para testar a alternativa com marcos de continuidade e abandono, sem prometer um speedup ainda não medido.

**O flake está encerrado:** ajuste de VDD, evidência pós-fix e confirmação explícita do usuário. Esta auditoria não propõe repetir memtest, reabrir a atribuição a hardware ou usar o flake como bloqueador. A validação numérica indicada abaixo é a necessária para novas partições aritméticas.

## 2. Método e identidade da evidência

Foram lidos o plano §143, as auditorias de 11 e 13/09, os handoffs recentes, fontes C/GLSL, manifestos e logs da campanha. Os resultados de velocidade e hashes de stdout abaixo foram extraídos/recalculados dos arquivos, sem nova inferência. Houve consulta somente leitura ao sysfs local: `rocep1s0f0/ports/1` informa `ACTIVE`, `Ethernet`, `25 Gb/sec`; `enp1s0f0np0` informa 25000 Mb/s e MTU 9000. Não houve benchmark novo de rede, execução GPU, rebuild, alteração de defaults, deploy ou mudança no worker.

Identidade local auditada:

| Artefato | SHA-256 |
|---|---|
| `ds4` | `c36381679af0f6e531a1a6f2c4a8d04916fb485e595bee2e11852f4ed3df6589` |
| `ds4.c` | `5c9e53237fc0d0e03d8145ae05d5f36f6d20c73c934d9825b885ce10e70fe9c6` |
| `ds4_tp.c` | `239ddbdb9c6bf56f565b322f23480cb7f616ad35412ca81892e3150d08549f1a` |
| `ds4_vulkan.c` | `1e8ae9d6517864edd9614d6d3c44308d9448cb5961b25055b7168f101a3f47d6` |
| `ds4_qwen4exp.c` | `45cb1417cfedeee49d515bbe4e92ed4a3d4864825fbe077aa7d98d19747c208d` |

O HEAD é `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`, mas o worktree contém numerosas alterações anteriores; HEAD sozinho não identifica esta implementação. Os manifestos v18 registram os hashes dos dois nós na ocasião dos runs. A identidade corrente do worker não foi consultada nesta auditoria.

Termos utilizados: **confirmado** por código/log; **estimativa** calculada com premissas explícitas; **hipótese** a medir; **proposta** ainda não implementada. Linhas dos fontes citadas correspondem ao snapshot acima.

## 3. O que os números mais recentes demonstram

Diretório-base dos artefatos: [campanha v4/v18](../handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/). Workload v18: story2k, aproximadamente 2012 tokens de entrada, contexto 4096, geração 32, greedy, seed 42. O par usa p50 e `FAST_MAX_ROWS=64`, `FAST_RING=4`.

| Artefato | Binário conhecido | Prefill t/s | Geração t/s | SHA stdout, prefixo |
|---|---|---:|---:|---|
| `v18-single-postedit-r1.log` | sem manifesto próprio no arquivo consultado | 53,04 | 15,48 | `02139cf84638a329` |
| `v18-base-story2k-r1-leader.log` | `bb0d5fc3…` | 48,05 | 14,94 | `956b2bb277e47e60` |
| `v18-gdn-split-story2k-r1-leader.log` | `bb0d5fc3…`, direct2 | 40,27 | 15,13 | `02139cf84638a329` |
| `v18-gdn-split-story2k-r2-leader.log` | `bb0d5fc3…`, direct2 | 40,32 | 15,04 | `02139cf84638a329` |
| `v18-gdn-split-story2k-r3-leader.log` | `c3638167…`, token-tiled | 44,41 | 15,10 | `02139cf84638a329` |
| `v18-attn-gdn-split-story2k-r2-leader.log` | `c3638167…`, token-tiled | 44,79 | 14,99 | `0052304ce1e9f3d8` |

Referência complementar pós-VDD: os sete primeiros smokes v17, no `395ea3eb…`, têm medianas **52,51/15,20**; os três seguintes, no `bb0d5fc3…`, **52,57/15,21**. Não agregar os dez como se fossem um único binário.

Conclusões permitidas:

- O par base está abaixo das referências single-node recentes. Contra a amostra de 53,04/15,48, a diferença é −9,41% no prefill e −3,49% na geração. É uma comparação descritiva, não um A/B causal no mesmo build.
- GDN token-tiled fica −7,58% em prefill contra o par base registrado; ATTN+GDN fica −6,78%. O baseline `bb0d5fc3` e o candidato `c3638167` diferem, portanto falta reexecutar o base no build final.
- O ganho de 14,94 para 15,10 t/s não demonstra aceleração do GDN de decode: **esse split está desligado para `n_tokens < 2`**. Diferentes trajetórias de prefill também podem selecionar experts diferentes durante a geração.
- `02139cf8…` do GDN coincide com o stdout single-node deste fixture, enquanto o par base tem outro stdout. Isso é evidência útil, mas texto igual não prova que todos os tensores sejam equivalentes; texto diferente também não prova automaticamente bug quando houve reassociação documentada.
- Single-node usa `batch_cap=128`; o par, `batch_cap=64`. O prefill do par ainda força QSA token-wise. Há diferenças de executor e geometria além da comunicação.

### 3.1 A atribuição de −7,6% ao boundary é excessivamente conclusiva

O handoff chama a perda inteira de “custo do boundary” e diz que os gates ATTN se escondem no custo GDN. Os dados mostram **regressão líquida da variante**, não sua decomposição causal.

Para 2012 tokens, 48,05 → 44,41 t/s significa aproximadamente **+3,43 s**. Com 32 chunks e 36 gates GDN adicionais por chunk, são 1152 gates; o quociente é **2,98 ms líquidos por gate adicional**. Esse número inclui mudança de kernel, espera pelo peer, submissões, transporte, efeitos sobre outras etapas e diferenças de build. Não é uma medição de latência RDMA.

O piso de serialização no fio para os parciais GDN de todo esse prefill é apenas `2012 × 36 × 2560 × 4 / 3,125e9 ≈ 0,237 s` por direção, antes dos overheads. Logo, há bastante custo fora da serialização ideal dos bytes; sua origem precisa de instrumentação do caminho crítico.

Do mesmo modo, 44,79 > 44,41 em runs isolados não prova overlap entre ATTN e GDN: são tipos de camadas distintos. Repetição intercalada e trace de dependências são necessários para alegar ocultação de latência.

## 4. Auditoria da implementação e revisão do plano anterior

### A1 — Alta: chamar o estado atual de TP denso completo superestima a economia

**Confirmado.** `qwen_vulkan_gdn_ssm_out_kslice_batch` em `ds4.c:60132` quantiza os 6144 valores completos e contrai metade de K. A recorrência anterior continua com os 48 value heads e 16 Q/K heads. `qwen_vulkan_tp_gdn_split_enabled` (`:64519`) restringe o caminho ao prefill. O QSA split (`:65252`) divide `attn_output`, com Q/K/V, indexador, atenção e KV ainda replicados.

A ilha mede corretamente a projeção; não mede metade do bloco GDN/QSA. O teste Q6 melhorou substancialmente: janela inteira contra full, CPU double, todos os elementos, finitude e partições de blocos. Reutilizá-lo. A economia relevante passa a ser **todo o trecho produtor local até a projeção de saída**, pagando uma redução por bloco.

### A2 — Alta: o gargalo histórico do router não descreve o default atual

**Confirmado.** `qwen_vulkan_moe_batch` (`ds4.c:57578–57647`) só usa a ponte host com digest exato quando pedida; o caminho normal chama o seletor device com ownership. O handoff de 11/09 §14.1 já registrava a redução do trabalho host.

Não repetir a recomendação antiga de “eliminar readback do router” como se ainda fosse a principal tarefa pendente. Tampouco usar os ~0,01 ms de tempo host de chamada como latência completa de uma coletiva: produtor GPU, espera, transporte e retomada ficam fora ou sobrepostos a essa medição.

### A3 — Alta: QSA token-wise e cap 64 são desvantagens de executor ainda presentes

**Confirmado.** `qwen_vulkan_qsa_batched_enabled` (`ds4.c:63564`) retorna false sob TP, inclusive com override solicitado. `ds4.c:54638` fixa o auto-cap TP em 64. O comentário do primeiro helper ainda fundamenta a decisão em cap 16, hoje obsoleto.

O flake resolvido não prova, por si só, a validade de todas as variantes batched. Mas é adequado requalificar QSA batched no hardware corrigido, com entradas fixas, antes de construir mais splits. Comparar primeiro cap 64 em ambos os regimes para isolar executor; depois comparar o melhor cap seguro de cada regime para decidir o produto.

### A4 — Alta: transporte ainda precisa de contrato efetivo por conexão

**Confirmado.** O guard denso (`ds4.c:64426`) melhorou e valida rows/ring/teto estimados. Ainda duplica política por env, usa `header_estimate=64` e não recebe a capacidade efetivamente negociada do transporte. O default do fast helper continua **16 rows/ring 8** (`ds4_tp.c:2693–2734`), enquanto o executor usa cap 64.

O despacho big-gate (`ds4_tp.c:3305`) escolhe fast ou legacy a cada tamanho. O fast ring posta receives antecipados no mesmo QP. O guard das novas projeções não torna o framing uniforme de todas as sessões FFN, nem resolve por construção prefill → decode → novo prefill. Isso é uma lacuna de protocolo a fechar, **não uma reabertura da causa do flake**.

Para cap 128, um parcial F32 ocupa 1.310.720 bytes, excedendo o teto atual de 1 MiB antes mesmo do header. O plano não pode propor simplesmente `FAST_MAX_ROWS=128`. É necessário fragmentar o payload lógico ou aumentar e negociar capacidades reais. O ring de receives de rede não é um pipeline de cálculo entre camadas.

### A5 — Alta: TP puro não economiza uma comunicação de dispatch que o EP atual não faz

**Confirmado.** Ambos os ranks já recebem o mesmo fluxo de tokens, calculam router global e reduzem **um vetor agregado `[rows][2560]` por FFN**. Não há neste caminho o all-to-all convencional de tokens por expert. O shared split já pode entrar no mesmo parcial (`ds4.c:57638`), com flag default 0.

Portanto, a defesa de TP puro precisa ser **balanceamento, leitura de pesos, ocupação e economia do denso**, não “remover all-to-all do EP”. TP denso + EP e TP denso + TP dos experts podem ter o mesmo número de coletivas de camada.

### A6 — Alta: não se pode fundir ATTN/GDN e FFN em uma única soma atravessando o HC

**Confirmado pelo grafo** em `ds4.c:66620–66730`: HC mix → GDN/QSA → soma do bloco → HC combine → HC mix FFN → router/experts → soma FFN → HC combine. O FFN depende da saída global do bloco anterior e de não linearidades.

É válida a soma de routed + shared locais antes da **mesma** redução FFN. Não é válida a remoção da redução anterior ao HC/router pela soma cega de parciais ATTN e FFN. Um pipeline pode adiantar CPU ou trabalho independente; não torna essas dependências inexistentes. Na geração de uma sequência, o próximo token depende do atual.

### A7 — Alta: o layout EP atual não serve para TP puro com memória limitada

**Confirmado.** `qwen4exp_model_map_sharded_spans` (`ds4.c:8254`) recorta intervalos contíguos de experts inteiros e opcionalmente linhas do head. Ele não compacta K de cada linha do down de todos os experts. Os novos kslice densos também continuam acessando pesos completos da arena.

Em TP dos experts, cada rank precisa de metade do intermediário de **todos os 512 experts**. As linhas gate/up são recortáveis; no down, os meios de linha ficam intercalados. Para IQ4_NL, K=640 contém 20 blocos de 32 valores: 360 bytes por linha; cada metade ocupa 180 bytes. Ambos os ranks tocariam essencialmente as mesmas páginas se apenas excluíssem a metade lógica dos elementos.

São até `48 × 512 × 2560 = 62.914.560` fragmentos de linha down no inventário uniforme. Não tentar representar cada meio de linha como span de mmap/arena: coalescência e páginas anulam a economia, ou o número de ranges explode. **Rank-packs compactos, sem requantizar os pesos, são parte obrigatória da entrega**, especialmente no secundário de 48 GB.

### A8 — Média: os contratos de identidade ainda não descrevem todo o schedule

O hello já negocia ATTN e GDN, e o papel ATTN/posição é carregado pela tag em `proposal_id`; esses avanços devem ser preservados. Porém `ds4_engine_tp_gate_schedule` (`ds4.c:77503`) ainda anuncia uma progressão de FFN por camada e seu comentário declara o denso todo replicado. `DS4_QWEN_TP_SHARED_SPLIT` não aparece entre os bits de flags do hello em `ds4_tp.c:2151`.

Isso não impede necessariamente o big-gate atual, que tem identidade própria, mas é insuficiente como ABI para múltiplas modalidades novas. Negociar **a configuração efetiva**, incluindo layout, modo expert, heads, chunks e coletivas; rejeitar shared assimétrico e casos em que um rank desativa um split por capacidade local.

O manifesto também precisa de correção: `leader_model_bytes=10946624` em v18 é o tamanho apenas do primeiro arquivo GGUF. O próprio log registra 73,45 GiB de tamanho lógico do modelo multipart. Incluir tamanhos e identidade de todas as partes e do layout importado; não interpretar aquele campo como memória do modelo.

### A9 — Alta para planejamento: HC não aceita um kslice seguido de qualquer epílogo local

O HC real tem quatro streams, down `10240→320`, `SiLU(low/4)`, quantização/reconstrução Q8_0, up `320→10240`, sigmoid por elemento e soma entre streams (`ds4.c:58780–58925`, `vk_qwen_hc_reduce_rows.comp`).

Se dividir K do down, a soma global precede SiLU. Se dividir K do up, a soma global precede sigmoid. **Aplicar SiLU/sigmoid em parciais e depois somar muda a função**, não apenas sua associatividade. Há cerca de 97 HC mixers por token lógico completo: dois por camada e o de saída. Eles podem multiplicar a quantidade de sincronizações; priorizá-los por último continua correto, mas “mesmo molde kslice + redução própria” precisa de desenho explícito.

## 5. Viabilidade no enlace de 25 GbE

### 5.1 O orçamento de bytes é pequeno

Uma placa em cada ponta fornece **um enlace de 25 Gb/s por direção**, não 50 Gb/s em uma direção. Full duplex permite troca simultânea. O teto bruto por direção é `25e9/8 = 3,125 GB/s` (decimal). Payload útil será menor; esta auditoria não mediu sua taxa real.

Para a arquitetura com residual replicado, duas pontas podem trocar seus parciais e ambas somar localmente: cada rank envia S e recebe S por redução; não é necessário somar artificialmente as duas direções no denominador do enlace. O caminho auditado usa SEND/RECV em slab registrado, com `memcpy`, serviço CPU e semáforos Vulkan (`ds4_tp.c:2842`, `ds4_vulkan.c:1650`). Não assumir GPU-direct nem latência ponta a ponta igual à anunciada para a NIC.

Com hidden=2560 e F32: `S(M)=M × 2560 × 4`.

| M, tokens por chunk | Bytes por parcial | Tempo bruto de serialização por direção |
|---:|---:|---:|
| 1 | 10.240 = 10 KiB | 3,28 µs |
| 64 | 655.360 = 640 KiB | 0,210 ms |
| 128 | 1.310.720 = 1,25 MiB | 0,419 ms |
| 256 | 2.621.440 = 2,5 MiB | 0,839 ms |

Com HC/PLE replicados, o alvo tem uma redução ATTN **ou** GDN e uma FFN por camada: **96 reduções por token de decode**, ou 96 por chunk de prefill. O shared particionado entra na FFN. O head tem comunicação própria no final.

Isso representa **983.040 bytes enviados por rank por token**, e o mesmo recebido. Piso no fio: **0,315 ms/token**. A 20 tokens/s, aproximadamente **19,66 MB/s por direção**, só 0,63% do teto bruto. Mesmo a 100 tokens/s de prefill são 98,3 MB/s médios por direção. O tráfego chega em rajadas dependentes; baixa utilização média não significa espera zero.

Comparação: EP atual envia cerca de 491.520 bytes/token em 48 reduções. Distribuir o denso dobra esse volume, ainda muito longe de saturar 25 GbE nesses regimes. Os pesos ficam locais após carregamento; **não se transmite o modelo nem o estado GDN inteiro a cada token**.

### 5.2 O orçamento de latência é decisivo

Modelo para decode, com tempos na trajetória crítica:

`T2 ≈ T_rep + Σ max(C0_bloco, C1_bloco) + Σ custo_exposto_coletiva + T_head_controle`

O custo exposto inclui submissão/serviço/visibilidade/cópias/transporte/merge, descontando overlap demonstrado. Não somar timestamps inclusivos de pais e filhos, nem contar a espera do produtor novamente como compute.

Se `α` for o custo exposto fixo médio por coletiva, além da serialização dos bytes:

| α hipotético | 48 gates | 96 gates |
|---:|---:|---:|
| 50 µs | 2,40 ms/token | 4,80 ms/token |
| 100 µs | 4,80 ms/token | 9,60 ms/token |
| 200 µs | 9,60 ms/token | 19,20 ms/token |

**São cenários, não medidas do cluster.** No prefill, o termo fixo é amortizado por M; os bytes por token não desaparecem aumentando M. A fronteira crítica de cada camada também continua existindo.

Com a meta corrigida para **1,5×**, usar o controle v19 de 15,11 t/s como escala provisória: single-node custa 66,18 ms/token e TP precisa de ≤44,12 ms/token. Se 70% daquele tempo fosse divisível perfeitamente, o compute resultante seria 43,02 ms e sobrariam apenas **1,10 ms/token para todo o overhead**. Com 80% divisível, seriam 39,71 ms de compute e 4,41 ms de overhead; com 90%, 36,40 ms e 7,72 ms. As frações são cenários, não medições. Sem overhead, já seria necessário dividir pelo menos dois terços do tempo original. Assim, 20 t/s não cumpre a meta para esse baseline; medir o perfil atual e o custo exposto das coletivas antes de prometer ≥22,67 t/s.

Por bloco, a condição mínima de ganho é `C_full > max(C0,C1) + G_exposto`. Dividir só um `ssm_out` que custa 0,1714 ms na ilha e cai para 0,0899 ms economiza ~81,5 µs **naquela geometria**. Uma fronteira acima disso já consome a economia. Distribuir também QKV/Z/recorrência aumenta o trabalho economizado pela mesma redução; essa é a vantagem estrutural procurada.

### 5.3 TP dos experts versus EP, isoladamente

Para top-10, EP 50/50 não significa cinco experts selecionados em cada rank por token. Se a seleção fosse uniforme, sem reposição entre 512 experts, com 256 por rank, o número de hits seria hipergeométrico e `E[max(hits0,hits1)] ≈ 6,218`. TP ideal faria dez meios-experts por rank, equivalentes a cinco inteiros.

Nesse modelo simplificado, a parcela routed poderia passar de 6,218 para 5 unidades: **~19,6% menos tempo da parcela routed**, não 2× no modelo inteiro. Frequências reais, reutilização, kernels agrupados e heterogeneidade podem alterar totalmente o resultado. Medir os hits e tempos dos ranks.

Riscos do TP dos experts: out_dim gate/up cai de 640 para 320; K do down cai de 640 para 320; cada rank visita todos os experts selecionados; dimensões menores podem perder eficiência WMMA/rows16. EP de prefill já oferece a cada expert owned todos os tokens que o selecionaram. Não atribuir a TP um aumento automático de reutilização por expert.

A documentação de inferência do [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/legacy/advanced/expert-parallelism.md) confirma que TP reparte os pesos de cada expert, enquanto EP reparte experts inteiros; são alternativas legítimas. Isso valida a arquitetura, não seu desempenho nestes 8700G.

## 6. Memória: projeto obrigatório para 96 GB + 48 GB

O log v18 registra:

| Item | Single-node primário | Par base, por log do líder |
|---|---:|---:|
| Arena selecionada GPU | 46,62 GiB | 25,16 GiB |
| Previsão de admissão, antes da margem | 57,43 GiB | 35,97 GiB |
| Margem Qwen registrada | 4 GiB | 4 GiB |
| Cap efetivo | 128 | 64 |

No par, 35,97 = 25,16 de arena + 8 de headroom de ranges + 2,25 de reserva de contexto + 0,56 de cache Q6-WMMA. São estimativas do admission planner, não pico RSS medido. Validar `MemAvailable`, GTT e pressão durante execução em cada nó. O handoff informa GTT de 42 GiB no worker; reconsultar na próxima campanha, sem inferir isso apenas de RAM instalada.

O próprio `v18-base-story2k-r1-worker.log` confirma a mesma previsão no secundário e registra **MemAvailable=44,53 GiB** na admissão. A conta de 35,97 + 4 = 39,97 GiB ficava cerca de 4,56 GiB abaixo desse disponível. Isso sustenta a viabilidade atual com mais força que uma comparação apenas com os 48 GB nominais, mas ainda não substitui o pico observado.

As grandezas tornam **plausível e já operacional** o Q2_K_XL distribuído no secundário de 48 GB. Não tornam plausível duplicar lá a arena inteira de 46,62 GiB mais workspace/SO. O limite deve vir do nó menor. Não usar p75 só porque a capacidade de RAM do primário é o dobro: ambos têm 8700G, e mais capacidade não implica dobro de throughput de memória ou GPU. O histórico também registra p75 regressivo; medir assimetria de velocidade antes de alterar a divisão.

Com EP base e denso replicado, uma decomposição aproximada é:

`E + R = 46,62; E/2 + R = 25,16 → E ≈ 42,92 GiB; R ≈ 3,70 GiB`.

Assim, TP dos experts **não reduz pela metade de novo** os 25,16 GiB: a fração de experts já está dividida. Ele deve manter cerca de 21,46 GiB de experts por rank, com resíduos replicados/particionados adicionais. Dividir todo o restante grande teria piso aproximado de 23,31 GiB de arena por rank, antes de alinhamento, metadados, caches e scratch. Ganho adicional de arena é da ordem de poucos GiB, não dezenas. A tabela PLE é host-only e acessada seletivamente: seu tamanho lógico no GGUF não deve virar uma alocação residente obrigatória em nenhum rank.

Para contexto 4096, manter como critério inicial a previsão total incluindo margem abaixo da capacidade disponível e teto GTT, com folga observada durante carregamento e execução. Não congelar “cabem 48 GB” para todo contexto: KV, rowlists, scratch, caches pré-decodificados e packs de pesos crescem por regras distintas.

O upgrade do secundário ajudará a testar chunks/contextos maiores e caches. Ele não remove fronteiras por camada nem é requisito para a implementação proposta. Duas réplicas completas world=1 tampouco são a alternativa imediata sob os atuais 48 GB do worker.

## 7. Arquitetura proposta

### 7.1 Contrato comum

Estado residual `[M][4][2560]` inicialmente replicado. Os dois ranks recebem os mesmos tokens e posições. Cada operação grande tem descriptor com dimensões globais/locais, offsets, mapa de heads, tipo/layout de peso, bloco de quantização, papel de coletiva e versão.

Modos independentes, com nomes de configuração ainda **propostos**: `expert_mode=ep|tp`, `dense_mode=replicated|heads`, `hc_mode=replicated|...`. Não dar novos significados silenciosos a `--tp-expert-percent`. Em expert TP, a divisão de canais inicial é 50/50; percent de ownership EP não rege esse layout.

Uma configuração negociada única deve preceder alocação dependente e inferência: identidade das três partes GGUF, hash do pack, ABI de partição, modelo, world, modo expert, mapas de heads, shared/vocab, dtype da comunicação, M efetivo, máximo lógico/físico de payload, fragmentação e framing da conexão. Divergência falha antes do primeiro gate.

### 7.2 Experts em TP e shared

Para cada expert e ambos os ranks:

1. Router e top-10 globais idênticos, mantidos no device. Rank 0 possui canais `[0,320)` e rank 1 `[320,640)` de **cada** expert.
2. Gate/up projetam `2560→320`; aplicar SwiGLU local. Preservar o contrato de ativação IQ2_XS/IQ3_XXS usado no respectivo caminho de produção.
3. Quantizar o mid local em Q8_0. Fronteira 320 é múltipla de 32; são dez blocos locais completos. Down IQ4_NL contrai `320→2560` com pesos compactos.
4. Aplicar pesos de rota na mesma posição semântica da referência e acumular os dez slots locais em ordem determinística. O rank produz um único vetor de 2560, não dez vetores na rede.
5. Shared TP usa `2560→320→2560` e adiciona seu parcial escalado uma vez ao routed local. A redução FFN soma os dois ranks; HC consome a saída global.

Q8_K de gate/up usa blocos de 256 sobre o input completo 2560; não se corta esse eixo. Mid/down IQ4_NL usa blocos de 32, portanto 320 é válido. Não transportar a regra “tudo deve ser múltiplo de 256” para essa operação, nem habilitar o layout em outro GGUF sem inspecionar seus tipos.

Kernels necessários: gate/up selected e grouped com N local=320; down selected/grouped/WMMA com K local=320, strides locais e quantização compatível. Reavaliar thresholds que dependem de `m_e`, N e K. No modo TP, rowlists preservam os 512 IDs globais; remover o filtro de ownership EP sem confundir isso com “todos os pesos completos”.

### 7.3 GDN: particionar value heads e estado, depois Q/K

Dimensões reais: 16 Q/K heads, 48 value heads, estado 128, QKV com `2×2048+6144=10240` saídas, Z com 6144. São 36 camadas GDN.

**Primeira entrega:** 24 value heads contíguos por rank, com V/Z/alpha/beta, convolução dos canais locais e estado recorrente local; manter os 16 Q/K heads replicados. Cada rank produz 3072 valores de saída e contrai sua janela de `ssm_out`; uma redução `[M][2560]` antes do HC combine. Serve a decode e prefill; não limitar a `n_tokens≥2`.

**Atenção ao mapeamento:** o shader atual usa `qk_head = head % qk_heads` (`vk_gdn_recurrence_prefill_col4.comp:93`). Dividir value heads em `[0,24)`/`[24,48)` e Q/K em duas metades contíguas de oito está **errado**: cada metade de values usa todos os Q/K heads.

**Segunda entrega, se o perfil justificar:** particionar por grupos reais de Q/K. Rank 0 possui Q/K 0..7 e values `{0..7,16..23,32..39}`; rank 1 possui Q/K 8..15 e values complementares. Pack/reindexar V, Z, controles, convolução, estado e colunas `ssm_out` com o mesmo mapa. Cada faixa de oito heads contém 1024 valores, alinhada em 256. O `ssm_out` não é mais uma única janela contígua no tensor original: usar pack com blocos permutados ou operador por faixas, e revalidar a ordem de acumulação.

Quantização da saída recorrente é por blocos Q8_K de 256, logo dois value heads de 128 devem ficar juntos e preservar ordem interna. RMS por value head continua local. Não requer all-gather do estado nem de todos os valores recorrentes a cada token. Medir a primeira entrega, que replica Q/K pequenos, antes de pagar a complexidade da segunda.

### 7.4 QSA: heads alinhados ao GQA

Dimensões: 24 query heads, dois KV heads, head_dim=256, 12 camadas QSA. Alvo: 12 query heads + respectivo KV head por rank, após validar o mapeamento GQA dos kernels.

Recortar rows Q/gate e K/V; normalização, RoPE, atenção e KV são locais. Manter indexador/seleção QSA replicados inicialmente, garantindo os mesmos índices causais; não criar coletiva adicional para uma etapa pequena. A saída local tem 3072 valores, alinhada a Q8_K=256 e à metade de K do Q5_K `attn_output`.

Uma redução `[M][2560]` sucede o output e precede HC combine. Para prefill, integrar o caminho batched validado e preservar o contrato de arredondamento F16/split-K do QSA. Não substituir o kernel de produção por uma variante escalar apenas porque aceita offsets.

KV deve ser alocado por cabeças locais no layout definitivo; o modo transitório com KV replicado precisa estar explícito no manifest e no orçamento de memória. Compressão, posições, selected indices, reset e checkpoint continuam com coordenadas globais.

### 7.5 Head, HC, residual e PLE

Head: reutilizar vocab split `248320/2=124160` linhas por rank. Greedy troca candidato `(logit, id global)` com desempate determinístico; sampling exato precisa reunir logits ou implementar amostragem distribuída equivalente, sem escolher entre dois argmax locais. O mecanismo lazy existente é o ponto inicial. O peso Q4_K `2560×248320` tem 357.580.800 bytes, aproximadamente 341 MiB, e cada metade cerca de 170,5 MiB; não reutilizar estimativas históricas de GiB de outro head.

HC: manter replicado até perfil mostrar que domina o caminho restante. Comparar três desenhos, todos condicionais:

| Desenho | Operação | Custo adicional por mixer |
|---|---|---|
| HC-A | down/low replicados; up particionado por faixa de features em cada stream; sigmoid e soma de streams locais | all-gather da saída mixed: 1280 F32 enviados por rank |
| HC-B | down por 160 outputs; SiLU/Q8_0 locais; all-gather do low; up por features como A | duas coletivas: 160 F32 + 1280 F32 enviados por rank |
| HC-C | down por 160 outputs; SiLU/Q8_0 locais; up K-sliced com saída full; somar antes do sigmoid | uma redução de 10240 F32 por rank |

No HC-B, 160 é múltiplo de 32, preservando os blocos Q8_0 do low. No up por features, cada rank possui 1280 features de cada um dos quatro streams; soma localmente os quatro streams completos de sua faixa, depois reúne o mixed. Isso evita uma redução global de 10240 valores. Normas/inject permanecem replicados inicialmente.

Com 97 mixers, HC-A adiciona até 97 coletivas: total 193; HC-B, 194: total 290. HC-C fica em 193 coletivas, mas envia quatro vezes o hidden por mixer. Esses totais mostram por que “TP em tudo” pode ser pior mesmo com bytes relativamente baixos. O mixer final é calculado apenas quando o head é necessário; não multiplicá-lo por todos os tokens do prefill se apenas o último tiver logits.

Residual, RMSNorm, inject pequeno e PLE permanecem replicados na primeira versão. PLE mantém tabela host-only e staging seletivo; uma futura partição deve preservar n-grams e histórico de convolução. Não transformar uma otimização de memória em tráfego por token maior que o compute economizado.

## 8. Plano de implementação por entregas

### P0 — Fixar a referência de desempenho e o contrato de sucesso

**Entregável:** matriz reprodutível no mesmo build e perfil atual completo.

1. Executar world=1 no primário, EP base, shared split, vocab split, GDN saída e ATTN+GDN saída com manifest de configuração efetiva. Usar `c3638167` ou build auditado equivalente em todos os casos.
2. Começar por story2k/c4096; cinco repetições válidas intercaladas de cada A/B, após aquecimento consistente. Separar startup, prefill, TTFT, decode p50/p95, energia se disponível e tempo total.
3. Fazer comparação causal com chunk 64 igual e comparação operacional com cap ótimo seguro de cada modo. Nunca esconder a diferença de cap/QSA/kernel dentro do rótulo “só TP”.
4. Usar teacher forcing/fixed tokens para comparar custo por estágio com a mesma sequência de experts; também medir greedy livre E2E. Registrar os dois resultados separadamente.
5. Coletar um perfil completo, com contagem e cobertura de todas as 48 camadas/chunks: HC, projeções GDN, recorrência, QSA, routed/shared, head, espera do peer e retomada. Não usar perfis truncados como somas do modelo todo.

**Saída:** baseline atual de tempo e memória; lista dos três maiores trechos replicados e seus custos. Se o default corrigido de transporte/executor já superar single-node, isso não encerra a comparação TP/EP, mas estabelece o controle correto para os passos seguintes.

### P1 — Coletiva coerente com o executor e chunks maiores

**Arquivos:** `ds4_tp.c/.h`, contrato GPU em `ds4_gpu.h`, serviço/kick em `ds4_vulkan.c`, política de cap em `ds4.c`, testes de transporte existentes.

1. Introduzir descriptor de coletiva com session/epoch, token inicial, rows, layer, papel, seq, bytes lógicos, dtype/layout, fragmento e geração do buffer. Usar o mesmo descriptor nos ranks e no profiler.
2. Negociar framing e capacidade **por conexão**, inclusive as sessões seguintes. Eliminar a seleção implícita fast/legacy por payload sob receives pendentes. Fallback deve ser simétrico, com estado drenado/recriado ou encerramento explícito; não misturar protocolos no mesmo QP.
3. Desacoplar chunk de compute de fragmento físico de transporte. Primeiro usar fragments de até 64 rows: M=128 usa dois; M=256 usa quatro. Reconstituir uma operação lógica e liberar o consumer só depois de todos os fragmentos. Evitar um handshake TCP por fragmento.
4. Dimensionar slots de envio/recebimento pelo máximo negociado, sem constante de header estimada. Garantir lifetime até SEND completion e consumo GPU. Dois buffers são um ponto inicial; ampliar ring apenas se houver trabalho independente em voo.
5. Preservar dependências de visibilidade GPU→host→rede→host→GPU na ordenação das submissões. Instrumentar custos e validar, sem atribuir retroativamente qualquer flake ao transporte.
6. Medir rede isolada para 10 KiB, 640 KiB, 1,25/2,5 MiB e medir a **coletiva com produtor/consumer GPU**, com skew controlado, latência p50/p95 e taxa útil. Medição de NIC não substitui o segundo teste.
7. Requalificar QSA batched e varrer M=64/128/256 quando a admissão do secundário permitir. Cada rank anuncia os caps admissíveis; negociar um único cap pertencente à interseção antes do início. Memória local diferente não pode produzir quantidades de rows diferentes silenciosamente. Manter a ordem causal do cache.

**Saída:** pipeline do executor com tempos atribuíveis, sessões repetidas seguras e capacidade de testar M maior. Aumentar M não é condição suficiente de ganho nem justificativa para ultrapassar memória do nó menor.

### P2 — Rank-packs e TP dos experts, preservando EP como comparação

**Arquivos:** loader/model-map em `ds4.c`, descritores em `ds4_qwen4exp.h`, APIs em `ds4_gpu.h`, dispatch em `ds4_vulkan.c`, kernels selected/grouped sob `vulkan/shaders/`; testes de MoE/loader.

1. Criar packer em C, integrado ao ferramental do projeto, que leia os GGUF por blocos e escreva layout local compacto sem dequantizar/requantizar os pesos. Processar em streaming; não precisar de modelo completo mais cópia completa em RAM.
2. Manifesto do pack: hash da origem multipart, ABI, rank/world, intervalos/permutação, tipos, dimensões, offsets, alinhamento, tamanhos e checksums. Gerar em arquivo temporário e finalizar atomicamente após validação. Cache invalidado por identidade e layout.
3. Gate/up: copiar 320 rows por expert. Down: copiar os dez blocos IQ4_NL correspondentes por output row para linhas de 180 bytes, com padding/alinhamento explicitamente tratados. Nunca presumir `original_stride == local_stride`.
4. Manter PLE fora da arena. Separar cache de pack em disco de caches WMMA pré-decodificados em RAM; estes últimos precisam de admissão própria.
5. Implementar selected M=1 primeiro, depois grouped prefill com referência das famílias atuais. Uma redução FFN agregada, shared incluído quando particionado. Comparar dez meios-experts contra os hits EP reais por camada.
6. Rodar ilhas locais dos dois shards no primário, sem rede, reconstruindo a soma; depois par. Validar picos de carregamento e execução no secundário, não apenas tamanho final dos arquivos.

**Saída e decisão:** adotar expert TP só se superar EP com o mesmo modo denso e o mesmo schedule. Se o ganho não pagar a complexidade, continuar P3 com EP. O packer denso e os descritores continuam úteis.

### P3 — GDN por heads: principal mudança arquitetural

**Arquivos:** caminhos `qwen_vulkan_gdn_control_batch`, `qwen_vulkan_gdn_recurrence_batch` e executor M=1 em `ds4.c`; estado Qwen em `ds4_qwen4exp.c/.h`; shaders de conv, normalize, recurrence e Q6.

1. Implementar V/Z/controle/estado locais com 24 heads e Q/K replicados, usando global head offset explícito. Verificar em ilhas a leitura do Q/K correspondente para cada value head, particularmente rank 1.
2. Adaptar packs de projeções e os strides de QKV/conv; preservar a história da convolução causal entre chunks e tokens. Projetar e alocar somente estado owned; formato de checkpoint inclui mapa de heads.
3. Evoluir Q6 kslice existente para consumir ativação compacta local: hoje exige linha completa. Quantização local de blocos completos deve ser idêntica à quantização desses blocos no full. Reusar o espelho token-tiled no prefill e direct2 ou vencedor medido no decode.
4. Uma redução ATTN-role por camada GDN, para decode e prefill, antes do HC. Validar que residual replicado volta ao mesmo estado global nos dois ranks.
5. Medir economia de todo GDN contra o custo exposto da redução. Só depois implementar a partição de Q/K por grupos módulo 16 do §7.3, se o restante replicado justificar.

**Saída:** GDN dividido em ambos os regimes, com estado e projeções locais; ganho do bloco global positivo. Não aprovar uma ilha rápida se o E2E regredir.

### P4 — QSA por heads e head de vocabulário

1. Recortar Q/gate e KV por grupos GQA, com 12 Q heads e um KV head local. Estender o packer e o allocator de cache.
2. Integrar QSA prefill batched qualificado em P1; manter indexador/selected replicados. Validar causalidade em todas as fronteiras de chunk e compressão.
3. Output Q5 com K local=3072 e ativação Q8_K local; preservar o kernel e o arredondamento usados em produção. Uma redução de hidden por camada QSA.
4. Requalificar vocab split com o novo estado de entrada: greedy, empates, sampling com logits completos, logits solicitados pelo usuário e continuidade de sessão. Não mudar o contrato de sampling em busca de um número de tok/s.
5. Comparar TP denso + EP contra TP denso + expert TP. Essa comparação separa a vantagem de dividir denso da vantagem de eliminar EP.

**Saída:** candidato com 96 coletivas principais e head final, medido contra single-node e contra o melhor EP. Publicar memória de KV/estado efetivamente poupada.

### P5 — HC e executor, somente pelo perfil residual

1. Medir HC depois de P3/P4. Comparar fusões locais com HC-A/B/C antes de implementar divisão ampla.
2. Prototipar a opção de menor custo previsto numa ilha completa do mixer, não só no matvec. Quantificar ganho, bytes e coletivas novas, inclusive a dependência antes de sigmoid.
3. Se escolher HC-A/B, preservar todos os quatro streams por faixa de features; se escolher HC-C, reduzir up antes do epílogo não linear. Testar quantização e normalização separadamente.
4. Pipeline somente de subchunks causalmente válidos ou trabalho independente demonstrado pelo grafo. Não paralelizar tokens de uma mesma sequência ignorando estado recorrente/KV.

**Saída:** promover HC distribuído apenas quando melhorar o E2E. Deixar HC replicado é um resultado válido e possivelmente ótimo para 25 GbE/duas APUs.

### P6 — Qualificação e promoção

Matriz mínima:

| Eixo | Casos |
|---|---|
| Correção das ilhas | M=1,2,3,17,64,128; janelas completas/parciais; todos os elementos; NaN/Inf; CPU double e operador GPU base |
| Expert TP | primeiros/últimos IDs, tipos por camada, gate/up separados e formatos aceitos, slots repetidos entre tokens, referência da soma dos shards |
| GDN | rank 1 e mapa módulo; decode após prefill; chunks ímpares; reset, clone, rewind/replay, restauração e continuação do estado |
| QSA | profundidades 0/1k/8k e 32k se memória admitir; limite de chunk, compressão e contexto; índices selecionados/KV |
| E2E | ENSO como smoke; story/security em 128/512/2048/8192; story2k com ≥256 tokens gerados para latência; sampling com seed |
| Transporte | TCP referência e RDMA; M variável/tail; novo prefill após decode; flags assimétricas; fragmento incompleto; peer lento/morto; teardown sem hang |
| Recursos | pico RAM/GTT, page faults/swap, clocks/temperatura dos dois nós; carregar e descarregar sem sobrepor processos pesados |

Gate numérico: reutilizar tolerâncias das ilhas e adicionar limites documentados de erro absoluto/RMS por estágio, logits e estado sob tokens fixos. Não exigir bit-exatidão universal de uma soma reassociada, mas também não aprovar só por ausência de NaN ou por hash curto de texto. Divergência precisa estar limitada e explicada antes da promoção.

Gate final de desempenho, corrigido por instrução do usuário: **mediana de throughput de decode TP ≥1,5× a mediana single-node contemporânea**, p95 sem regressão maior que 5%, e **prefill sem perda maior que 2%** no workload prioritário; obter também melhora contra a melhor configuração TP–EP. O requisito de 1,5× substitui a proposta anterior de +10%; não é resultado já obtido nem deve ser exigido isoladamente de cada etapa intermediária. Reportar também a razão de prefill e TTFT separadamente: o piso de não regressão de prefill não autoriza dizer que ele foi acelerado 1,5×. Diferenças de 1–2% não justificam declarar a meta final cumprida. Se o ganho for só de capacidade/contexto ou throughput de múltiplas requisições, rotular assim.

Seguir os snapshots/telemetria previstos em `docs/AGENT.md` nas futuras execuções GPU. Reutilizar `tests/test_q5_kslice`, `tests/test_q6_kslice`, testes de Qwen state/GDN/MoE/attention e testes TP, acrescentando casos que verifiquem as novas semânticas. Mudanças comuns de transporte exigem os smokes de regressão DeepSeek previstos no projeto.

**Promoção:** presets e defaults somente após os gates; rollback explícito para EP/denso replicado; manter manifesto das configurações vencedoras por workload. Não condicionar o início do trabalho ao upgrade do worker.

## 9. Mudanças recomendadas na prioridade dos planos anteriores

Este documento revisa a sequência futura de §143.38 e do handoff de 14/09, preservando os registros históricos:

| Direção anterior | Revisão |
|---|---|
| Flake como obstáculo ou próximo A/B de estabilidade | Encerrado por VDD; retirar do caminho crítico |
| Amortizar apenas `ssm_out`, depois HC | Primeiro medir coletivas/executor; distribuir produtor e estado GDN pela mesma redução |
| Ring por token como solução de pipeline | Ring físico não remove dependências; preferir chunk lógico maior com framing seguro e fragmentação |
| “Parcial combinado” ATTN/GDN/FFN | Combinar somente contribuições da mesma fronteira; shared+routed é válido |
| Projeção partida equivale a metade do bloco | Registrar separadamente projeções de entrada, estado/atenção, saída e bytes residentes |
| TP puro certamente melhor pela rede disponível | Rede compatível; comparar expert TP e EP sob o mesmo denso dividido |
| HC pelo mesmo molde kslice | Adiar e selecionar desenho que respeite SiLU/sigmoid e custo de coletivas |
| Mais RAM no líder justifica mais experts | Usar capacidade para admissão, velocidade para balanceamento; iniciar 50/50 |

Ordem recomendada: **P0 referência → P1 coletivas/executor → P2 packs e expert TP → P3 GDN heads → P4 QSA/head → P5 HC condicional → P6 promoção**. P2 tem um ponto de decisão: se expert TP perder, manter EP e continuar a divisão do denso. Não descartar a infraestrutura existente nem fazer uma troca total antes de provar o primeiro bloco.

## 10. Fontes e rastreabilidade

Fontes locais principais:

- [Plano Qwen](../../plan_qwen.md), §§143.4–143.11, 143.19 e 143.27–143.38.
- [Auditoria TP–EP de 11/09](AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md), especialmente addenda §§14–16; o diagnóstico inicial de router foi posteriormente corrigido.
- [Auditoria de retomada de 13/09](AUDIT-2026-09-13-qwen-tp-retomada.md), com achados de operador/profiler/protocolo; parte já resolvida pela infraestrutura promovida.
- [Implementação da auditoria](../handoffs/HANDOFF-2026-09-13-qwen-tp-audit-implementation.md) e [promoção/Q6-GDN](../handoffs/HANDOFF-2026-09-14-qwen-tp-promotion-gdn-kslice.md).
- [Transporte e topologia de 06/09](../handoffs/HANDOFF-2026-09-06-qwen-tp-ep-final-rdma-optimization.md).
- [Fontes do executor/loader](../../ds4.c), [perfil/estado Qwen](../../ds4_qwen4exp.c), [transporte](../../ds4_tp.c), [Vulkan](../../ds4_vulkan.c), [teste Q6](../../tests/test_q6_kslice.c).
- [Shader de recorrência GDN](../../vulkan/shaders/vk_gdn_recurrence_prefill_col4.comp) e [epílogo HC](../../vulkan/shaders/vk_qwen_hc_reduce_rows.comp).

Fontes externas primárias consultadas em 14/09/2026:

- [NVIDIA ConnectX-4 Lx — product brief](https://network.nvidia.com/files/doc-2020/pb-connectx-4-lx-en-card.pdf): capacidade Ethernet e RoCE da família. Não foi usado o marketing de latência da NIC como medida do executor Vulkan.
- [TensorRT-LLM — Expert Parallelism](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/legacy/advanced/expert-parallelism.md): diferença entre partição tensorial de cada expert e ownership de experts completos.
- [Megatron-LM, Shoeybi et al.](https://arxiv.org/abs/1909.08053): referência conceitual de paralelismo dentro das camadas. Seus resultados de treinamento em GPUs não são extrapolados para o cluster desta auditoria.

Verificações locais desta entrega: todos os links relativos resolvem; cálculos de bytes das matrizes e do tráfego foram recalculados; o mapa GDN proposto cobre exatamente os 48 value heads sem repetição, com oito Q/K heads e doze blocos Q8_K completos por rank. Essas verificações são aritméticas/documentais e não constituem execução dos futuros kernels.

Os valores de rede/speedup projetado deste documento são cálculos próprios com premissas declaradas; as velocidades observadas pertencem aos logs locais especificados. A única alteração desta auditoria é este documento separado.
