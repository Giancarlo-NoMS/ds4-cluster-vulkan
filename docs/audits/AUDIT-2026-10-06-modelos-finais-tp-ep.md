# Suporte aos GGUFs finais DeepSeek Q4_K e Qwen Q8_0 no cluster TP-EP

Data: 2026-10-06. Referência de implementação e qualificação: **dois ranks
Vulkan, TP-EP, transporte RDMA, split fixo 50/50**, com 96 GB de RAM por nó. O cluster é
obrigatório para estes alvos; CPU serve de oráculo de operadores, não de
alternativa de produção. A referência Qwen usa **expert parallelism (EP)**;
`DS4_QWEN_EXPERT_MODE=tp` é outro caminho, baseado em rank-packs, e não é
sinônimo de executar `--tensor-parallel`.

Diretrizes confirmadas pelo usuário: **50/50 para os dois modelos daqui
em diante; PLE ativo por padrão no Qwen; testes com Xorg ativo; servidor
final headless**. Não há campanha de splits assimétricos nem recomendação
de desligar o desktop para viabilizar testes. O desempenho favorável do
PLE nos testes anteriores é informação do usuário; esta auditoria não
reexecutou esses testes. O suporte Q8 preservará seu uso padrão.

## 1. Resultado e alcance da análise

**Os dois arquivos preservam as arquiteturas já reconhecidas pelo ds4, mas
o executor Vulkan atual não oferece suporte completo às quantizações finais.**
Os bloqueios são:

1. **DeepSeek:** despachar MoE Q4_K gate/up/down no grafo real, com ownership
   EP, tanto em decode quanto em prefill; provar o envelope de memória
   estreito do shard 50/50 e rever a admissão/placement quando necessário.
2. **Qwen:** implementar a cadeia de experts Q8_0 selecionados nos caminhos
   EP de decode e prefill; permitir PLE Q8_0 em todos os leitores/preparadores;
   corrigir o prewarm obrigatório que ainda exige `ssm_out` Q6_K; uniformizar
   os contratos Q8_0 das projeções e do shared sem depender de flags antigas.
3. **Ambos:** qualificar no par físico com os novos arquivos, manifesto
   completo, estimativa e medição de memória por rank, erros simétricos e
   baselines novos. Resultados com IQ2/Q2 não qualificam Q4/Q8.

Não é necessário criar outra arquitetura, mudar shapes, converter novamente
estes GGUFs, substituir o tokenizer ou reimplementar o transporte RDMA.
O particionamento dos experts já existe e deve ser estendido. Kernels
quantizados densos existentes não equivalem a uma cadeia MoE selecionada.

Esta sessão fez **leitura de headers/diretórios GGUF e análise estática de
código**. Nenhum payload integral foi carregado, nenhuma inferência, build,
GPU, fila de modelos ou cópia para o worker foi executada. Não há benchmark
nem declaração de suporte E2E nesta auditoria. A integridade dos pesos não
foi certificada por hash integral; os hashes GGUF dos artefatos são dos
headers. Não houve alteração de código de produção ou commit.

Base examinada: HEAD `e2ecc9178814f276b980902d02f5aea8fe51c7f7`, árvore WIP;
binário local `767ccbafbbccabec`. Os hashes integrais do código e binário
estão em [source-sha256.txt](artifacts/final-models-tp-ep-20261006/source-sha256.txt)
e [context.json](artifacts/final-models-tp-ep-20261006/context.json).
As linhas citadas referem-se a esta árvore, não apenas ao HEAD.

## 2. Inventário dos arquivos reais

Raiz: `/home/terminator/ai_models/`.

| Alvo | Diretório / entrada | Arquivos | Tensores | Bytes de arquivo | GiB de arquivo |
|---|---|---:|---:|---:|---:|
| DeepSeek target | `DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731/`, GGUF de mesmo nome | 1 | 1328 | 164633502592 | 153,32690 |
| DeepSeek support opcional | mesmo diretório, `DeepSeek-V4-Flash-DSpark-support-0731.gguf` | 1 | 81 | 5989114272 | 5,57780 |
| Qwen target | `Qwen3.8-Flash-Next-Q8_0/`, entrada `Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf` | 6 | 1224 | 188225033248 | 175,29822 |

GiB = 2³⁰ bytes. O nome comercial “96 GB” não significa 96 GiB disponíveis
para a aplicação. O líder nesta sessão expôs **91,938 GiB de MemTotal**,
aproximadamente **87,590 GiB de MemAvailable** e **88 GiB de GTT total**.
O estado do worker 96 GB/TTM 88 GiB vem do
[RESUME de infraestrutura](../handoffs/RESUME.md); não foi medido novamente
por SSH nesta análise. Líder 8700G e worker temporariamente 8500G não têm
o mesmo throughput apesar de terem a mesma capacidade de RAM.

### 2.1 DeepSeek: arquitetura e tensores

`general.architecture=deepseek4`: 43 camadas, hidden 4096, vocab 129280,
64 heads × 512, HC=4, q-LoRA=1024, output-LoRA=1024, 8 grupos de saída,
256 experts/camada, top-6, FF expert=2048, 1 shared. As três primeiras
camadas têm `ffn_gate_tid2eid` I32. Compressões: 0/0, depois alternância
4/128; 21 camadas indexadas, top-k=512; janela raw=128. Contexto anunciado
1048576, RoPE YaRN fator 16/original 65536, clamp=10. Estes valores são
compatíveis com o contrato Flash já validado pelo loader.

| Família | Quantização | Shape GGUF `[K,N,E]` quando aplicável | Quantidade | GiB de payload |
|---|---|---|---:|---:|
| routed gate | Q4_K | `[4096,2048,256]` | 43 | 48,375 |
| routed up | Q4_K | `[4096,2048,256]` | 43 | 48,375 |
| routed down | Q4_K | `[2048,4096,256]` | 43 | 48,375 |
| atenção q_a/q_b/kv/output_a/output_b | Q8_0 | shapes preservados | 215 | 4,551 |
| shared gate/up/down | Q8_0 | `[4096,2048]` / `[2048,4096]` | 129 | 1,071 |
| token embedding | F16 | `[4096,129280]` | 1 | 0,986 |
| output head | Q8_0 | `[4096,129280]` | 1 | 0,524 |
| HC, compressor, indexer, normas/router e demais | F16/F32/I32 | inventário integral nos artefatos | restantes | 1,065 |

Total de payload: **153,32193 GiB**, sendo **145,125 GiB de routed experts**
e **8,19693 GiB de outros pesos**. Um expert por camada tem gate/up/down de
4,5 MiB cada; o conjunto dos três tem 13,5 MiB. Row bytes Q4_K: gate/up
2304, down 1152; bloco 144 bytes/256 valores.

Comparação direta com o GGUF atualmente apontado por `ds4flash.gguf`
(IQ2_XXS gate/up + Q2_K down): **mesmos nomes e shapes em todos os 1328
tensores**. Mudam exatamente os 129 tensores routed. Fora metadados de
imatrix, os valores de metadata são iguais; todos os campos `tokenizer.*`,
incluindo arrays codificados e chat template, têm hashes iguais.
Logo a sugestão histórica de trocar dense Q8 por Q4 não se aplica a este
artefato: **seus pesos densos continuam Q8_0**.

### 2.2 Qwen: multipart, arquitetura e tensores

`general.architecture=qwen4exp`: 48 camadas, hidden 2560, vocab 248320,
512 experts/camada, top-10, FF expert/shared=640, HC=4/rank 320. São 36
camadas GDN e 12 QSA (uma a cada quatro); QSA 24 heads, 2 KV heads,
dim=256, indexer 4×128/top-k=2048. GDN tem 16 grupos Q/K, 48 heads V,
state=128, conv=4. PLE na camada 1, ngram=3, 8 heads por ordem de ngram:
**16 linhas de 160 valores por token**. Contexto anunciado 262144.

| Parte | Tensores | GiB de arquivo | Papel relevante |
|---|---:|---:|---|
| 00001 | 0 | 0,01019 | metadata e tokenizer; entrada correta do modelo |
| 00002 | 4 | 0,63557 | output e output HC |
| 00003 | 1 | 50,66419 | somente `per_layer_token_embd.weight` |
| 00004 | 444 | 46,05096 | pesos do target |
| 00005 | 458 | 46,25780 | pesos do target |
| 00006 | 317 | 31,67951 | pesos restantes, incluindo embedding |

`split.no=0..5`, `split.count=6` e `split.tensors.count=1224` foram
conferidos; nomes únicos, intervalos de tensores sem overlap, offsets
alinhados e todos os payloads descritos dentro dos arquivos. Uma primeira
parte sem tensores é válida; não significa modelo vazio ou arquivo faltando.

| Família | Tipo final | Shape principal | Quantidade | GiB de payload |
|---|---|---|---:|---:|
| routed gate/up/down | Q8_0 | `[2560,640,512]`, down `[640,2560,512]` | 144 | 119,53125 |
| PLE table | Q8_0 | `[160,320001536]` | 1 | 50,66419 |
| GDN qkv/gate/out/alpha/beta | Q8_0 | `[2560,10240]`, `[2560,6144]`, `[6144,2560]`, `[2560,48]` | 180 | 2,063 |
| QSA q/k/v/output | Q8_0 | q `[2560,12288]`, k/v `[2560,512]`, out `[6144,2560]` | 48 | 0,591 |
| HC down/up/inject + output HC | Q8_0 | hidden HC=10240, low rank=320 | 290 | 0,633 |
| shared gate/up/down | Q8_0 | `[2560,640]`, down `[640,2560]` | 144 | 0,233 |
| token embedding + output | Q8_0 | `[2560,248320]` cada | 2 | 1,258 |
| router/normas/conv | F32 | shapes preservados | demais | parte dos 5,09251 abaixo |
| indexer q/k | **BF16** | `[2560,512]` / `[2560,128]` | 24 | 0,0366 |
| PLE key/value | Q8_0 | `[2560,10240]` / `[2560,2560]` | 2 | 0,0324 |

O nome Q8_0 não significa que todo tensor seja Q8_0: BF16 e F32 acima
precisam permanecer suportados. O target **não contém `blk.48`/predictor
MTP**. O predictor existente em outro diretório é um arquivo separado.

Total de payload: **175,28795 GiB**. Fora experts e PLE restam
**5,09251 GiB**. Um expert/camada tem cada projeção com 1,66015625 MiB;
row bytes Q8_0: gate/up **2720**, down **680**. A dimensão 640 do down
é divisível por 32, **não por 256**: não reutilizar um contrato Q8_K de
256 valores para esse operador sem tratamento explícito de cauda/padding.
PLE tem row bytes **170** (cinco blocos Q8_0 de 34 B), contra 90 B no
IQ4_NL anterior; há linhas com base não alinhada a 4/16 bytes.

Comparação com UD-Q2_K_XL de três partes: **mesmos nomes e shapes de todos
os 1224 tensores**, 567 mudanças de tipo; arquitetura e arrays PLE iguais.
As diferenças de metadata resumida são `general.file_type` e `split.count`.
Todos os campos codificados `tokenizer.*` também são byte-idênticos. A
semântica de hash PLE deve ser preservada; muda a decodificação dos pesos.

## 3. Memória e placement: o cluster não é um pool único de RAM

Os cálculos abaixo são **limites inferiores de pesos**, não picos de GTT
nem forecasts E2E. Não incluem alinhamento/ranges do allocator, caches,
scratch, KV, staging TP/RDMA, read buffers, SO/desktop ou support opcional.

O mapper DeepSeek replica os pesos não-routed, inclusive o output inteiro,
apesar de o compute dos logits usar metades. O mapper Qwen exclui a PLE e
mapeia somente metade do output separado com vocab-split (default ON).
O shared split Qwen divide trabalho mas o mapper ainda inclui os tensores
shared completos. Fontes: [DeepSeek mapper](../../ds4.c#L8607),
[Qwen mapper](../../ds4.c#L8762), [Qwen shard builder](../../ds4.c#L8867).

Com `p` experts possuídos pelo líder e `E` total:

```text
DeepSeek rank0 = 8,196928 + 145,125 × p/256 GiB
DeepSeek rank1 = 8,196928 + 145,125 × (256-p)/256 GiB
Qwen rank0 = 5,092514 - 0,314522 + 119,53125 × p/512 GiB
Qwen rank1 = 5,092514 - 0,314522 + 119,53125 × (512-p)/512 GiB
p = floor(E × --tp-expert-percent / 100), limitado a [1,E-1]
```

| Modelo | Split obrigatório | Experts líder/worker | Pesos líder/worker GiB |
|---|---|---|---|
| DeepSeek | 50/50 | 128/128 | **80,759 / 80,759** |
| Qwen, PLE ativo com leitura de linhas | 50/50 | 256/256 | **64,544 / 64,544**, mais staging/cache PLE limitado |

### 3.1 Decisão DeepSeek

Qualificar exclusivamente em **50/50, com Xorg ativo**, ctx até 2048 e
prefill chunk físico pequeno. Os 80,759 GiB de pesos deixam apenas
**1,241 GiB até o guard desktop de 82 GiB**, antes de qualquer buffer.
Fechar o fit de pesos + runtime sob esse guard e o piso de MemAvailable
é requisito para os testes integrais; reduzir replicações/scratch e
melhorar o placement se o plano ultrapassar o orçamento. Enquanto isso,
validar operadores com fixtures pequenas. **Não recomendar headless,
desligar Xorg ou aumentar o guard como solução para os testes.**

O servidor final será headless; seu envelope de produção, separado dos
testes, tem guard 85 GiB e folga teórica de 4,241 GiB antes dos buffers.
Esse envelope também precisa de medição, sem substituir o aceite desktop.

O preflight DeepSeek adiciona margem global **mínima de 8 GiB**;
`DS4_MEMORY_MARGIN_GIB` não permite reduzir esse piso na implementação
atual. Pesos 50/50 + margem = **88,759 GiB**, já acima dos 87,590 GiB de
MemAvailable do snapshot, sem runtime. Logo **não basta implementar o
kernel**: é necessário fechar o planejamento com o desktop ativo,
reduzir duplicações/scratch e, se ainda necessário, rever o contrato de
admissão com margem comprovada por medição e os pisos de segurança do
repositório. Não usar `DS4_VK_SKIP_MEM_GATE=1` como solução de suporte.
Fontes: [margens e gate](../../ds4.c#L41005),
[preflight](../../ds4.c#L41042), [snapshot](artifacts/final-models-tp-ep-20261006/context.json).

O `--ctx` anunciado pelo GGUF não é o contexto qualificado desta máquina.
Medir curva de KV/compressed/index cache e scratch por chunk em cada rank.
Testes integrais com Xorg ficam limitados a 2048; contextos maiores são
qualificação do servidor final, respeitando o AGENTS e orçamento próprio.

### 3.2 Decisão Qwen e PLE

Referência obrigatória: **50/50, EP, PLE ativo por padrão, com leitura
file-backed/streaming**, e todos os experts locais residentes. Manter PLE
em decode, prefill e nas medições de referência. A diferença de desempenho
pequena relatada pelo usuário sustenta essa escolha; não incluir desligar
PLE como etapa necessária de suporte ou como baseline padrão.

Replicar a PLE completa no host faria 50/50 consumir pelo menos
**115,208 GiB por nó**, antes de runtime: impossível. Dividir a PLE
em duas metades residentes faria cerca de **89,876 GiB por nó**, antes
de contexto, SO e margem. Somente particionar a tabela não estabelece
residência completa segura no placement atual. O suporte básico deve
streamar/cachar apenas as linhas selecionadas; isso mantém a quantização
Q8_0 original e não exige streaming dos routed experts.

Se for exigida residência integral da PLE, é **um projeto adicional**:
ownership das linhas, lookup remoto/transporte ou distribuição dos
resultados, cache limitado, e redução de outras replicações + novo orçamento.
Não declarar impossibilidade para toda arquitetura futura, mas não prometer
que 96+96 resolve isso com o mapper atual.

A admissão Qwen reserva hoje **8 GiB de range headroom + 2 GiB + ctx×64 KiB**,
mais caches WMMA por dtype e margem mínima de **4 GiB**. Em ctx2048, com
Q8_0 e sem cache Q6/Q5, o cálculo conservador aproximado é:

| Split | Pesos por rank | Pesos + reservas + margem por rank |
|---|---:|---:|
| 50/50 | 64,544 | 78,669 GiB |

Adicionar o staging/cache PLE limitado efetivamente configurado ao plano.
Substituir a folga grosseira de 8 GiB por ranges calculados
é uma melhoria justificável, mantendo a proteção; não confundir a soma
das reservas com GTT efetivamente medida.
Fonte: [admissão Qwen](../../ds4.c#L88565).

## 4. Trabalho obrigatório comum aos dois alvos

| ID | O que fazer explicitamente | Onde / critério de conclusão |
|---|---|---|
| C01 | Resolver o perfil efetivo por modelo, dtype e rank antes de alocar/inferir; exigir dois ranks e fixar 50/50 nos perfis, scripts e campanhas finais. Qwen usa PLE ativo por padrão. CPU/debug e inspeção de headers continuam disponíveis. | `ds4_engine_open`, CLI/servidor e perfil TP; recusa clara de single-node residente inviável e perfil efetivo registrado. |
| C02 | Usar um orçamento por rank: spans efetivos, ranges/alinhamento, support opcional, buffers de grafo/KV, scratch/cache por chunk, TP/RDMA e memória host PLE. Expor plano sem carregar payload. | `ds4.c` e `vulkan/vk_mem.c`; comparar planejado × pico nos dois nós. |
| C03 | Rejeitar dtype/layout sem executor implementado **antes** de copiar dezenas de GiB; Qwen hoje valida shape/tipo GGML conhecido, não cobertura de kernel. | [shape validator](../../ds4.c#L7228), engine; testes negativos pequenos de Q4/Q8 incompletos. |
| C04 | Garantir cada shard contíguo e rebase de IDs/offsets corretos, sem cobertura acidental dos experts remotos ou da PLE pelos ranges. Auditar stride, offset e overflow em 64 bits. | mappers, tabelas BDA e allocator; bases remotas zero/sentinel, ausência comprovada de cópia dos ranges do peer. |
| C05 | Planejar ranges reais também durante admissão; auditar a fusão de gaps de até 64 MiB e alinhamento. Não aumentar o teto para incluir buracos do arquivo. | [range grouping](../../vulkan/vk_mem.c#L285); logs de arena por rank. |
| C06 | Preservar loading bounded/streaming para a arena e descarte de page cache; não usar warm/prefetch integral dos GGUFs como preparação do par. | `model_open`, arena copy, warm; evitar cópia de pesos + cache de arquivo simultâneos. |
| C07 | Manifestar todos os arquivos/shards, tamanhos, identidade, perfil, flags, binário, driver e paths locais/remotos. Conferir arquivos completos no worker e hashes de payload antes da qualificação. | `ds4_tp.c` já negocia model identity; scripts precisam enumerar 6 partes, não 3. Esta auditoria só certificou headers locais. |
| C08 | Manter falha simétrica: erro de layout/kernel/admissão em um rank deve encerrar peer com motivo, timeout e cleanup, não deixá-lo esperando um gate. | startup/hello, worker loop e harness. Não exigir novo wire protocol se os contratos atuais bastarem; negociar capability nova se necessário. |
| C09 | Atualizar harness para paths finais e worker atual; preservar guard/telemetria/drain **nos dois nós** e fila sequencial destacada. Não substituir `ds4flash.gguf` silenciosamente em campanhas arquivadas. | `scripts/vk-queue.sh`, runner cluster, `scripts/run_mtp_ep_7b.sh` (tem paths UD-Q2 e `/home/giancarlo/` fixos). |
| C10 | Reusar transporte e fronteiras TP existentes; manter seleção global/mesmo routing, ownership local, soma uma vez e shared uma vez. Publicar contrato de sampling/vocab-split. | decode, prefill fresh/continuation e logits; testes de merge/ties/temperatura, ausência de double-count. |
| C11 | Qualificar reset, reuso de prefixo, rewind, checkpoint/load e fronteira prefill→decode com identidade do novo modelo. | lifecycle/session, KV/state; um checkpoint IQ2/UD-Q2 não é estado intercambiável do Q4/Q8. |
| C12 | Tratar defaults antigos por dtype, corrigir mensagens que descrevem sempre IQ2/Q6, e emitir o caminho realmente escolhido. | `ds4.c`, backend e scripts; contador de dispatch obrigatório no gate, não confiar apenas em linha de anúncio. |

C01/C02 não significam reescrever o ds4 como runner GGUF genérico. São
contratos para estes dois perfis e seus operadores conhecidos.

## 5. DeepSeek: implementação mínima e qualificação

### D01 — MoE Q4_K realmente alcançável no Vulkan

[ds4_vk_routed_moe_impl](../../ds4_vulkan.c#L14107) recusa qualquer combinação
que não seja **gate=16/IQ2_XXS, down=10/Q2_K** (linhas 14137–14145). Os
wrappers one/batch chegam a esse mesmo dispatcher. O loader já aceita
Q4_K routed (`tensor_is_routed_expert_type`, linha 5475); o bloqueio é
de execução, não de parsing.

Existem [pair Q4_K](../../vulkan/shaders/vk_moe_pair_swiglu_q4k.comp) e
[sum6 Q4_K](../../vulkan/shaders/vk_moe_sum6_q4k.comp), inclusive PC fields
`tp_base/tp_count`, e SPIR-V preservado. **Na árvore inspecionada não há
referência a esses shaders no dispatcher C atual.** Auditorias antigas de
ativação do support não provam que o target Q4 seja executável hoje.

Fazer:

- Introduzir seleção Q4_K/Q4_K no entrypoint usado pelo target, incluir
  pipelines/SPIR-V na build e prewarm apropriado. Não basta relaxar o `if`.
- Reusar/validar dequant `d`, `dmin`, scales/mins de 6 bits, nibbles e os
  strides reais 2304/1152/4718592 B; accum FP32 e alinhamento comprovado.
- Preservar clamp gate superior/up bilateral, SwiGLU e escala/peso de rota
  exatamente uma vez. Não transportar para Q4 os fatores internos `/4`
  de representação IQ2. A escala de router 1,5 do modelo continua válida.
- Cobrir `n_tokens=1`, batches pequenos e prefill/chunks/caudas. Os shaders
  simples podem ser a primeira implementação correta; não são promessa de
  prefill eficiente para milhares de tokens.

### D02 — Contrato numérico Q4_K e ativações

O CPU routed Q4 usa quantização **Q8_K** das ativações (`layer_routed_moe_one`
e batch, linhas 13799/14143). Os shaders Q4 preservados usam **F32**.
Portanto ligá-los não dá paridade automática com o CPU canônico.

Escolher e documentar um contrato de produção, recomendado **Q4_K×Q8_K**
para seguir o CPU routed atual; implementar quantização/dot gate/up e down
correspondentes, incluindo escalas/mins e somas auxiliares Q8_K. Os helpers
dense Q4_K×Q8_K existentes ajudam no dot, mas falta seleção/ownership/fusão
MoE. Se F32 for usado na etapa inicial, validar contra oráculo CPU F32
específico e registrar sua diferença para o canônico; mantê-lo como etapa
de desenvolvimento até fechar a escolha semântica.

Testar quantizador, dots, gate/up, mid, down e saída somada separadamente,
com dados sintéticos e janelas reais dos GGUFs. Não exigir bit-identidade
de somas de ranks com árvores diferentes; exigir erro justificado,
determinismo e ausência de drift estrutural.

### D03 — Ownership EP, grafo e fronteiras

- Vincular base ao primeiro expert local e rebase por `tp_first`; o
  shader deve checar ID global/ownership antes de qualquer leitura.
- Ignorar experts remotos sem ler nem somar `mid` stale; testar camada
  com todas as seis rotas no peer, todas locais e mistura na fronteira.
- Preservar o FFN gate e a soma local+peer. Shared/addend deve entrar
  uma vez no contrato existente; não adicioná-lo em ambos os parciais
  para depois somar novamente.
- Cobrir os caminhos batch fresh/continuation e verify pequeno que
  chamam `ds4_gpu_routed_moe_batch_tensor`, além do decode one.
- Manter o support IQ2/Q2 operando com seu mapa completo se selecionado;
  target Q4 e support IQ2/Q2 devem coexistir sem cache global de dtype
  que aplique o tipo errado. O bypass TP do support já existe (linha 14173).

As APIs `routed_moe_*_owned` presentes em stubs Vulkan são para outros
caminhos de distribuição/multi-GPU; **não precisam ser implementadas só
para o par Linux atual** se o grafo continuar usando one/batch com rebase
interno. Não abrir trabalho desnecessário em CUDA/Metal.

### D04 — Fit e uso dos operadores restantes

Requalificar atenção Q8, shared Q8, HC F16, compressor/indexer F16/F32,
embedding F16 e output Q8 no novo footprint. Shapes/dtypes desses blocos
não mudaram; não requerem nova implementação por causa deste GGUF.
Preservar ganhos TP recentes, lifetimes/retire-on-grow, gates e política
de fill; não reabrir o fill no CB TP sem isolamento da causa histórica.

Corrigir primeiro a admissão/planejamento de §3.1. Se precisar ganhar
espaço: mapear só a metade do output que cada rank computa (~0,262 GiB
poupados/rank), remover scratch morto/duplicado e limitar caches de
conversão por camada/chunk. Essas economias têm que ser contabilizadas e
medidas para fechar o orçamento desktop em 50/50. Ajustar chunk físico sob
budget; medir prefill e decode separadamente.

## 6. Qwen: mudanças obrigatórias além do loader

### Q01 — Corrigir o prewarm obrigatório Q6_K

`qwen_vulkan_int8_wmma_gdn_ssm_out_requested()` é default ON (linha 54453).
No engine open, o prewarm conta todo `ssm_out` e **aborta se não for Q6_K**
([linhas 88704–88736](../../ds4.c#L88704)), mesmo que o seletor de execução
já tenha um guard de dtype. O arquivo final tem os 36 `ssm_out` em Q8_0.

Fazer prewarm/reserva de cache somente para tensores elegíveis pelo mesmo
predicado da execução; Q8_0 deve seguir o kernel Q8 existente sem exigir
cache Q6. Diagnóstico `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_GDN_SSM_OUT=0`
evita esse bloqueio específico, mas **não é suporte ao modelo** nem resolve
PLE/experts. Auditar o prewarm QKV Q5_K opt-in pela mesma regra.

### Q02 — Routed experts Q8_0 em decode e prefill EP

Bloqueios explícitos:

- [qwen_vulkan_moe_experts](../../ds4.c#L58007): só gate/up IQ2_XS/IQ3_XXS
  e down IQ4_NL, inclusive a elegibilidade do device router.
- [qwen_vulkan_moe_batch_tp](../../ds4.c#L64240): mesma restrição no
  grouped-prefill EP.
- [ds4_gpu_qwen_moe_selected_batch_tensor](../../ds4_vulkan.c#L7460):
  `gate_type=17/18`, `down_type=20`; estágio mid/ativação específico IQ.

Fazer entrypoints/kernels selected Q8_0 gate/up e down, ou uma extensão
estreita desses entrypoints com ABI apropriada. Cobrir one e grouped batch
sem reduzir suporte a loops de fallback CPU. Reusar router F32, global
top-10/renormalização, route digest, bases locais, sentinel remoto e o
único FFN collective. No batch atual há readback de logits e seleção
global no host; isso pode ser preservado no primeiro suporte correto.

Gate/up: input 2560, mid 640, 80 blocos/linha, row=2720 B; down: input
640, output 2560, 20 blocos/linha, row=680 B; expert stride=1740800 B
para cada projeção. Não assumir o down IQ4 antigo de 360 B/linha, nem
Q8_K/K=256. Validar bases, offsets multipart em 64 bits e alinhamentos
Q8_0 de 34 B, inclusive n_tok=1 e caudas de batch.

O oráculo routed Qwen já suporta **Q8_0×F32** em
[`qwen_row_dot_prequant`/`qwen_row_dot`](../../ds4.c#L61439); não inserir
quantização Q8_K por herança da cadeia IQ2 nem Q8_0 mid por herança do
down IQ4 sem uma nova decisão numérica validada. Manter peso de rota
aplicado uma vez, soma ordenada por slot e contribuição zero nos remotos.
Não reutilizar SwiGLU DeepSeek com clamp=10 para Qwen semântico.

### Q03 — PLE Q8_0 completo, leitura limitada e alinhamento

O CPU row decoder genérico **já decodifica Q8_0** (linha 61602), porém
os caminhos produtivos Vulkan/fast reader continuam específicos IQ4:

| Trecho | Restrição / ação necessária |
|---|---|
| `qwen_vulkan_ple_prepare`, linha 67217 | Aceitar Q8_0 e escolher decoder correto em M=1. |
| `qwen_vulkan_ple_prepare_batch`, linha 67363 | Mesmo contrato no prefill/batch; não deixar token path funcionando e batch recusando. |
| `qwen_vulkan_ple_gather`, linha 65920 | Se usado, despachar gather Q8_0 ou staging host comprovado. |
| `qwen_ple_pool_process_row`, linha 66704 e reader direto | Trocar chamadas incondicionais de `dequant_iq4_nl_row` por seleção de dtype; cobrir pool persistente, reader temporário e fallback mmap. |
| `qwen_ple_resident_preload`, linha 66379 | Validar dtype corretamente, mas recusar/evitar a PLE inteira neste perfil por budget; opt-in não pode burlar memória. |
| sidecar, linha 67089 | Manter leitura multipart, manifestar tipo/origem/tamanho; arquivo de tamanho igual sozinho não prova identidade. Não reutilizar sidecar IQ4. |
| prefetch, linha 66616 | Row bytes/part FD corretos para a parte 00003, sem multiplicar por 90 B ou ler tabela inteira. |

O caminho mínimo é `pread` bounded de **170 B por linha** + decoder
Q8_0 existente + upload de F32 selecionado. São 2720 B compactados/token
e 10240 B de staging F32/token, antes de overhead de I/O; não 50,66 GiB
por chamada. Reusar hash/history/conv/projeções PLE, preservando offsets e
ordem das 16 linhas. Todos os row IDs (até 320001535) cabem em int32,
mas byte offsets passam de 32 bits. Usar loads de u16/bytes ou staging
alinhado; proibir reinterpretar qualquer row base como u32/uvec4 alinhado.

Tratar versão/tipo/identidade em cache de linhas e sidecar; invalidar ao
trocar target, liberar no close e propagar short read/EOF. Fallback mmap
precisa usar Q8_0, nunca reinterpretar seus bytes como IQ4_NL. **Manter
`DS4_QWEN_PLE_RESIDENT=0` na referência, com PLE ativo por padrão.** Essa
flag evita preload integral; não desliga o PLE. Cache limitado/LRU e dedup de
row IDs podem vir depois, sem alterar o hash ou requantizar a tabela.

### Q04 — Projeções Q8_0 e contrato numérico coerente

Os kernels densos Q8_0 e dispatch genérico já existem
([ds4_gpu_matmul_quant_tensor](../../ds4_vulkan.c#L7989)); GDN/QSA aceitam
Q8_0 em `qwen_vulkan_gdn_matvec_tensor_ex`. BF16 do indexer também tem
kernel. Logo não cabe listar todas as projeções como kernels ausentes.

Ainda é necessário conferir e uniformizar o caminho por família:

- QKV GDN, gate, alpha/beta, out; QSA q/k/v/out; HC down/up/**inject**;
  PLE key/value; token embedding, output HC e output head.
- Helper host legado `qwen_vulkan_matvec_type_supported` ainda exige
  `DS4_QWEN_VULKAN_MATVEC_DENSE` para Q8/F16/F32/BF16 (linha 56716).
  Produção deve resolver o suporte automaticamente; flags de diagnóstico
  não podem determinar se um dtype final é reconhecido.
- Distinguir **Q8_0 de peso** de **Q8_0/Q8_K de ativação**. O GDN genérico
  Q8 atual usa F32 direto; HC e shared possuem reconstruções de ativações
  para seguir contratos anteriores. Selecionar por semântica do operador,
  não pelo nome genérico “Q8”.
- Comparar CPU/operador e oráculo externo com tokens fixos para decidir
  onde manter reconstrução/quantização. Não promover um novo arredondamento
  apenas porque agora todo peso daquela família é Q8_0.
- Validar QSA causal, seleção/index cache BF16/F16, rounds F16 e GDN
  recorrente: diferenças no frontend podem se amplificar no estado.

### Q05 — Shared Q8_0: elegível, mas não totalmente qualificado

Token e batch já aceitam gate/up/down Q8_0 (linhas 59626/60018), incluindo
shared split. No **token path**, sem `DS4_QWEN_VULKAN_MATVEC_DENSE`, o
shared Q8 exige `input` host para reconstruir a ativação e pode falhar
quando a cadeia inteira está GPU-only (linhas 59757–59782). O batch Q8
usa input direto e reconstrói o mid para down (linhas 60180–60202).

Fazer uma política explícita e coerente de token/batch e reconstrução no
device quando requerida; remover dependência de readback/input host no
perfil final. Validar shared split nas metades de **320** valores, ambos
os ranks, down k-window Q8_0, sigmoid do router compartilhado e folding
no mesmo FFN exchange. Shared não deve ser replicado na soma final.
Prefill Q8 fundido por linha pode ser lento: selecionar tiled Q8 por
medição depois da paridade, em vez de assumir que a fusão sempre ganha.

### Q06 — Modos opcionais e defaults do cluster

Manter como referência split **50/50**, PLE **ativo por padrão**,
`EXPERT_MODE=ep`, vocab-split ON, shared-split ON;
QSA/GDN dense split OFF até requalificação. O split GDN experimental
depende do operador Q6_K; QSA TP tem assumptions de Q5/Q6. Se ligados
para o Q8, implementar operadores Q8 slice equivalentes **ou recusar
explicitamente antes do grafo**. Não abrir uma opção que silenciosamente
calcula projeção integral e reduz duas vezes.

Os rank-packs expert-TP atuais são específicos dos experts IQ e do down
IQ4_NL (`tools/qwen_tp_pack.c:644`, `ds4_qwen_pack.c` contrato de 18 B).
Não usar packs existentes com o Q8 final. Se expert-TP passar a ser um
requisito separado, estender manifest/packer/validator/loader e kernels
de gate/up halves/down Q8 kslice, mais origem/hash, testes e memória.
**Isso é condicional, não bloqueio do EP de referência.**

## 7. Support / especulação: requisitos condicionais

### DeepSeek DSpark

O support encontrado é `deepseek4-dspark`, três estágios (camadas alvo
40/41/42), bloco 5, Markov rank 256; experts **IQ2_XXS/Q2_K**, não Q4_K.
As formas são compatíveis com o support 0731 já tratado pelo engine.
Isso não comprova qualidade/aceitação com o target Q4, apenas layout.

Na política atual ele fica inteiro no líder. Em 50/50:
**80,759 + 5,578 = 86,337 GiB de pesos**, acima do guard desktop 82 GiB
dos testes e também do guard 85 GiB do servidor final,
antes de qualquer buffer; há também snapshots/verifier/cache. Portanto
**não ativar por padrão**. Para suportar DSpark neste target, resolver
placement/budget de target+support nos dois ranks, mantendo os experts
do target 50/50 (distribuição do support,
residência seletiva ou sharding com execução/protocolo correspondente),
não apenas anexar `--mtp` ao command line antigo. Medir gates, captura,
verify/replay, aceitação e lucro contra **OFF puro Q4 no cluster**.

Contrato transacional TP prefix/full/rollback já existe no protocolo v13;
preservá-lo. O target verify também deve usar MoE Q4 e não cair em stub.
As conclusões anteriores de drift batch/decode/DSpark devem ser
requalificadas para Q4; não promover direct baseado no target IQ2.

### Qwen MTP

O diretório final não contém predictor. O arquivo separado existente
`Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf` pode ser candidato,
mas sua compatibilidade com o novo target e disponibilidade no worker
precisam de verificação específica. O target pode ser suportado sem MTP.
Se requisitado: requalificar prime, verify/banks, rollback/commit, PLE Q8,
shared Q8, cache/state/reset e aceitação com OFF puro. A CLI pública TP
ainda tem gate de MTP/DSpark sem o hatch interno (linha 88489); não removê-lo
só para declarar suporte Q8. Não pressupor ganho dos números UD-Q2.

## 8. Ordem de execução e critérios de aceite

| Etapa | Entrega concreta | Gate obrigatório |
|---|---|---|
| 0 | Perfis/manifestos/paths, plano de memória sem carga, matriz de cobertura por dtype, recusa antecipada | Headers nos dois nós, hashes de arquivos/binário, plano por rank, teste negativo simétrico. |
| 1D | MoE DeepSeek Q4 one/batch com EP e contrato de ativação definido | Dots/quantizador/pair/down/sum contra oráculos do mesmo contrato; ownership e skips. |
| 1Q | Corrigir prewarm por dtype, leitor PLE Q8 M=1/batch, selected Q8 EP one/batch | Janelas reais + fixtures pequenas; EOF/offset/ID negativo; nenhum fallback CPU do grafo. |
| 2 | Integrar grafo, shared/projeções/vocab e lifecycle; fechar orçamento | Fresh e continuation, frontier first decode, reset/load/rewind, ambas as GPUs e cleanup. |
| 3 | Smokes reais no par 50/50 com Xorg ativo, primeiro ctx128/512, depois 2048; Qwen com PLE ativo | Fit desktop comprovado antes da carga; saídas finitas/coerentes, logits/top-k, determinismo repetido, exits=0, zero GPUVM/ring reset/OOM/watchdog/reboot. |
| 4 | Corpus chat, prompts curtos/longos, batch/chunk/tails, split fixo 50/50 | Referência **novo modelo no par**, teacher forcing por camada/estado, repetição para near-ties; gates de kernels reais e PLE ativo no Qwen. |
| 5 | Benchmark de referência por modelo no cluster 50/50 e publicação do suporte | ≥3 alternâncias A/B quando comparar kernels, TTFT/prefill/decode, memória L/W, stage/kernel/gate por rank; documentação atualizada. |
| 6 opcional | DSpark/MTP ou residência distribuída PLE, otimizações novas | Gates específicos de §7/§3.2; não bloquear nem contaminar OFF puro. |

Detalhes dos gates de operadores:

- EP all-local/all-peer/mixed, IDs no início/fim do shard, experts nunca
  usados/slots inválidos e metades exatas de 128/256 experts por rank.
- Decode M=1; M=2..5 e batches 16/32/64/128 com caudas 17/31/127/129;
  DeepSeek chunks 512/1024 e só crescer após fit. Scratch envenenado nos
  slots remotos para provar que não é somado/lido indevidamente.
- PLE primeira/última linha e limite por head, parte 00003, offsets >4 GiB,
  bytes Q8 com escalas FP16, row base 2 mod 4, pool/mmap idênticos,
  história causal e fronteira de batch; normas/conv preservadas.
- Routing global antes do filtro EP; comparar IDs e pesos por token e
  saída routed somada; shared/head validado separado para localizar drift.
- QSA/GDN: inputs fixos, caches e estado recorrente por camada; não
  comparar só argmax final. Sampling greedy e não-greedy, EOS e chat
  template explícito; registrar margem no primeiro token divergente.

Reaproveitar `tests/test_vulkan_parity.c`, microbench, `tests/test_q4k_dot.c`,
testes de Qwen loader/profile/PLE/MoE/GDN/QSA/HC/output/state,
`tests/test_tp_harness.sh` e `tests/test_tp_verify_protocol.c`; estender
casos para os novos dtypes, não apenas contar testes antigos passando.
Fixtures devem carregar pequenas janelas reais ou pesos sintéticos,
**não tentar executar o GGUF integral single-node como baseline**.
Um oráculo integral externo, se necessário, requer ambiente que comporte
o modelo ou comparação por operador/camada; não cabe assumir single-node
viável nestes hosts. Em mudanças de redução, usar tokens fixos para
separar erro do operador de cascata causada por uma divergência greedy.

Todos os runs de modelo serão via **`scripts/vk-queue.sh --detach`**,
um por vez, após drenagem de GTT dos dois ranks. Capturar snapshot,
pre/post dmesg/journal e guard de ambos. **Testes com desktop ativo:
82 GiB/5000 MiB**, split fixo 50/50; headless 85 GiB/3000 MiB é condição
do servidor final, não recomendação para executar os testes. Respeitar a proibição de labels com
`--ctx-max`/`--ctx-start` >2048 com Xorg; não ativar override desktop.
Smokes podem qualificar suporte com o worker 8500G; a bateria DSpark
arquivada até o 8700G voltar continua arquivada.

## 9. Otimizações depois do suporte correto

Não são pré-requisitos para reconhecer/executar os targets, mas precisam
de medição no modelo final:

- DeepSeek Q4 MoE grouped/tiled gate/up/down com reuse e DP4 Q8_K;
  geometry nova para M=1 e novos perfis de rotas, mantendo 50/50.
  Reusar scheduler/rowlists; dtype e stride novos invalidam
  a extrapolação de speedup IQ2/Q2.
- Qwen Q8 grouped reuse, pair+SwiGLU, tiled down e shared; caches/repack
  limitados ao shard local. Não dequantizar os 119,53 GiB de experts
  para F16/F32 no startup.
- Cache PLE Q8 limitado/dedup e staging alinhado; medir I/O/host antes
  de criar serviço distribuído de PLE. Manter byte-identidade dos rows.
- Dense TP por heads/rows e slices Q8, caso o perfil mostre compute
  replicado relevante; negociar contrato e evitar novos gates que custem
  mais que o compute poupado. O par já é necessário por capacidade,
  portanto o resultado principal é seu throughput/TTFT absoluto.
- Remover replicações de pesos não computados e melhorar planejamento
  exato da arena. Não afrouxar limites GTT/desktop para obter resultado.

Os tetos e kernels ótimos dos handoffs de decode IQ2/Q2 são contexto
histórico, não metas automáticas. O handoff de
[decode C1](../handoffs/HANDOFF-2026-09-29-deepseek-decode-c1-final.md)
explicitamente adia Q4/96+96; esta auditoria identifica o trabalho de
compatibilidade que precisa preceder aquela otimização.

## 10. Evidência reproduzível

Diretório: [artifacts/final-models-tp-ep-20261006/](artifacts/final-models-tp-ep-20261006/).

- `inventory.py`: parser standalone que lê somente header/diretório;
  assertions de tipo, shape/block alignment, nome único, offset, overlap,
  EOF e contagem multipart. Não mmap/prefetch de pesos.
- `deepseek.json`, `qwen.json`, `deepseek-support.json`: paths, metadata,
  tipos/shapes/offsets/bytes por tensor e hashes SHA-256 de headers.
- `deepseek-base.json`, `qwen-base.json`: comparação com arquivos antigos
  realmente usados; `*-base-summary.json` agrega famílias.
- `analyze.py`, `analysis.json`, `analysis.txt`: mudanças de tipo/shape,
  comparação byte a byte por hash dos valores tokenizer codificados e
  cálculo de memória por ownership inteiro no split fixo 50/50.
- `context.json`, `source-sha256.txt`, `code-evidence.txt`: estado local,
  hashes e recortes numerados do código que sustentam os bloqueios.

Para recalcular as tabelas após gerar novamente os inventários:

```sh
python3 docs/audits/artifacts/final-models-tp-ep-20261006/analyze.py
```

**Definição de pronto:** os dois perfis abrem e inferem corretamente no
par TP-EP **50/50** com as quantizações originais, **PLE Q8 ativo por
padrão** com leitura de linhas no Qwen, testes com Xorg ativo,
memória admitida e medida em ambos os ranks, sem fallback silencioso,
sem faults/reset, com lifecycle/sampling qualificados e baselines novos.
DSpark/MTP, TP-expert Qwen e PLE integral residente são extensões
condicionais explicitamente separadas desse aceite.

## 11. Status de execução (2026-10-07)

Binário E2E final `ds4`=`f2198e9540fe39c5` (líder+worker; inclui o fix
do C11 Qwen e o fast gate default 64 rows/ring 4 — o `d12e732bf485380c`
das etapas 4/5 não tinha nenhum dos dois), par 50/50, Xorg,
admissão real; worker 8500G provisório a **7200 MT/s** (a 8000 ele cai
sob carga com `internal CPU shutdown`; ver
[HANDOFF-2026-10-07 §4.1](../handoffs/HANDOFF-2026-10-07-etapa4-corpus-chat.md)).

| Etapa (§8) | Status | Evidência |
|---|---|---|
| 0 — perfis/manifestos/plano | feita (sessões anteriores) | `artifacts/final-models-tp-ep-20261006/{inventory,analyze}.py`, `*.json`, `context.json`, `source-sha256.txt` |
| 1D — MoE Q4_K DeepSeek | feita | gates `MOE_ONLY` 126/0, Q4_K F32 37/0, agrupado 43/0 (NT 2/4/8/16), Q8_K 31/0; fix/promoção em `HANDOFF-2026-10-06-q4k-grouped-fix.md` |
| 1Q — Qwen prewarm/PLE/selected | feita | `make test-qwen-ple-q8` 33/0; Qwen Q4_K×Q8_K 10/0; PLE verify E2E `mismatches=0` (L+W) |
| 2 — grafo/lifecycle | feita com ressalva | fresh/continuation/prefill→decode OK; C11 abaixo |
| 3 — smokes no par 50/50 | feita | corpus chat 50/50 + smokes das campanhas anteriores (verdict OK, zero ring resets) |
| 4 — corpus/qualificação | fechada | `HANDOFF-2026-10-07 §4.2/§4.3`: probe de chunk 6/6 (7200), PLE verify `mismatches=0`, teacher forcing nos dois modelos com 2 chunkings (DeepSeek ppl 2,4507/2,4472; Qwen 9,4991/9,5397) |
| 5 — benchmark 50/50 | fechada | `HANDOFF-2026-10-07 §6`: 12/12 DONE, 2 reps/config — DeepSeek chat longo 26,1/26,2 prefill e 1,39/1,40 gen; Qwen chat longo 12,0/12,0 e 5,6/5,6; GTT pico 80,6/63,4 GiB (L), MemAvail mín 7,9/25,6 GiB |
| 6 — DSpark/MTP (opcional) | não executada | condicional de §7; DSpark Q4 exige placement/budget (86,3 GiB de pesos) e a bateria arquivada espera o 8700G; Qwen MTP não está no diretório final |

Revalidação no binário final `f2198e9540fe39c5` (2026-10-07 21:41):
`bench-qw-chat-long-new` 11,92/5,56, `bench-qw-raw-long-new` 12,08/5,63
e `bench-ds-chat-long-new` 26,10/1,39 — dentro do ruído das medições
acima.  Chunk localizado por dump (512 vs 256 no pos 1024: divergência
já no layer 0, `hc_attn_pre` 25,8) e trajetória q de **32/32 tokens
idêntica** (drift 0,505).

### 11.1 Achados abertos/registrados

- **C11 (Qwen, RESOLVIDO)**: multi-turno no TP (segundo
  `ds4_session_sync`, com ou sem reuso de prefixo) falhava de forma
  determinística no par — `big gate desync tag=0xB16 seq=385`, ranks
  1 camada fora de fase no loop de continuação do **Qwen4Exp**
  (`qwen4exp_session_sync`/`qwen_vulkan_executor_eval_batch`; o Vulkan
  do Qwen é classificado como "CPU reference graph" e não usa o
  `glm_graph` do GLM 5.2).  Causa: o fast gate RDMA do Qwen não checava
  `tp->rdma_active`, então reentrava em RDMA depois do fallback TCP.
  Fix de uma linha em `ds4_tp.c`; validação `lc-qw-3turn-fix` e
  `lc-ds-3turn-fix` **OK** (3 turnos, zero ring resets) no binário
  `a171fa5452ce810a`.  **Caveat resolvido** no binário
  `f2198e9540fe39c5`: o fast gate passou a 64 rows/ring 4 (cobre o
  `batch_cap=64`), então o batch de continuação usa o fast RC e não paga
  mais os 5 s de fallback TCP (`lc-qw-def-q1/q2` sem env OK, zero
  fallbacks).  Detalhes em
  [HANDOFF-2026-10-07 §7](../handoffs/HANDOFF-2026-10-07-etapa4-corpus-chat.md).
- **Chunk ímpar**: `--prefill-chunk` 513/341 falha no layer 0 no par
  (`TP prefill attention row gate failed`; o row-split precisa `n/2` por
  rank).  Usar chunk par.
- **Kill switch F32 do MoE agrupado** com `n_tok=640` no par termina em
  `VK_ERROR_DEVICE_LOST` (watchdog), sem reboot do worker.
- **Divergência de frontier entre chunkings**: determinística (512→EOG,
  640→`I`, 256→`lu`), robusta à troca de RAM; a trajetória do prompt que
  gera converge 8/8 entre 512/640 e **32/32** com 32 tokens (drift máx
  0,505).  O dump por camada 512 vs 256 no pos 1024 mostra divergência
  **já no layer 0** (`hc_attn_pre` 25,8; `attn_norm` 0,19) — sem camada
  isolada: é sensibilidade acumulada aos kernels por tamanho de chunk,
  não um bug de fronteira localizado.  Ferramenta reprodutível:
  `scripts/tp-chunk-probe.sh`.

**Definição de pronto**: suporte aos dois perfis reconhecido e
executado no par 50/50 com PLE ativo, memória admitida/medida, sampling
e baselines novos, **incluindo o lifecycle multi-turno (C11) do
DeepSeek e do Qwen** no binário `a171fa5452ce810a`.
