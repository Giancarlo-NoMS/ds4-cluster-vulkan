# DSpark DeepSeek/TP — atualização após etapas 0–3 e viabilidade de coopmat

Data: 2026-09-29. Escopo: análise estática do código e reanálise dos logs
do [handoff das etapas 0–3](../handoffs/HANDOFF-2026-09-29-dspark-rework-etapas0-3.md).
Complementa a [auditoria inicial](AUDIT-2026-09-29-dspark-deepseek-tp-rework.md).

**Não foram executados modelos, benchmarks, testes ou builds nesta auditoria.**
O script de evidências apenas lê código, logs e hashes. Binário local conferido:
`d4d558c1a9f7427e`. HEAD: `e2ecc9178814f276b980902d02f5aea8fe51c7f7`, com
alterações locais; o HEAD sozinho não identifica a implementação auditada.
Hashes dos arquivos e recortes estão no [manifesto](artifacts/dspark-coopmat-audit-20260929/manifest.json)
e nas [evidências de código](artifacts/dspark-coopmat-audit-20260929/source-excerpts.txt).

## 1. Conclusão e ordem de trabalho

**Coopmat é tecnicamente possível, inclusive com TP, mas exige um caminho
específico para B=2–5. O caminho atual de prefill não é uma solução pronta.**
Ele converte todos os pesos Q8 para FP16 a cada chamada, exige pelo menos
64 tokens e grava fragmentos completos de 16 tokens. Baixar o limite não
resolve o tamanho, os acessos nem o custo de conversão.

O retrabalho executado trouxe progresso real: verify safe B≤5 caiu de
563 para 265,8 ms, e PREFIX eliminou replay em um experimento direct.
**Ainda não existe evidência de aceleração de geração nem de equivalência
do direct ao decode comum.** O safe reproduziu a base em runs específicos,
mas paga replay e não pode amortizar o trabalho especulativo. O bypass
limita a regressão; não constitui aceleração.

Recomendo esta ordem:

1. Corrigir a agregação do perfil e medir separadamente verify safe/direct
   no binário final, com identificação de fase e de rank.
2. Localizar a divergência batch/decode e tirar as cópias de prefixo do
   caminho host que força submit+wait. Essas cópias atingem diretamente o
   contrato que pode economizar decodes.
3. Ajustar tiles SIMD de B pequeno e experimentar coopmat 16×16, com
   conversão Q8 fundida por tile ou cache seletivo. Comparar o custo completo.
4. Corrigir a decisão econômica do scheduler e auditar alinhamento/confiança
   do drafter; depois integrar seed+drafts ao TP.

## 2. Revisão dos resultados: quatro correções necessárias

### 2.1 O perfil publicado soma médias, não tempo total

O arquivo original [ts-verify-kernels.txt](artifacts/dspark-rework-20260929/ts-verify-kernels.txt)
informa 727,58 ms. O log bruto imprime, por entrada:

```text
kernel [path 0] count x average_us total_ms
```

O código em `vulkan/vk_pipeline.c:1149` confirma essas unidades. Ao
somar `average_us/1000`, obtém-se **exatamente 727,58427 ms**, reproduzindo
o resumo publicado. Ao somar a última coluna, obtém-se **4.377,38 ms**.
São os mesmos 109 histogramas e 52 nomes de kernel. A última coluna tem
arredondamento; os totais abaixo herdam esse arredondamento.

| Kernel | Total correto | Fração correta | Total publicado |
|---|---:|---:|---:|
| `vk_matvec_q8_0_groups_spv` | 836,26 ms | 19,10% | 152,75 ms |
| `qwen_q8_0_toktile` | 675,17 ms | 15,42% | 197,42 ms |
| `matvec_q8_0` | 392,08 ms | 8,96% | 93,28 ms |
| `vk_moe_pair_swiglu_ot3_tile_spv` | 390,86 ms | 8,93% | 89,19 ms |
| `vk_moe_sum6_spv` | 379,20 ms | 8,66% | 52,42 ms |
| `vk_moe_pair_swiglu_ot3_spv` | 301,55 ms | 6,89% | 7,01 ms |
| `vk_matvec_q8_0_kslice_spv` | 290,60 ms | 6,64% | 3,38 ms |
| `vk_matvec_f16_wide_spv` | 221,08 ms | 5,05% | 4,54 ms |
| `vk_matvec_f16_smalln_spv` | 209,28 ms | 4,78% | 13,97 ms |
| `vk_attn_prefill_spv` | 54,82 ms | 1,25% | 4,62 ms |

Reprodução: [collect_evidence.py](artifacts/dspark-coopmat-audit-20260929/collect_evidence.py).
Tabela completa: [profile-corrected.tsv](artifacts/dspark-coopmat-audit-20260929/profile-corrected.tsv).
Fonte: [log prof5 do líder](artifacts/dspark-rework-20260929/tp/tp-rw-prof5-leader.stderr).

**Mesmo a tabela corrigida não é o perfil isolado do verify final.**
O run inclui prefill, decode, proposer, verify e replay; usa binário
`08c45972a825c036`, anterior ao output_a small-n. As entradas usam
`unspecified`/`path 0`, insuficientes para separar essas fases. Timestamps
de despacho também não representam toda a latência de barreiras, host,
cópias e gates TP. Não converter esses percentuais em teto de ganho do
verificador nem concluir que toda a atenção, inclusive compressor/indexer,
custa 0,6%. A baixa fração do kernel de atenção neste run continua sendo
uma indicação útil, com esse alcance limitado.

### 2.2 A curva V(B) tem números de amostras diferentes e B é um limite

Os custos médios do handoff são reproduzíveis dividindo `verify` por
`verify_fused_head`, mas não foram 13 verifies em todos os braços:

| Limite B | Chamadas verify | Média por chamada | Histograma das propostas |
|---|---:|---:|---|
| 1 | 20 | 142,447 ms | 1:29 |
| 2 | 17 | 195,152 ms | 2:26 |
| 3 | 15 | 224,801 ms | 3:22 |
| 4 | 12 | 250,800 ms | 3:1, 4:20 |
| 5 | 13 | 265,842 ms | 3:1, 4:1, 5:18 |

`DS4_DSPARK_FORCE_B` somente **encurta** o que o proposer ofereceu
(`ds4.c:78313`, `95045`); não constrói um lote fixo de tamanho B.
O histograma inclui propostas que erram o primeiro token e nem chegam
ao verify. Portanto os braços 4/5 não são ensaios rigorosos de B constante
no mesmo estado inicial. Os resultados comprovam a melhoria, mas o tuning
precisa registrar o B efetivamente verificado e comparar a mesma fronteira.

Um ajuste exploratório dos pontos B=2–5 dá `V≈150,92+23,78 B` ms.
Isso sugere investigar custos pouco sensíveis ao lote; **não identifica
150,92 ms de overhead removível**. Matrizes e gates também entram no
intercepto, e os braços têm trajetórias/amostras diferentes.

### 2.3 O direct de 9,83 t/s é anterior ao binário final

O [status fin-direct](artifacts/dspark-rework-20260929/tp/status-rw-fin-direct.txt)
identifica `921275412f8541e5`, enquanto a curva final e o run de 1024
tokens identificam `d4d558c1a9f7427e`. Nesse direct:

- 16 ciclos, 14 verifies, 47 drafts aceitos, sem replay;
- verify: 4.522,945 ms, **323,067 ms/chamada**;
- proposer: 542,072 ms, **33,880 ms/ciclo**;
- snapshot inicial: 56,096 ms, **3,506 ms/ciclo**, excluindo capturas
  interiores contabilizadas dentro do verify;
- geração: 9,83 t/s; `saved=3801,688`, `net_saved=-1344,229` ms.

Os 265,8 ms são do **safe final, sem captura de prefixos**. Não demonstram
esse custo no direct final. As repetições determinísticas de direct e o
teste de framing do protocolo também não demonstram igualdade de estado
ou logits com a base. Repetir a medição com o mesmo binário nos dois ranks
é um pré-requisito de qualquer projeção de coopmat.

### 2.4 O teto de reuso MoE foi estimado com a população errada

O alvo tem 256 experts globais, 6 por token. No split 65/35, o líder
possui 166; os **30 slots de B=5 são globais**, não 30 slots entre os 166
experts locais. Sob seleção uniforme, independente entre tokens e sem
repetição dentro do top-6:

```text
usos locais esperados = B × 6 × owned / 256
experts locais distintos = owned × [1 − (1 − 6/256)^B]
```

Para B=5: 19,453 usos e 18,562 distintos no líder; 10,547 e 10,064 no
worker. O reuso ideal de pesos é **1,048×**, não 1,1×. Globalmente são
1,374 usos repetidos esperados, não 2,7 colisões locais.

Isso é um modelo de referência, **não um teto real**: tokens vizinhos
podem escolher os mesmos experts com frequência muito maior. Medir o
histograma de multiplicidade por expert, camada e rank antes de descartar
MoE ou escolher tile 4/8/16. O [cálculo](artifacts/dspark-coopmat-audit-20260929/economics.json)
preserva as hipóteses. A tabela TS corrigida devolve relevância ao MoE.

## 3. Coopmat: o que já existe e o que precisa mudar

### 3.1 Suporte de hardware e TP

O log prof5 anuncia `VK_KHR_cooperative_matrix`, 14 combinações
16×16×16, e pipelines wave32 no Radeon 780M/RADV PHOENIX. O projeto já
tem shaders FP16×FP16 com acumulador FP32 e histórico de uso em prefill
DeepSeek. Isso sustenta a viabilidade de um protótipo.

O gate definitivo deve conferir, **em cada rank**, dimensões, tipos de
entrada/acumulação/resultado, escopo e tamanho de subgroup. A extensão
habilitada ou a linha compacta de shapes não informa toda essa combinação;
`vulkan/vk_setup.c:526` já consulta a tabela e possui dump detalhado.
A [especificação Khronos das propriedades](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html)
define esses campos; as combinações usadas pelo shader devem corresponder
às anunciadas pelo dispositivo.

TP não proíbe coopmat: a operação é local em cada rank e o resultado
continua alimentando os gates existentes. Há, porém, um gate local que
deixa Q8 coopmat fora do TP por padrão; `DS4_VK_Q8_COOPMAT_TP=1` é override
experimental (`ds4_vulkan.c:3628`). Não promovê-lo junto com um kernel novo
sem qualificar endereços de shard, strides, vida útil do scratch e prefixos.

### 3.2 Por que baixar `n_tok>=64` não funciona

O wrapper (`ds4_vulkan.c:3634`) usa `n_cm=n_tok & ~15`. Para B=2–5 isso
vale **zero**. O shader (`vk_matvec_q8_0_coopmat.comp`) carrega e grava
fragmentos de 16 tokens completos; um teste `n<pc.n_tok` protege o início
do fragmento, não cada elemento interior.

O workgroup abrange 16 linhas de saída e até 64 tokens, usando quatro
fragmentos de 16, mas só executa os fragmentos cujo início está no lote.
Logo, um lote acolchoado para 16 usaria **um** fragmento, e não quatro.
Com B=5 a fração de tokens úteis nesse fragmento é 5/16=31,25%; B=2 dá
12,5%. A folga de instruções e a ocupação real precisam ser medidas.

Uma integração pequena requer:

1. Preparar ativações com 16 linhas físicas e zerar as linhas artificiais.
2. Gravar o resultado em scratch com capacidade física para o fragmento;
   copiar/consumir apenas B linhas reais ou fazer epílogo com stores limitados.
3. Preservar o B lógico em checkpoint, RoPE, compressor, KV, taps do
   drafter, TP_VERIFY e decisões FULL/PREFIX/ROLLBACK.
4. Cobrir saída agrupada/strided e shard do head, além das matrizes contíguas.
5. Manter fallback SIMD para shapes, tipos e orçamento não elegíveis.

**Não preencher a sequência com tokens fictícios para produzir B=16.**
O padding pertence ao operador linear, não ao grafo temporal.

### 3.3 Conversão integral Q8→FP16 por chamada: risco econômico principal

O caminho atual faz três etapas: dequantização integral dos pesos,
conversão das ativações e GEMM. Para P parâmetros Q8_0, o formato lê
aproximadamente `34/32 P=1,0625 P` bytes. Acrescentar escrita e leitura do
scratch FP16 exige mais `4 P` bytes de tráfego lógico. Antes de considerar
ativações, o conjunto pede cerca de **4,76×** os bytes do fluxo Q8 original.
Caches podem reduzir tráfego DRAM; esse número não é uma medição de banda.

O small-n atual já reutiliza cada linha Q8 entre os B tokens. Portanto
coopmat não ganha automaticamente por "ler o peso uma vez para cinco
tokens"; o SIMD atual já faz isso. O possível ganho está nas instruções
matriciais, reuso de ativações e geometria, descontando padding/conversões.
Não transportar o ganho de GEMM de prefill B=64/128 para B=5.

Alternativas a comparar:

| Alternativa | Vantagem | Custo/condição | Recomendação |
|---|---|---|---|
| SIMD Q8 com RR maior e TR=B | Mantém FP32 e árvore atual | Mais registradores; ganho depende da matriz | Primeiro experimento de menor complexidade |
| Coopmat de pesos já FP16 | Dispensa dequantizar pesos | Converte ativações e muda redução | Protótipo para uma família relevante após perfil |
| Q8→FP16 integral a cada chamada | Reusa boa parte do wrapper existente | Scratch, tráfego e dispatches adicionais | Controle de comparação; não candidato presumido vencedor |
| Q8 dequantizado por tile para LDS + coopmat | Evita matriz FP16 global intermediária | Novo shader e sincronização do tile | Candidato principal se a ilha justificar |
| Cache seletivo de pesos FP16 | Amortiza conversão entre chamadas | Memória adicional e gestão de vida útil | Alternativa em TP com orçamento explícito |

O cache seletivo é mais plausível no líder TP do que no single-node:
o log mapeia 55,25 GiB do alvo no líder; support e buffers aumentam o total,
e o worker possui menos memória física. Isso **não garante orçamento para
FP16**. Calcular por tensor e por rank, contabilizar coexistência com Q8,
contexto, support, scratch e margem antes de reservar. Não pré-dequantizar
experts inteiros por padrão. Chave de cache deve identificar mapping,
offset, shape/layout e shard; invalidação e retire precisam respeitar GPU
assíncrona. Medir também a amortização em pedidos curtos e com bypass.

### 3.4 Paridade é uma dependência do ganho, não apenas um gate final

Q8 atual calcula `scale × soma(q × x)` em FP32. Dequantizar pesos para
FP16 arredonda produtos; converter ativações também altera valores, e WMMA
muda a ordem de redução mesmo com acumulador FP32. Não é equivalente
aritmeticamente ao toktile por construção.

Um kernel mais rápido que leva à rejeição/replay ou impede commit direto
pode piorar geração. Antes de promoção, verificar logits e margem top-1,
estado raw/compressed/indexer e prefixos k=1..4, incluindo fronteiras de
compressão, wrap de cache e EOS. Comparar com decode comum e fallback SIMD
em ambos os ranks. Repetibilidade do direct consigo mesmo não cobre isso.

## 4. Oportunidades de retrabalho além de coopmat

### U01 — capturas e restaurações de estado ordenadas na GPU

`metal_graph_capture_prefix_attn_state`/`index_state` (`ds4.c:22800`)
usam `ds4_gpu_tensor_copy`. No Vulkan (`ds4_vulkan.c:2743`), essa função
faz **submit+wait se há comandos pendentes**, seguido de `memmove` host.
Assim, cópias inseridas no loop do compressor quebram o lote de comandos
repetidamente. Essa causa está explícita no código; a fração de tempo
removível ainda precisa ser medida.

Há `ds4_gpu_tensor_copy_device` (`ds4_vulkan.c:2758`) com `vkCmdCopyBuffer`.
Reusar/adaptar esse mecanismo para bancos de prefixo, snapshot e restore;
auditar dependências compute→transfer→compute e visibilidade host antes
de trocar chamadas. Preservar os counters CPU e a ordem transacional TP.
Evitar cópias genéricas em toda a aplicação: começar pelos caminhos DSpark
com lifetime e offsets conhecidos. O ganho deve ser medido no **direct**,
com captura habilitada nos dois ranks. O snapshot inicial é apenas parte
do custo: as capturas interiores estão dentro de `verify_layer`.

### U02 — SIMD pequeno antes de alterar precisão

O Q8 toktile usa uma wave32, RR/TR especializados e acumuladores RR×TR.
Para B pequeno, aumentar RR compartilha mais leituras de **ativações**;
TR já reutiliza pesos entre os tokens. Não presumir baixa ocupação apenas
pelo lote pequeno: reduzir TR também reduz pressão de registradores.

Comparar RR=2/3/4/5/8 com TR=B nas matrizes reais; registrar VGPR, spills,
ocupação, tamanho/grid, cache e latência integral. O output_a final faz
um dispatch por grupo (`ds4_vulkan.c:15949`); avaliar uma variante que
inclua grupos no grid, mantendo strides e aritmética. F16 small-n usa
tile 2×8 fixo; especializar o número de tokens é outra ilha possível.
Esses são candidatos de tuning, não ganhos comprovados.

### U03 — scheduler confunde aceitação com lucro e compara escalas diferentes

Em `ds4.c:78550`, qualquer ciclo com `commit_kept_state && accepted_drafts`
zera `dspark_sched_pause_level`, sob o comentário "profitable cycle".
**Aceitar drafts não significa economizar tempo.** Um direct deficitário
com aceitação frequente pode impedir que o backoff chegue a três janelas
e ao bypass. A lógica atual tem pausa econômica; a persistência do nível
neste cenário não está correta por construção.

Resetar o nível a partir do lucro **medido da janela**, com margem e
histerese, e separar telemetria de safe/direct. A mensagem de bypass
também assume `replay-safe/saved=0`, embora o ramo econômico atenda direct.
Reavaliar suporte, carregamento e captura de hidden quando o bypass é
permanente; no safe, que tem saved=0 estrutural, não são necessárias três
janelas para descobrir ausência de lucro em uso normal. Manter modo
explícito de diagnóstico que permita auditar speculative/replay.

Além disso, `dspark_last_confidence0` recebe logit bruto (`ds4.c:93535`),
enquanto o cold-skip o compara diretamente a limiar 0,5 (`78494`). A
seleção de prefixo usa sigmoid. Padronizar logit versus probabilidade
antes de ajustar thresholds. No benchmark c0, porém, isso não explica
sozinho o déficit; preservar essa distinção.

### U04 — qualificar o drafter pelo contrato e pelo ganho de tokens

Verificar taps 40/41/42, combinação HC, h[t] versus token de entrada,
posições RoPE, janela/cache e features após FULL/PREFIX/ROLLBACK.
Validação de 81 tensores não garante alinhamento temporal. Separar
probabilidade de acertar o primeiro draft, comprimento aceito depois desse
acerto e custo de produzir cada posição. Medir por prompt, não apenas Pong.

Falta uma comparação nova com referência do support usando os mesmos
estados/tokens. A auditoria inicial fixou antirez/ds4 em
[`0aaea5a`](https://github.com/antirez/ds4/tree/0aaea5a238fb41a35106a551e73c8409dfb751ac),
com fontes preservadas nos artefatos daquela auditoria. Esse upstream
tem precedentes de alinhamento ROCm e seed batching; suas escolhas de
Metal/CUDA não comprovam precisão ou performance do Vulkan/TP local.

### U05 — seed+drafts no mesmo verify, após estado/alinhamento

Eliminar o decode separado do seed pode alterar a economia mais que
um ganho pequeno de kernel. Requer preparar a proposta com h[t−1] e
seed t, verificar seed+drafts, conferir a posição do bônus e capturar
os prefixos correspondentes em ambos os ranks. Não substituir simplesmente
o decode atual por um batch sem ajustar taps/cache/commit.

B físico/lógico pode chegar a 6; `DS4_SPEC_PREFIX_SLOTS=4` hoje não cobre
todos os prefixos parciais desse lote. Revisar buffers, arrays, guards,
estimativa de memória e contratos de TP para cinco slots ou armazenamento
alternativo. O custo adicional de capturas não pode consumir o decode
economizado. Medir na mesma trajetória quando tecnicamente comparável.

### U06 — MoE e gates pela multiplicidade e pelo caminho crítico

Quantificar experts repetidos e concentração por rank antes de escolher
coopmat para MoE: grupos de um token continuam sendo GEMV. O caminho Q2_K
`vk_moe_sum6` percorre tokens individualmente; agrupamento no gate/up não
garante reuso no down. Comparar down agrupado com redução na ordem
preservada, incluindo custo de buffers/rowlists e efeito de arredondamento.

Medir encode host, transferências/gates e tempo ocioso de cada rank.
Somar tempo dos dois ranks não representa a duração do ciclo; interessa
o rank crítico e a espera introduzida pelo par. O split 65/35 foi escolhido
para decode e pode não ser o melhor para verify, mas qualquer experimento
de split deve incluir o custo do decode comum e limites de memória.

## 5. Quanto precisa melhorar para realmente ganhar

No contrato atual com seed separado:

```text
tempo médio por ciclo = D + P + V + S + R
tokens emitidos ≈ 1 + A
ganho exige P + V + S + R < A × D
```

A é drafts **realmente mantidos**, médio sobre todos os ciclos, incluindo
miss-first, no-draft e skips. Custos também devem usar esse denominador:
no log fin-direct, V por chamada é 323,1 ms, mas V por ciclo é 282,7 ms.
Não misturar V condicional com A incondicional. No safe, replay mantém
`saved=0`; otimizar V reduz o prejuízo mas não cria aceleração.

Como exercício quantitativo, fixando o trace direct antigo, a geração
de 64 tokens a 9,83 t/s leva 6.510,7 ms; retirando V acumulado ficam
1.987,7 ms para todo o restante. Usando base 13,81 t/s:

| Objetivo hipotético | V médio máximo nas 14 chamadas |
|---|---:|
| Empatar com decode comum | 189,0 ms |
| Gerar 1,2× mais rápido | 133,9 ms |
| Aplicar 265,8 ms ao direct sem mudar nada mais | 11,21 t/s; ainda perde |

Esses valores **não são previsão do binário final**: fixam artificialmente
trace, aceitação e custos de outra revisão/contrato. Servem como orçamento
para decidir se uma proposta é material. Copiar o custo do safe para direct
já é otimista enquanto o prefix capture permanece caro. Mudanças de
precisão/seed também podem mudar o trace.

O handoff sugere 2–3× nos dense com coopmat; isso é hipótese, não medição.
Aplicar Amdahl somente à fração de V **isolada e final**, contando preparação,
conversão, epílogo, TP e captura. Um GEMM 3× mais rápido pode dar pouco
ganho no ciclo, especialmente quando mantido replay.

## 6. Próxima campanha proposta e critérios de decisão

| Etapa | Entrega concreta | Condição para prosseguir |
|---|---|---|
| 4A: evidências | Parser com soma de totais; marcadores de fase sem fechar CB; perfil final nos dois ranks | Totais e escopos explicáveis; baseline/direct da mesma revisão |
| 4B: estado | Primeira diferença batch/decode localizada; cópias DSpark ordenadas na GPU | Prefixos/rollback preservados e custo direct medido |
| 4C: SIMD/coopmat | Ilhas com matrizes reais B=2/3/4/5/6, strides e head shard | Custo integral menor que small-n, com orçamento de memória e precisão aceitável |
| 4D: integração TP | Kernel vencedor opt-in, fallback e captura nos dois ranks | Economia por ciclo e estado equivalentes ao contrato declarado |
| 4E: drafter/seed/scheduler | Alinhamento, confiança consistente, janela econômica e seed batching | Ganho sustentado em corpus e pedidos de comprimentos variados |

Para coopmat, começar por **uma matriz/família importante no perfil isolado**.
Comparar SIMD final, FP16 com pesos já disponíveis, Q8 com dequant integral
e Q8 fundido/cache, conforme viabilidade. Medir cold/warm e todos os
dispatches auxiliares. Parar uma alternativa que ganha apenas no GEMM e
perde no operador integral ou exige memória incompatível com os ranks.

Para promoção, exigir aceleração de geração no contrato que será usado,
não apenas queda de verify ou stdout determinístico. Proposta de meta:
ganho mediano ≥1,2× em corpus representativo, contabilizando início/fim e
sem depender de replay; documentar regressões em pedidos curtos, critérios
de bypass e diferenças de trajetória se o contrato explicitamente as admitir.
Essa é uma meta de campanha, não um resultado observado.

A investigação do GPUVM fault na suíte completa segue aberta: as evidências
existentes mostram passagem anterior e gates isolados, mas não provam a
causa nem isentam mudanças posteriores. Qualificação operacional precisa
usar contexto fresco e registrar faults/resets. Runs futuros devem seguir
`scripts/vk-queue.sh --detach`, um por vez, ctx≤2048 com Xorg vivo e os
guards vigentes. Nenhuma dessas execuções foi iniciada nesta auditoria.

## 7. Decisão sobre a sugestão coopmat

**Aprovar como linha de protótipo, com B pequeno e custo de conversão
resolvido. Não promover o caminho de prefill por override.**
O candidato mais interessante é Q8 dequantizado por tile com acumulador
FP32; pesos FP16 já existentes e cache seletivo são alternativas. O SIMD
atual precisa servir como comparação forte, pois já reutiliza os pesos.

O maior ganho plausível vem da combinação: estado sem submit+wait no
host, verificador pequeno eficiente, alinhamento do drafter, seed fusion
e commit sem replay qualificado em TP. Coopmat pode contribuir para essa
combinação; os dados atuais não permitem afirmar que sozinho resolverá
o déficit.
