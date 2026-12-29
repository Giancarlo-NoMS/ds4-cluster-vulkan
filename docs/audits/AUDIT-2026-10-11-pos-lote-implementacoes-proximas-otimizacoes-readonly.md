# Auditoria pós-lote: implementações e próximas otimizações — 2026-10-11

**Conclusão: conformidade parcial.** Os caminhos promovidos correspondem
às implementações descritas nos últimos handoffs e passaram nas verificações
executadas aqui. Não encontrei erro de saída nos caminhos promovidos testados.
Há, porém, uma mudança de layout do hello sem mudança de versão do protocolo,
lacunas na validação exigida pelo audit anterior e conclusões de bancada que
precisam ser qualificadas. Não é correto afirmar que todos os critérios do
audit de 10/10 foram cumpridos.

As melhores oportunidades imediatas são **tile64 no `output_a` agrupado
DeepSeek** e **uma grade menor, com limite matemático seguro, no MoE Qwen**.
Ambas tiveram ganho na bancada do **8700G**, preservando os resultados
comparados. Não foram integradas e não têm ganho E2E demonstrado.

**Escopo somente leitura:** nenhuma alteração em código, shaders, SPIR-V,
scripts de produção ou binários existentes. Novos harnesses, executáveis e
análise ficaram exclusivamente na pasta de artefatos desta auditoria. Documentação
atualizada; nenhum commit. Os **1.321 itens** do inventário de preservação
mantiveram seus hashes: [comparação](artifacts/final-review-next-20261011/hash-comparison.json).

## 1. Referência, máquinas e limites

Referência: [audit de 10/10](AUDIT-2026-10-10-finais-proximo-lote-readonly.md),
seus apêndices de implementação, handoffs Q1/D1/D2/Q2/Q3 e o
[handoff D4 final](../handoffs/HANDOFF-2026-10-11-deepseek-d4-q8cm-tile64.md).
O PROMPT histórico de 09/10 foi consultado; o pedido vigente autoriza auditoria
e bancada, sem implementação no ds4.

| Item | Estado auditado |
|---|---|
| Binário líder e worker | `7aa75a3d41244c3f28c1ba731a0abbccee7170cd3664dc30926b217290d1c799` |
| Líder / bancada | Ryzen 7 8700G, Radeon 780M, RADV Phoenix, Mesa 26.2.3 |
| Worker temporário | Ryzen 5 8500G, Radeon 740M; não representa o futuro segundo 8700G |
| Meta de projeto | 8700G/8700G; manter split 50/50 como referência |
| Modelos | Qwen final Q8_0; DeepSeek final Q4_K experts/F16 HC, compressor, indexer/Q8 dense |
| Admissão | real, `DS4_SKIP_MEM_GATE=0`; ctx2048; Xorg vivo |
| Execução GPU/modelo | filas destacadas sequenciais, guard82 GiB/5000 MiB, drenagem entre runs |

Não houve alteração de clocks, serviços, quant, split ou configuração de RAM.
A referência histórica de RAM do líder é 7800 MT/s; não foi requalificada
nesta auditoria. Runs de contexto maior que 2048 continuam dependentes de
sessão headless, seguindo as instruções vigentes do repositório.

O repositório já estava com WIP antes da sessão. Esta auditoria verifica o
estado do workspace/binário, não um commit publicado. Os hashes antes/depois
incluem fontes, shaders, testes, scripts, executáveis e itens adicionais do
inventário, inclusive `ds4flash.gguf`; não constituem um novo inventário de
identidade de todos os shards de ambos os modelos.

## 2. Conferência das implementações

Os ganhos históricos abaixo identificam a evidência dos handoffs; não foram
somados nem apresentados como novo A/B da auditoria.

| Item | Implementação atual conferida | Evidência e limite |
|---|---|---|
| Q1 | Pair/down Q8_0×F32 T4 `_hoist`, PK8/RROWS2, default ON; `DS4_QWEN_MOE_Q8_T4_R2=0` restaura referência | Histórico +7,9% PF, 4+4; nova paridade 31/0 e memcmp dos braços de bancada. Cargas compactas e T8 híbrido ainda pendentes |
| D1 | F16 tiled RR3/TR16 em contração, RR3/TR32 em expansão; `DS4_VK_F16_TILED_RT=0` restaura geometria anterior | Histórico +5,2% PF, 4+4; novo sweep bit-exato. Fold HC F16×F16 tem seleção própria |
| D2 | União uniforme de `comp_hi` no workgroup e trim F32→F16 do prefixo visível, controlados juntos | Nova paridade CM 254/0. Histórico +0,5% E2E é ruído; correção do antigo `subgroupMax` divergente está presente |
| Q2 | Duas mensagens por gate, inclusive segunda header-only para M≤64; sequência/ring por mensagem, tags por fragmento, comprimento exato, hello negociando `qwen_fast_frags`; auto-cap128 | Histórico +8,6% PF, 3+3; controle atual M128 funciona. Falta matriz negativa completa do transporte e versão do hello está incorreta |
| Q3 | Elegibilidade QSA/seletor/split para M arbitrário em 16..128, default ON; M<16 e casos inelegíveis mantêm fallback | Histórico M19: 32/32 tokens iguais, drift 0,155; throughput 2+2. Não é bit-exato ON×OFF; matriz de caudas/estado ainda incompleta |
| D4 | C16×64 em CM Q8 contíguo elegível; default tile64, `DS4_VK_Q8_CM_TILE=0` convertido, `=16` tile16 | Histórico +3,0% PF, 3+3; nova paridade 63/0 em cada braço ON/OFF. `output_a` agrupado permanece convertido |
| Q4 | Ilha F16 medida, sem promoção geral do front-end Qwen | Manter fechada para promoção pelo contrato numérico; resultado de performance depende do M/shape |
| D3 | Probe e ilha INT8 WMMA existentes; produção continua DP4 | Não promovido, corretamente. A conclusão negativa de performance precisa ser reavaliada com comparação adequada |

Sites centrais: `ds4_vulkan.c:6264` (ponte MoE Qwen), `:3744` (CM Q8),
`:16985` (output agrupado), `ds4_tp.c:167`/`:2474` (hello), e seletores
`qwen_vulkan_qsa_*` em `ds4.c`. A elegibilidade CM exige dimensão/strides
suportados; D4 não promove indiscriminadamente todas as GEMMs Q8 ou caudas.
No site contíguo, o prefixo CM é alinhado a16 e a cauda usa o caminho restante.

Cinco shaders promovidos foram recompilados em diretório isolado com
`glslangValidator -V --target-env vulkan1.3 -Os -Ivulkan/shaders`, validados
com `spirv-val` e comparados aos `.spv` e `.spv.h` existentes: **5/5 iguais**.
Isso confirma fonte↔SPIR-V↔header para esses shaders; não é um rebuild
integral do executável. [Resultado](artifacts/final-review-next-20261011/shader-validation.json).

## 3. Achados de conformidade

### A01 — médio: hello mudou de layout, mas continua versão13

`ds4_tp.c:167` mantém `DS4_TP_PROTOCOL_VERSION=13`. O hello novo adicionou
`qwen_fast_frags` antes de `flags`. Comparei o DWARF e o código de máquina
de `ds4.pre-q2frag` e do binário atual:

| Campo | Antes de Q2 | Atual |
|---|---:|---:|
| Tamanho do hello | 144 B | 144 B |
| Offset136 | `flags` | `qwen_fast_frags` |
| Offset140 | padding | `flags` |
| Versão no código de máquina | 13 | 13 |

Não houve mudança de tamanho: houve reutilização do padding e deslocamento
semântico de campo. Binários de gerações diferentes passam pelo teste de
versão e interpretam offsets diferentes. O teste de capacidades pode rejeitar
um par Qwen misto, mas isso não substitui a rejeição correta por versão.
Não foi observado erro no par atual, cujos dois hashes são idênticos, nem
foi executado aqui um modelo com pares antigo/novo misturados.

Correção recomendada para implementação posterior: nova versão do protocolo,
ou serialização compatível explicitamente projetada, com testes antigo↔novo
nas duas famílias e falha clara antes de qualquer gate. Não alterar nesta
sessão. Evidências: [layout antigo](artifacts/final-review-next-20261011/hello-old-layout-disassembly.txt),
[layout novo](artifacts/final-review-next-20261011/hello-new-layout-disassembly.txt).

### A02 — médio: a qualificação prevista não está integralmente fechada

O §8 do audit anterior exige mínimo4 runs válidos por braço, corpus,
trajetória e caminhos de continuação/REPL. Q2 principal é 3+3; D4 tile64
principal é 3+3; throughput Q3 é 2+2. Runs posteriores e controles de outras
configurações não equivalem automaticamente a um A/B intercalado 4+4 no
mesmo hash/flags. Os quatro controles desta sessão também não fecham isso.

Q2 tem checagens de comprimento/tag/seq e negociação em fonte, mas não
localizei uma bateria executada dos erros de fragmentação previstos:
ordem/tags inválidas, comprimentos errados, segundo fragmento vazio, ring
wrap, M65/M127/M128, fallback e continuação/REPL fragmentada.

Foi adicionado **apenas no harness isolado** um teste de mismatch de
`qwen_fast_frags`, ligado aos objetos atuais: ambos os lados rejeitam
64/4/2↔64/4/1; suite TCP de verify terminou ALL OK. O teste existente no
workspace tinha binário antigo e não servia como prova da nova negociação.
Este resultado cobre o hello atual↔atual com flags diferentes, **não** a
transferência RDMA fragmentada nem o problema antigo↔novo de A01.
[Log](artifacts/final-review-next-20261011/protocol-test.log).

Na continuação da auditoria, a mesma suite foi repetida e passou. Um novo
teste CPU da geometria pública do planejador também passou em **16.416
combinações** (linhas0..512, oito caps, quatro tamanhos de ring), conferindo
linhas e bytes para cada fragmento. Isso reforça a aritmética e as fronteiras
do planner; ainda não injeta fragmentos malformados no caminho TCP/RDMA nem
exercita ring wrap na rede. [Geometria](artifacts/final-review-next-20261011/fragment-geometry.log),
[suite repetida](artifacts/final-review-next-20261011/protocol-test-execute.log).

### A03 — médio: cobertura do grafo/estado de caudas Q3 segue incompleta

Os artefatos Q3 demonstram M19 real, além de comparações code-reverse e
smoke-long. A declaração “M17/19/31/33/63/65” descreve elegibilidade do
código; não localizei resultados individualizados do grafo/estado para toda
essa matriz. Novo bench MoE com M17/M65 não testa o grafo QSA.

ON×ON/OFF×OFF determinísticos e ON×OFF com os mesmos tokens são evidência
útil, mas não equivalem a igualdade de cache/GDN/prefixo ou à aceitação de
drift em continuação/REPL. Tampouco o controle ALLTOK que diverge no token19
prova que a cauda batched seja globalmente mais correta.

Fechamento posterior: testar M1/2/3/7/11/15/16/17/19/31/33/63/65/83/127/128,
base e continuação, comparando logits, trajetórias e estado observável
(cache, indexer e GDN quando pertinente), com margem explícita para a troca
de ordem numérica. O controle atual cobre uma execução normal com cauda83,
sem A/B Q3 de estado. A execução complementar desta auditoria adicionou
**34 comparações do seletor GPU batch contra o seletor GPU token a token**
para exatamente essa lista de M, em posição0 e37: IDs selecionados, contagens,
scores causais e `-inf` futuro coincidiram em todos os casos. É uma evidência
direta do seletor e das caudas irregulares, mas não executa
`qwen_vulkan_qsa_batched_enabled` como grafo completo nem valida logits,
cache, GDN, continuação ou REPL. [Harness/log](artifacts/final-review-next-20261011/state-execute-q3-r4/q3-batch-selector-r4.log).

### A04 — reprodução: filas históricas Q3 têm OFF implícito

[A fila Q3](artifacts/qwen-q3-qsa-tails-20261010/queue-ab.queue) deixa o
braço OFF sem `DS4_QWEN_QSA_TAIL_M=0`, porque então o default era OFF.
Reexecutá-la no binário atual compara ON×ON. Além disso, o auto-cap Qwen
passou de64 a128: 979 tokens agora são 7×128+83, não 15×64+19.

Preservar a fila histórica como evidência do momento original. Criar nova
fila de reprodução com flags dos dois braços e batch físico explicitados;
confirmar esse M nos logs. Isso não invalida automaticamente o experimento
histórico, mas impede usar a fila antiga como A/B atual.

### A05 — bancada: rc0 não garante aprovação numérica

O bench Qwen T4 imprime `gate_diff/up_diff/down_diff`, mas seu retorno de
sucesso não depende desses valores. O D4 imprime diferenças e usa comparação
float; o D3 imprime `bad`, mas terminou rc0 com `bad=2`. Logo, “DONE/rc0”
significa que a execução terminou; sozinho não prova paridade. `+0/-0`
também podem passar numa comparação float apesar de bytes diferentes.

Aqui os logs relevantes foram inspecionados, o analisador exige os memcmp
zerados da grade Qwen, e o harness agrupado falha com rc2 se houver qualquer
diferença de bytes, não-finito ou escrita no padding. As suites de paridade
têm critérios próprios e seus PASS/FAIL permanecem evidência válida.
Recomendação posterior: tornar o veredito numérico explícito nos harnesses
e separar tempo/paridade/contrato em resultados estruturados.

### A06 — Q1/R0: corpo medido não é cadeia completa nem rota real

A bancada T4 mede pair+down com distribuição sintética uniforme de64
experts, sem gather, tile-build, SwiGLU e redução no tempo combinado.
O alvo Qwen real tem512 experts e EP256 owned/rank, com sentinelas remotas.
O ganho histórico E2E é relevante; a declaração de cumprimento do gate
“≥10% no expert completo” não é demonstrada apenas por esse microbench.
Também não localizei o histograma novo completo de todos os48 layers
pedido em R0; snapshots da última camada não o substituem.

O caminho T4 atual não tem marcadores finos em cada etapa. Os marcadores
de outros contratos MoE em `ds4_vulkan.c` não medem automaticamente essa
ponte. Priorizar instrumentação opt-in/isolada e replay de rotas de todos
os layers antes de escolher T8 híbrido ou fusões.

### A07 — conclusões D3/Q4 e notas de retomada precisam de contexto

D3 permanece inelegível para promoção, mas a conclusão categórica de que a
ilha sempre perde não se reproduziu (§6). “Integral” nessa ilha não inclui
todo o expert/roteamento e o braço DP4 não é o down T4 atual de produção.
Q4 continua barrado pelo contrato F32, mas “shapes grandes não ganham”
dependia de M64; em M128 há ganhos de performance (§6).

O topo anterior de `docs/AGENT.md` ainda dizia D3 pendente/D4 opt-in e
hash `2b5919…`, enquanto o último handoff já promove tile64 e usa `7aa75a…`.
O comentário de `ds4_vulkan.c:3744` também descreve um seletor D4 antigo;
o código efetivo abaixo seleciona tile64 por default. Documentação de
retomada consolidada nesta sessão; comentário de código não alterado.

## 4. Verificações novas e controles no par

Artefatos: [pasta da sessão](artifacts/final-review-next-20261011/),
[análise recomputável](artifacts/final-review-next-20261011/analysis.json).
**46 labels de fila concluídos, rc0, zero skips**, além da suite CPU/TCP
isolada. A aprovação numérica foi conferida separadamente, conforme A05.

| Verificação | Resultado |
|---|---|
| Paridade Qwen Q8 selected/T4 | 31 PASS / 0 FAIL |
| Paridade atenção CM D2 | 254 PASS / 0 FAIL |
| Paridade CM Q8 D4 default e convertido | 63 PASS / 0 FAIL em cada execução |
| T4 PK4/PK8 × RROWS1/2, M17/M65/M128 | memcmp gate/up/down0 nos quatro braços por M |
| Sweep F16 RR, M65/M128/M512 e repetição M128 | diferenças0; inclui dimensão ímpar660→129 |
| D4 contíguo, dois sweeps M16..512 | diferenças impressas0; confronto com convertido |
| Grade MoE E64 e E256, 3 execuções/modo/fixture | diferenças0 nos quatro braços |
| Tile64 agrupado8, 3 execuções | memcmp0, não-finitos0, padding alterado0 em todos os M |

Controles de modelo: mesmo prompt textual chat-long, chat/nothink, gen16,
temp0/seed42, ctx2048, split50. Tokenização/templating produz **979 tokens
Qwen** (128×7+83) e **1035 DeepSeek** (512×2+11); não são o mesmo número
de tokens físicos. Logs/status registram flags, admissão, identidades,
contadores e pós-run dos dois nós.

| Modelo / braço | Prefill t/s | Geração t/s | Saída / saúde |
|---|---:|---:|---|
| Qwen controle | 20,71 | 6,89 | OK |
| Qwen perfil coarse GPU + CPU + TP | 20,66 | 6,87 | mesmo SHA256 de stdout do controle |
| DeepSeek controle | 33,24 | 6,30 | OK |
| DeepSeek perfil TS + TP | 33,36 | 6,31 | mesmo SHA256 de stdout do controle |

Nos quatro runs: líder/worker exit0 e delta de resets0/0. Não houve dumps
novos de logits nesses controles; stdout igual não prova igualdade de logits.
O pico amostrado pelo guard do líder foi80 GiB DS, memória mínima7958 MiB;
Qwen até64 GiB, memória mínima24632 MiB. Os guards não substituem um medidor
contínuo perfeito de pico. Estado final: nenhum ds4 vivo, líder GTT0,26 GiB,
worker63.569.920 B (~0,059 GiB), Xorg vivo.

### O perfil explica por que não otimizar para o worker temporário

DeepSeek, **somente os dois chunks principais M512**; atenção/output local
usa M256 em TP. Somatório dos histogramas de kernels, por rank, sem somar
os nós como tempo de parede:

| Kernel / grupo | 8700G líder ms | 8500G worker ms |
|---|---:|---:|
| Pair SwiGLU Q4_K×Q8_K T4 | 3547,20 | 9641,82 |
| Down Q4_K×Q8_K | 1901,16 | 5362,23 |
| F16 RR | 1137,46 | 3526,09 |
| Q8 CM tile64 contíguo | 995,95 | 4469,21 |
| Q8 CM convertido agrupado | 524,21 | 1485,60 |
| Atenção CM | 323,51 | 1412,00 |
| Todos os kernels reportados | **9716,40** | **28550,14** |

688 dispatches CM convertidos por rank =8 grupos×43 layers×2 chunks;
602 tile64 contíguos =7×43×2. A oportunidade agrupada continua realmente
presente no binário final.

Gates DS de4/8 MiB acumularam **19,47 s no líder** versus0,688 s no
worker. Isso inclui chegada do peer/imbalance, não é latência pura RDMA;
é compatível com o worker levando muito mais tempo para computar. Não
propor novo split, spin tuning ou concluir que a rede é o gargalo a partir
dessas esperas. O host gap inicial de~20 s inclui carga/setup, não prefill.

Qwen, média dos7 chunks M128: `batch_moe`4052,17 ms líder/3856,99 worker;
`batch_attn_gdn`1253,94/1125,56; `batch_attn_qsa`424,74/389,65.
São **intervalos coarse**: abrangem trocas TP e podem atravessar submits.
`ssm_out` também engloba exchange no trecho `ds4.c:63422`. Não chamar esse
tempo de compute isolado nem somar `scope=child` ao seu `scope=top`.
Gates Qwen M128 acumularam29,69 s no líder versus0,453 s no worker,
igualmente sem decomposição completa de produtor/espera/transporte.
Não foi ligado TS assíncrono Qwen nesta sessão.

## 5. Novas oportunidades recomendadas

### N1 — tile64 no output_a agrupado DeepSeek: primeira integração a avaliar

`ds4_gpu_attention_output_q8_batch_tensor` ainda faz, para cada grupo,
Q8→F16 dos pesos e CM antigo. O tile64 já aceita `x_stride/dst_stride` e
offsets; sua aritmética usa o mesmo contrato CM F16 existente nesse site.
Não é necessário promover o contrato F16 para um site Qwen F32.

Harness isolado:8 grupos distintos4096→1024, strides32768 para x e8192
para dst. Compara conversão dos pesos+8 GEMMs contra8 GEMMs tile64; x já
está F16 nos dois braços, logo a conversão comum de x está excluída.
Um command buffer por cadeia, submit+wait; uma iteração quente e mediana
de7 medições por braço, repetida3 vezes. Ordem interno referência→tile,
não ABBA de modelo. Todos os elementos reais comparados por memcmp e
padding após M envenenado/verificado. Fixtures sintéticas, não pesos reais.

| M local | Conv+CM ms (mediana) | Tile64 ms (mediana) | Razão das medianas |
|---:|---:|---:|---:|
| 64 | 4,845 | 1,778 | 2,725× |
| 80 | 5,049 | 2,098 | 2,407× |
| 128 | 5,828 | 2,884 | 2,021× |
| **256 — TP atual** | **7,568** | **5,278** | **1,434×** |
| 512 | 14,215 | 10,316 | 1,378× |

No M256, economia2,291 ms/chamada. 43 layers×2 chunks dão um orçamento
de~197 ms por rank8700G, **não ganho E2E observado**. No par assimétrico
o ganho pode ser mascarado pelo worker; na referência homogênea, mensurar
o efeito no caminho crítico. O perfil coloca CM agrupado em~5,4% dos
kernels do líder; ganho total tem teto modesto, apesar do bom ganho local.

Proposta posterior: mesma seleção CM existente, flag própria de diagnóstico,
trocar os8 pares de conversão+CM por8 tile64; evitar alocar/grow do scratch
de pesos quando dispensável, manter conversão comum de heads, offsets,
strides, fallback e out_b. Não extrapolar para M não alinhado sem tratamento
do prefixo/cauda. Pode testar grid.z para os grupos depois, se reduzir8
dispatches demonstrar ganho adicional; isso seria novo shader, não medido.

Aceitação: memcmp contra CM convertido com pesos/ativações reais, grupos
1/4/8, strides/padding/tails, ordem com out_b, TP50, trajetória, corpus e
4+4 E2E. Sem cache permanente de pesos F16 e sem aumento de GTT.
[Harness](artifacts/final-review-next-20261011/audit_group8_tile64.c).

### N2 — limite mais justo para grid.y do T4 Qwen: melhoria pequena e barata

Hoje pair/down lançam `grid.y=P=n_tokens×n_slots`, embora o tile-build
publique `sum_e ceil(c_e/4)` tiles e o shader faça early-return nos demais.
Para E experts owned e P pares totais (incluindo remotos), um limite seguro é:

```text
B = min(P, floor((P + 3 × min(E,P)) / 4))
grid.y = B
```

Prova: para cada expert não vazio, `ceil(c/4)≤(c+3)/4`; o número de
experts não vazios é≤min(E,P), e o total de pares locais é≤P. O número
inteiro de tiles é portanto≤B. Não exige readback nem conhecer o histograma
exato; manter contas largas para evitar overflow. Sentinelas remotas tornam
o limite conservador, sem torná-lo inseguro.

Fixture M128, slots10, E64: P1280, B368, tiles reais320. Três execuções
por modo em ordens alternadas; PK8/RROWS2, pair+down:

| Grade | Mediana ms | Mudança vs atual |
|---|---:|---:|
| Atual1280 | 30,333 | referência |
| Limite368 | **29,229** | **−3,64% tempo**, 1,038× |
| Exata320 | 29,242 | −3,60% tempo |

Complemento com **E256**, mesmo M128/slots10: todos os experts locais
recebem5 pares, logo tiles reais512 e limite512. Também três execuções por
modo, ordens alternadas, memcmp0 nos quatro braços:

| Grade E256 | Mediana ms | Mudança vs grade1280 |
|---|---:|---:|
| Atual1280 | 37,865 | referência |
| Limite512 | **36,937** | **−2,45% tempo**, 1,025× |
| Exata512 | 36,994 | −2,30% tempo |

O ganho persiste com256 experts, mas diminui em relação à fixture E64.
O limite simples empatou com a grade exata dentro da variação da bancada;
dispatch indireto pode ser adiado até provar economia adicional. Essa
fixture E256 ainda é todos-locais e uniforme: **não é a distribuição real
do EP512/256**, que inclui sentinelas remotas. Não houve medida da cadeia
completa ou ganho E2E de N2.

Aceitação posterior: prova/bateria CPU do limite, rotas skewed/vazias,
E1/64/256/512, todos-remotos, caudas M, memcmp integral da cadeia e
micro+4+4 E2E. Manter scratch/tile-count e ordem numérica; mudar apenas a
grade primeiro. [Harness](artifacts/final-review-next-20261011/audit_qwen_grid.c).

### N3 — continuação de Q1: cargas compactas e híbridos orientados a rotas

Confirmado benefício do hoist atual no corpo sintético: M17
5,462→4,835 ms; M65 20,994→16,315; M128 41,804→29,335.
Próximas etapas já propostas e ainda não implementadas são cargas compactas
dos blocos Q8_0 de34 B e T8 somente para experts grandes.

Risco concreto: stride34 só garante alinhamento de2 B por bloco; não
reinterpretar todo bloco como u32/uvec4 alinhado sem prova de acesso.
Antes de escolher T8, obter histograma de todos os48 layers/rank e medir
registers, spills, ocupação, conversões e cadeia completa. O ganho da grade
N2 tem evidência mais direta e menor complexidade.

### N4 — contexto longo D2/indexer: condicional ao perfil headless

A poda atual limita o prefixo compressed; ainda pode atravessar buracos
de topk/cmask dentro do prefixo. Uma união de blocos realmente visíveis pode
evitar trabalho, preservando a ordem dos blocos restantes. Reusar união e
trim, medir custo do bitmap e evitar subgroup em fluxo divergente.

Não há ROI novo demonstrado em ctx2048, e os controles atuais não qualificam
cache longo/continuação indexed. Medir headless após a troca do worker;
não promover com base somente em fixture NC512/vis64. Tampouco voltar a
prefetch/residência PLE sem novos dados de hit-rate/I/O.

## 6. Oportunidades condicionais e conclusões revisadas

**D3:** quatro novas execuções da ilha down deram WMMA/DP4=1,12/1,20/
1,19/1,24×, favorecendo WMMA, contra0,89× no registro anterior. Exemplo:
0,423 ms WMMA versus0,474 DP4. O sinal não é robusto o suficiente para
declarar WMMA incapaz de ganhar. Porém todas imprimiram **2/65536 diferenças
contra o oráculo** e a comparação não representa o DP4 T4 atual com toda
a cadeia. O nome “integral” significa decode+epílogo dessa ilha, não gather,
quantização, routing, SwiGLU, redução e exchange do modelo.

Manter produção DP4. Se houver nova pesquisa, primeiro repetir em objeto
quente, medir ambos no mesmo submit/order alternada, comparar ao kernel
atual e explicar `bad=2`. Só depois avaliar epílogo/barreiras/tiles e exigir
≥10% de economia da cadeia relevante, com numérica aceita. Rank inferior
a N1/N2; nenhum novo kernel foi criado aqui.

**Q4:** nova bancada M128 confirma que há cruzamento por shape:

| Projeção | SIMD ms | Conv pesos+x+CM ms | Erro relativo máximo impresso |
|---|---:|---:|---:|
| QKV2560→4096 | 2,227 | 2,362 | 2,55% |
| V/z2560→3072 | 1,682 | 1,646 | 2,68% |
| QSA Q2560→6144 | 3,480 | 3,028 | 2,60% |
| Output compacto3072→2560 | 1,692 | 1,061 | 3,05% |

QSA é~1,149× e output~1,595× nessa fixture, incluindo conversões.
São um único sweep novo e não pesos/ativações reais do grafo. **Não promover**:
continua arredondando ativações/pesos ao contrato F16, distinto do F32
direto do Qwen final. Alternativas que preservam F32/toktile devem ser
avaliadas primeiro; não inferir trajetória aceitável desses erros locais.

**D1:** o sweep M512 confirmou a geometria escolhida, agregado elegível
aproximado23,706→16,690 ms (−29,6%). Um sweep M128 sugeriu4×8 em algumas
contrações; a repetição restaurou3×16 como melhor escolha nos alvos. Não
trocar o seletor de produção com base naquele outlier nem estender fold HC
à geometria das projeções densas sem medir seu próprio contrato.

## 7. Próximo lote proposto e gates

1. Corrigir A01 numa futura sessão de implementação e fechar testes de
   fragmentação/QSA/continuação/REPL. Tornar braços OFF e batch explícitos
   nas novas filas; atualizar vereditos numéricos dos harnesses.
2. R0 do **par8700G/8700G após substituição**: hashes/quant/shards, mesma
   RAM/driver, split50, flags efetivas, payload/fragments, rotas completas
   e separação de kernels/espera/transferência. Os controles de hoje são
   baseline do hardware assimétrico, não certificação do par futuro.
3. Implementar e qualificar N1 isoladamente; depois N2. Ordem pode inverter
   se a instrumentação mostrar que o custo de dispatch domina o Qwen.
4. Reavaliar N3 com histograma/ISA/cadeia completos. D3/Q4 e contexto longo
   permanecem pesquisa condicional, sem promoção automática.

Para cada promoção: um fator por A/B, mesmo hash/configuração, warmup,
4 runs válidos por braço intercalados, mediana/faixa e rejeição de resets,
fallbacks ou flags incorretas. Gates numéricos devem distinguir bit-exato
do caminho com tolerância; comparar logits/trajetória além de stdout e
incluir tails, sentinelas remotas, continuação/REPL e estado. Usar os mesmos
quants e admissão real. Modelo somente pela fila destacada; ctx>2048 apenas
headless; aguardar GTT drenar em ambos os nós.

## 8. Artefatos e reprodução

- [README da bancada](artifacts/final-review-next-20261011/README.md):
  harnesses, escopo, comandos e cautelas de reprodução.
- [analyze.py](artifacts/final-review-next-20261011/analyze.py) gera
  [analysis.json](artifacts/final-review-next-20261011/analysis.json) a partir
  dos logs/status. Histogramas DS worker são classificados pelos payloads
  dos gates; os contadores de86/688/602 confirmam os dois chunks principais.
- Filas/estados `queue-micro`, `queue-grid`, `queue-grid256`, `queue-followup`, `queue-final`
  na pasta da sessão; logs/guards e `runs/*/{leader,worker}.log,status.txt`.
- [Snapshot final líder](artifacts/final-review-next-20261011/session-final.txt),
  [worker/hash/CPU/GTT](artifacts/final-review-next-20261011/worker-after.txt),
  inventários SHA256 antes/depois e comparação sem alterações.
  A [checagem após o complemento E256](artifacts/final-review-next-20261011/hash-comparison-final.json)
  reconferiu os1.320 itens não-GGUF, também sem alterações.

Os artefatos anteriores foram preservados. O topo de RESUME/AGENT e o novo
handoff apontam para este audit; “campanha implementada/encerrada” no
histórico não deve ser confundida com “todos os gates do audit cumpridos”.

## 9. Execução complementar — 2026-10-11

Depois da auditoria inicial, foram executadas verificações adicionais sem
modelo: a suite verify-protocol atual terminou `ALL OK`; o planejador Qwen
fragmentado passou 16.416 combinações; e o seletor batch passou 34 casos
contra a chamada token a token, sem diferenças em IDs, counts, scores ou
máscara causal. A bancada Vulkan correu no líder 8700G sob `vk-queue.sh
--detach` e guard desktop; pico GTT arredondado 0 GiB e `MemAvailable`
mínimo 90.867 MiB.
Essas provas reduzem as lacunas de hello/planner e do seletor QSA, mas não
fecham data-path RDMA negativo, teste antigo↔novo, estado/continuação/REPL
nem a qualificação 4+4.

As três primeiras tentativas do novo harness Q3 foram descartadas por erros
do próprio harness: uma inicializou os buffers antes do Vulkan; outras
assumiram stride fixo64, embora a API retorne `min(n_ctx, selected_cap)`.
O harness foi corrigido para inicializar Vulkan e usar o stride retornado;
a execução final `r4` passou nos 34 casos. Os guards não registraram aumento
relevante de GTT nem reset. Logs das tentativas e estado final estão em
`state-execute-q3*`; só `r4` é resultado válido.

O worker foi consultado por `ssh root`: Ryzen 5 8500G/Radeon 740M, sem
processo ds4, GTT usado 63.569.920 B (~60,6 MiB), `MemAvailable` ~89,9 GiB.
O executável
em `/root/ds4-cluster/ds4` tem o hash de referência
`7aa75a3d41244c3f28c1ba731a0abbccee7170cd3664dc30926b217290d1c799`; este
snapshot continua sendo hardware temporário e não qualifica o par homogêneo
8700G. No líder, `pi-resume` encontrou Xorg vivo, nenhum ds4 e GTT0,21 GiB.
Após a execução, os 1.320 arquivos não-GGUF do inventário foram novamente
comparados sem divergências; o GGUF já estava incluído na comparação integral
anterior: [resultado](artifacts/final-review-next-20261011/hash-comparison-execution.json).

Fontes e executáveis dos harnesses novos estão somente na pasta de artefatos;
nenhum fonte/shader/script/teste/binário de produção do ds4 foi alterado.
A validação final de links também corrigiu um destino relativo antigo em
`RESUME.md`; os links relativos dos documentos atualizados agora resolvem.
