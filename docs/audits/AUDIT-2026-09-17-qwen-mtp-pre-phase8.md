# Auditoria do Qwen MTP antes da fase 8

Data: 2026-09-17. **Decisão recomendada: manter a fase 8 suspensa e MTP default-OFF.**
Escopo: código atual, plano, evidências das fases 2–7b e pré-teste de coding;
comparação estática com PR #991 e llama.cpp. Nenhuma alteração de runtime,
pesos, defaults ou baseline; nenhuma nova inferência GPU/EP nesta auditoria.

## 1. Conclusão

Os dois sintomas são confirmados, mas têm níveis diferentes de explicação:

* **Desempenho:** há causas estruturais demonstráveis no código. O verifier
  é layer-major, porém o cálculo dominante continua por linha; apenas o
  intercâmbio FFN é agregado. O predictor ainda executa um caminho de
  referência com redução MoE e argmax na CPU. Não basta aumentar K.
* **Aceitação:** os registros mostram `A=0` em todos os 1.024 ciclos EP do
  sweep K=1..4. Isso demonstra falha da primeira proposta em cada ciclo;
  **não identifica a causa raiz semântica**. O teste em nó único enfraquece a
  hipótese de defeito exclusivo do EP, mas não distingue predictor errado,
  target/residual errado, artefato incompatível ou trajetória inadequada.
* **Validação:** CPU ds4 == Vulkan ds4 e commits forçados corretos são bons
  testes de implementação/transação; não são um oráculo externo do MTP.
  A saída OFF já é degenerada. Classificar o caso como “baixa qualidade do
  predictor” ou culpar somente `--raw` excede as evidências disponíveis.
* **Medição:** o OFF do pré-teste mantém o predictor carregado **e executa
  teacher forcing durante o decode**. O sweep também usa logs por gate.
  Seus números são diagnósticos, não autoridade para promoção.

Recomendo fechar primeiro uma comparação externa com entradas idênticas,
começando pelo target e por d1. Depois, remover os custos estruturais do
verifier/predictor e executar a matriz oficial com controles corretos.

## 2. Proveniência e verificações realizadas

O binário e fontes relevantes continuam iguais aos do pré-teste:

| Arquivo | SHA-256 atual |
|---|---|
| `ds4` | `d577953f6fe81f2dc08b7f787939535adf2c8239aa32986433091b552773374b` |
| `ds4.c` | `58c3277f09824cc534b660e3c71d074a912e10704fd749c6cc6c953479ec3a43` |
| `ds4_qwen4exp.c` | `dc417b883cdd5b4d3e1ebcccf05640bf1c12f9fe36b4e28ef1da1249da553a8c` |
| `ds4_tp.c` | `856fb7d03cb99b939897781ebaee913f5f636b4e721d32141a9f89d0d1d0c2c4` |
| `ds4_cli.c` | `12c636d8beef4ba328aefca7e0a264c3c4652601b2b35c7d2a05a4c07ad5b612` |

O worktree tem muitas alterações anteriores; HEAD isolado não representa o
código auditado. O predictor é o Q8_0 de 34 tensores identificado no handoff
por `cd87e5d1a4dadaeed63e35929f3b2f28d13e081b4cd32e00f2835095ec09351e`.
Esse hash do GGUF é evidência arquivada; não fiz nova leitura integral do peso.

Verificações novas, sem inferência:

1. Reanálise independente dos logs: contagem de ciclos, posições 94..349,
   M real, A, c, 48 gates/ciclo e igualdade dos 256 tokens OFF/ON.
2. Recompilação isolada em `/tmp` do teste CPU de referência, usando os
   fontes atuais: **passou** todos os casos sintéticos existentes.
3. Inspeção do objeto Git local do PR #991, commit
   `ccea7688276a9da8fc1453b13dad3e5c1c044ce2`, e do llama.cpp local
   `159b741427337a2e9a58b08121001545d66b5825`.

Resultados reproduzíveis: [script](artifacts/qwen-mtp-pre-phase8-20260917/recheck.py),
[métricas e hashes dos logs](artifacts/qwen-mtp-pre-phase8-20260917/recheck.json),
[teste CPU](artifacts/qwen-mtp-pre-phase8-20260917/cpu-ref-test.log).
O teste CPU não executa os pesos reais nem prova aceitação. Os testes GPU,
lifecycle e EP citados abaixo são resultados históricos dos handoffs.

## 3. O que o pré-teste realmente mediu

Fixture fixa: 94 tokens de prompt, `--raw`, N=256, ctx=4096, temp=0,
seed=42, EP 50/50, shared/vocab split ligados. Todos os valores de tempo
abaixo vêm dos logs arquivados, sem nova campanha.

| Modo | tok/s | Propostas | Aceitas | draft ms/ciclo | verify ms/ciclo | select+repair ms/ciclo | commit ms/ciclo | total ms/ciclo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF com predictor | 14,72 | 0 | 0 | — | — | — | — | — |
| K=1 | 6,29 | 256 | 0 | 11,74 | 138,21 | 2,64 | 3,00 | 158,88 |
| K=2 | 4,31 | 510 | 0 | 24,09 | 198,72 | 2,67 | 3,03 | 231,81 |
| K=3 | 3,31 | 763 | 0 | 35,48 | 257,60 | 2,74 | 3,01 | 302,13 |
| K=4 | 2,66 | 1.015 | 0 | 48,33 | 317,96 | 2,75 | 3,09 | 375,56 |

São 256 ciclos por K, todos com c=1. Há ainda cerca de **3,3–3,4 ms/ciclo**
dentro de total_ms e fora dos quatro componentes; não atribuir esse resíduo
inteiro à rede. O campo verify_ms cronometra o executor, não toda a operação
distribuída READY/RESULT/merge; ver `qwen_mtp_tx_verify_run`, `ds4.c:69004`.

Os 2.544 drafts são propostas geradas, não 2.544 comparações independentes.
A aceitação para no primeiro mismatch (`ds4.c:69698` aproximadamente):
depois que d1 falha, d2..dK não são aceitos nem têm sua qualidade marginal
estabelecida. As quatro células repetem os mesmos prefixos target; não se
deve estimar uma taxa populacional como se fossem ensaios independentes.

Os logs permitem recuperar b, pending e A, mas não contêm todos os drafts,
logits, ranks do token correto nem fingerprints de R/cache. Não é possível
reconstruir retroativamente a primeira divergência numérica.

### 3.1 OFF não significa ausência de trabalho MTP

`DS4_MTP_SPEC_DISABLE` só é consultado no CLI, para saltar o ciclo
especulativo (`ds4_cli.c:738`). Com `s->qwen_mtp` presente, cada avaliação
normal chama `qwen_mtp_session_prime_rows` (`ds4.c:72601`), que executa o
bloco predictor sem head e atualiza seu cache (`ds4.c:68595`). O mesmo ocorre
no prefill (`ds4.c:72898`, `72941`).

Portanto, os 14,72 tok/s incluem manutenção do predictor. Essa manutenção
pode favorecer artificialmente a comparação de ON com esse OFF; a magnitude
exata exige um controle sem `--mtp`. Não subtrair os 2,6 ms do campo repair
para estimá-la: com A=0 esse campo mede principalmente restore/carry, não
uma execução teacher-forced completa.

Para a fase 8, distinguir:

* **OFF real:** mesmo binário, sem predictor/`--mtp`, com o mesmo caminho
  greedy de leitura do head; confrontar também o binário pre-MTP congelado.
* **Predictor carregado + teacher forcing, sem especulação:** o controle
  atual, útil para decompor custo e conferir invariância.
* **ON:** draft + checkpoints + verify + repair + protocolo + frontend.

O OFF emite o último token sem avaliá-lo; ON realiza seu último ciclo.
Isso explica a diferença histórica de 48 gates e deve ser explicitado no
denominador. É uma diferença pequena, incapaz de explicar a perda de 2–5×.

### 3.2 Limite econômico, com as ressalvas corretas

Para ciclos estacionários sem corte de saída, seja T0 o custo por token OFF
e A a profundidade aceita. Há ganho quando:

`E[T_ciclo] < T0 × (1 + E[A])`.

Usando **condicionalmente os custos observados** e T0=67,93 ms do OFF atual:

| K | E[A] necessário | A máximo | total/(K+1), ms/token | Redução mínima de custo com aceitação total |
|---|---:|---:|---:|---:|
| 1 | >1,34 | 1 | 79,44 | >14,48% |
| 2 | >2,41 | 2 | 77,27 | >12,08% |
| 3 | >3,45 | 3 | 75,53 | >10,06% |
| 4 | >4,53 | 4 | 75,11 | >9,56% |

Isso é uma projeção de break-even, **não uma medição de aceitação total**:
ela mudaria o número de ciclos, a trajetória dos drafts, os restores e o
teacher forcing. M também encolhe no fim da saída. O quadro demonstra que
há um problema de custo além da aceitação; não estabelece um teto físico
universal de throughput. Como repair com aceitação exige trabalho adicional,
ele precisa ser medido por profundidade. O OFF puro também precisa ser medido.

## 4. Causas do desempenho insuficiente

### P1 — Batch de protocolo, cálculo dominante ainda por linha

No caminho EP `qwen_vulkan_executor_eval_verify_tp` (`ds4.c:71500`):

* cada layer contém um loop pelas M linhas para HC, QSA/GDN e snapshots;
* `qwen_vulkan_moe_verify_rows` (`ds4.c:63893`) chama `qwen_moe_tensor`
  M vezes, suprimindo os intercâmbios individuais, e só então troca a banda;
* o output HC/head também é calculado em M chamadas de uma linha;
* há cópias repetidas entre scratch de uma linha e buffers da banda.

O contrato de 48 gates por ciclo está implementado, mas não implica M linhas
pelo custo de uma. Verify responde por aproximadamente **85–87%** do tempo
de ciclo registrado, incluindo custos do executor e suas esperas.

**Solução:** kernels pequenos M=2..5 com reutilização de pesos/ativação e a
mesma aritmética do decode, priorizando MoE, projeções GDN/QSA e head. Separar
projeções paralelizáveis da recorrência causal; salvar prefixos sem inverter
recorrência. Medir GPU, dispatch, cópias e espera EP antes de escolher fusões.

### P1 — A qualificação 6b deixou os kernels decisivos bloqueados

O [handoff 6b](../handoffs/HANDOFF-2026-09-17-qwen-mtp-phase6b-qualify.md)
registra HC/PLE exatos, mas MoE batch com `top_mismatch=3/5`, rotas diferentes,
e frontend/recorrência row-offset com divergência grande. O ganho do tier
qualificado foi apenas 1,02–1,04× sobre o tier exato por linha.

`DS4_QWEN_MTP_VERIFY_BATCHED` não é uma solução pronta para EP: o dispatcher
testa band antes de TP (`ds4.c:71213`) e o executor band recusa TP ativo
(`ds4.c:71817`). Ligar `all` não entrega batch EP qualificado.

**Solução:** resolver a primeira diferença de rota/soma/offset na 6b e
requalificar cada primitiva contra o M=1 do próprio modo, incluindo todos os
B_c, continuação e limites causais. Depois integrar no EP. Não promover
kernels de prefill que mudem a trajetória greedy para obter velocidade.

### P1 — Predictor ainda tem implementação de referência no hot path

`mtp_gpu_moe` (`ds4.c:68055`) lê os 512 logits do router no host, seleciona
experts na CPU, despacha gate/up/down separadamente e lê dez outputs mais
shared output/scalar. Acumula os vetores na CPU e os envia de volta ao device.
`qwen_mtp_session_draft_ex` (`ds4.c:68694`) aloca um vetor de **993.280 bytes**
e lê os 248.320 logits para argmax na CPU a cada proposta. Há ainda projeções
e/h separadas, alocações e views transitórias.

**Solução:** router/top-k e redução Q8 locais no device, grouped experts,
shared combine no device, argmax completo no device, scratch persistente e
menos submissões. A cabeça Q8 lê aproximadamente 644 MiB de pesos por
proposta; eliminar readback não elimina esse custo de banda. Manter vocabulário
completo na primeira correção, conforme o plano.

### P2 — Prefix banks, repair e priming precisam de medição separada

A 6b mediu `(M−1) × 112,57 MiB` de stores de prefixo, além de B0 e restore.
É tráfego relevante na DDR compartilhada. O campo repair_ms do ciclo inclui
`qwen_mtp_tx_select`, portanto mistura rollback e predictor repair.

Com c=1, `qwen_mtp_session_repair` (`ds4.c:69444`) **não** executa seu loop
teacher-forced: conserva a linha D_(n−1) válida e copia o carry target.
Não se pode extrapolar os 2,6–2,8 ms para aceitação parcial/total. Priming
também percorre uma linha por vez; ele pesa na TTFT, especialmente em 2k/8k.

**Solução:** contadores separados de B0/store/restore, linhas teacher-forced,
head, re-prime e TTFT; medir A=0..K. Depois testar stores de prefixo fundidos
na recorrência e priming/repair em banda sem heads intermediários.

### P2 — A instrumentação ainda não atende integralmente ao plano

O sweep usa `DS4_QWEN_TP_EP_TRACE=1`, logs por gate e ordem única OFF,K1..K4.
O §9 do plano exige agregação de baixo custo e proíbe esses prints na medição
autoritativa. O tempo residual e o alcance reduzido de verify_ms também
impedem atribuir todo o overhead a compute ou rede.

**Solução:** diagnósticos curtos com traces; A/B repetido e alternado sem
prints por gate, contadores agregados, limites de tempo bem definidos e
separação entre prefill, decode e total. Não antecipar quanto isso recuperará.

## 5. Aceitação zero: o que foi descartado e o que permanece aberto

### 5.1 A estrutura temporal auditada é coerente com o PR #991

O código usa R de quatro streams antes do output HC. O priming consome
`(R_i, x_(i+1))`, guarda o último R e deixa o predictor uma linha atrás.
d1 usa esse carry com b; d2..dK usam feedback anterior à redução HC final.
Aceitação compara d1 com o head target **depois de consumir b**.
Repair substitui o sufixo recursivo com R target, conservando a primeira linha
que já usou R verdadeiro. Não apareceu um off-by-one demonstrável nessa
leitura (`ds4.c:68540`, `68694`, `69444`, `69569`).

No PR fixado, `qwen4_ref_mtp` e `qwen4_graph_mtp_steps` empregam o mesmo
pareamento, hnorm achatado e projeções e/h. Isso é concordância estrutural,
não comparação numérica com os mesmos tensores. A referência foi examinada
no objeto Git local; [origem fixada do código](https://github.com/antirez/ds4/blob/ccea7688276a9da8fc1453b13dad3e5c1c044ce2/ds4.c).

O [MTP Qwen4Exp do vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/mtp.py)
corrobora full attention sem PLE, norm do hidden achatado e feedback
multi-stream separado da entrada do head. Foi consultado como confirmação
arquitetural; não foi executado nem usado como referência numérica fixada.

### 5.2 Hipóteses a separar, em ordem de investigação

| Hipótese | Evidência atual | Teste que decide |
|---|---|---|
| Target/residual já divergente antes do MTP | OFF produz texto degenerado; não há comparação externa dessa fixture | Logits e R target contra referência com mesmos IDs e prefixos teacher-forced |
| Erro comum CPU/Vulkan no predictor | Os testes compartilham convenções locais; faltou oráculo independente | Mesmo R, embedding, posição e cache em ds4 e referência, etapa por etapa |
| Artefatos target/MTP não compatíveis numericamente | Tokenizer e dimensões iguais não provam procedência/qualidade dos pesos; target e head são quantizados separadamente | Manifesto de conversão/checkpoint e comparação do predictor real contra referência |
| Priming/cache errado em execução | Estrutura parece correta, mas trace não contém fingerprints | Comparar teacher forcing integral com estado incremental, em chunk boundaries e após rejeição |
| Efeito da trajetória raw/quantização | Fixture OFF não contém código funcional | Diagnóstico separado raw e chat oficial, mesmas regras dentro de cada par; preservar fixture congelada |
| Erro exclusivo EP/merge | Menos provável: nó único também aceita zero; commits forçados históricos passam | Instrumentar d1, P0 local/global e validade do head; comparar com o oracle M=1 do mesmo modo |

PLE está ativo nos logs, com tabela host-only/direct reader. Não há evidência
de PLE simplesmente desligado. `--raw` não prova, sozinho, a causa da saída
degenerada. Também não está demonstrado que o artefato Q8 esteja defeituoso.

Nesta fixture, o cache predictor fica abaixo de 354 posições, muito aquém
do top-k=2048. `mtp_gpu_qsa` (`ds4.c:67923`) pede todas as células visíveis
nessa faixa. Portanto, perda de contexto por truncamento top-k não é uma
explicação plausível para esse pré-teste; bugs de cache/atenção ainda precisam
do diferencial. Os limites de seleção 2047/2048/2051 continuam sendo testes
necessários para a futura matriz longa.

Uma diferença concreta a quantificar: o predictor CPU local arredonda o
resultado da atenção para F16 **antes do gate** (`ds4_qwen4exp.c:3174`),
e o Vulkan faz o mesmo (`ds4.c:68021` aproximadamente). A função CPU
`qwen4_ref_attention` do PR fixado não contém esse arredondamento explícito.
Isso não demonstra que F16 explique zero aceitação nem que todo o caminho
Metal opere como sua função CPU; exige comparação de intermediários. Não
mudar essa fronteira em produção por suposição, nem aplicar `+1` às normas
GGUF porque a classe upstream se chama GemmaRMSNorm: a conversão dos pesos
precisa ser respeitada.

### 5.3 O llama.cpp local precisa de mais que um ajuste no loader

Confirmei o diagnóstico de indisponibilidade descrito no
[handoff do oracle](../handoffs/HANDOFF-2026-09-17-qwen-mtp-semantics-llama-oracle-stop.md).
Mas sua sugestão de um patch **somente de loader** está incompleta:

* `src/models/qwen4exp.cpp` não vincula os tensores nextn nem trata mtp_only;
* seu construtor de grafo (`:338`) inicia com token embedding repetido e
  executa o trunk, sem entrada de hidden MTP nem projeção e/h;
* o grafo não atribui `h_nextn`; termina com `t_embd` após o output mixer
  (`:429`), enquanto o driver MTP precisa do residual de quatro streams.

Portanto, tornar o arquivo carregável não cria um oracle MTP válido.
Seriam necessários loader, grafo predictor, exportação de R do target e
integração da memória/contexto. Isso deve ser desenvolvido e validado como
suporte novo, isoladamente, sem chamá-lo de plumbing já comprovado.

O driver genérico `common/speculative.cpp:1344` também documenta posições
MTP em outra convenção; não copiar um deslocamento de posição diretamente
para corrigir ds4 sem controlar todo o cache e o grafo da arquitetura.

Alternativa mais direta: harness independente da referência CPU do PR #991
com adaptador restrito aos 34 tensores e entradas R/cache congeladas. O PR
usa um mapa de modelo com embedding/head próprios de sua configuração;
o adaptador deve explicitar os pesos do arquivo MTP fornecido. Rodar Metal
exigiria hardware apropriado. Nenhuma dessas alternativas foi executada aqui.

## 6. Plano de resolução antes da fase 8

### Etapa A — Instrumentar e obter verdade semântica

1. Congelar IDs do prompt atual e uma sequência teacher-forced curta. Capturar
   target logits, margem top1/top2 e R antes do head. Comparar target ds4
   versus referência antes de depender da qualidade de seus drafts.
2. Construir o oracle predictor independente com os mesmos pesos. Para cada
   posição registrar `n, b, d1, argmax(P0), rank_target(d1), rank_draft(P0)`,
   margens, finitude e hashes de R/cache. Fazer primeiro K=1, sem transação.
3. Localizar a primeira diferença em embedding/enorm, hnorm, projeção e/h,
   HC-attn, Q/K/RoPE/cache, atenção/gate, router/experts, HC-FFN e head.
   Corrigir apenas a etapa comprovadamente errada.
4. Conferir priming desde zero versus incremental, chunk tails, rejeições
   repetidas e repair A=0..K. Só depois comparar cadeias K>1.
5. Se ds4 e oracle concordarem mas ambos aceitarem zero, investigar target,
   procedência/quantização e formato da tarefa. Manter a fixture congelada;
   adicionar controles úteis sem substituir o resultado negativo.

**Gate A:** equivalência numérica externa com tolerâncias e margens
justificadas, sem divergências inexplicadas de top-1, e explicação reproduzível
da aceitação observada. Aceitação zero correta é um resultado possível, não
um motivo para relaxar a regra greedy.

### Etapa B — Tornar a execução economicamente viável

1. Criar OFF real e separar tempos de snapshot, restore, predictor repair,
   head, priming e protocolos; repetir custos por M e por A.
2. Eliminar host MoE/readback de logits do predictor mantendo as contas
   comparáveis ao oracle e vocabulário completo.
3. Reabrir a qualificação 6b dos kernels caros com batch pequeno; corrigir
   divergências MoE/GDN antes da integração EP. HC/PLE isolados não bastam.
4. Medir o custo por token efetivamente emitido com a distribuição de A
   observada. Só depois avaliar K adaptativo ou desligamento automático
   quando a aceitação não paga o custo. Isso limita perdas, não corrige
   predictor semanticamente errado.

**Gate B:** ganho repetível contra OFF real no mesmo modo e equivalência de
tokens/estado. Nenhuma taxa arbitrária como “50% de aceitação” substitui a
equação de break-even com custos medidos.

### Etapa C — Retomar a campanha oficial

Executar a matriz congelada short/code/2k/8k single/EP do plano, com repetições
OFF/ON alternadas, auditoria por gate desativada, TTFT e tempo total além de
tok/s, memória/faults, EOS/cancel/reset/save/load e A=0..K. Preservar o baseline
pre-MTP e os defaults target. Se não houver ganho líquido confiável, o
resultado correto da fase 8 é manter OFF.

## 7. O que aproveitar do PR #991

A leitura do código fixado sugere três direções úteis: predictor com routing,
redução e argmax no device; projeções de várias linhas agrupadas; controle
explícito dos kernels de atenção no verify (o caso de três linhas divide em
2+1 para preservar consistência). Sua transação e streams servem de referência
de semântica, não de layout a copiar. Fonte: [PR #991](https://github.com/antirez/ds4/pull/991)
e [código fixado](https://github.com/antirez/ds4/blob/ccea7688276a9da8fc1453b13dad3e5c1c044ce2/ds4.c).

Não importar números de Metal para a APU/EP local, aceitação estocástica
oportunista ou redução de vocabulário. Os flags de head reduzido presentes
nessa referência mudam as propostas e demandariam experimento separado.

## 8. Limites da conclusão

Esta auditoria confirma o custo estrutural, as falhas de cobertura semântica
e as ressalvas metodológicas. **Não localizou ainda uma operação comprovada
como causa da aceitação zero.** O próximo experimento decisivo é o diferencial
target/predictor com entradas congeladas, não outro sweep de K no mesmo
caminho. Os arquivos originais e a implementação permanecem inalterados.
