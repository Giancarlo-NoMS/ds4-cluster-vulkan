# Audit readonly — revisão dos seletores e próximos alvos — 2026-10-11

**Os três itens executáveis S01/S02/S03 foram implementados no código e estão automáticos nas shapes elegíveis. A qualificação não está integralmente encerrada:** o binário padrão do worker permanece anterior ao lote, o verificador de trajetória aceita dados inválidos, há falhas de submissão registradas na campanha anterior e faltam alguns gates de cobertura. Não identifiquei erro de cálculo nas formas efetivamente verificadas. Os dumps reais passaram uma rechecagem independente, inclusive comprimento e finitude.

Esta sessão não alterou código, shaders, headers, objetos, executáveis ou configuração do worker. Reutilizou executáveis e SPIR-V existentes, sem make ou recompilação. O inventário cobre 1.268 arquivos de produção; a comprovação final está em [hash-comparison.json](artifacts/shader-followup-readonly-20261011/hash-comparison.json). As alterações de trabalho ficaram em documentação, logs, JSON/CSV e links simbólicos de bancada. Os microbenchmarks usaram cache isolado; os wrappers existentes puderam usar o cache padrão do backend, que não é código de produção e não integra o inventário. Nenhum commit.

## 1. Escopo, ambiente e método

Referência auditada: [audit anterior, seção 10](AUDIT-2026-10-11-novos-shaders-proximas-otimizacoes-readonly.md#10-execução-e-promoção-2026-10-11) e [handoff da execução](../handoffs/HANDOFF-2026-10-11-execucao-novos-shaders.md). Alvo permanece 8700G/780M e futuro par 8700G/8700G, split 50/50. O worker ainda é 8500G/740M; só foi consultado via SSH root para hardware, hashes e processos. Não orientou geometrias nem balanceamento. [Ambiente](artifacts/shader-followup-readonly-20261011/environment.json), [consulta ao worker](artifacts/shader-followup-readonly-20261011/worker-readonly.txt).

Foram concluídos **136/136 labels rc0**, em três filas destacadas, estritamente sequenciais: varredura 64, confirmação 60 e controles 12. Três labels reexecutaram os wrappers de produção existentes. Bancadas: 1.226 medianas de variante/fixture, 13.486 amostras GPU/wall e **2.452 relatórios de paridade sem diferenças, não-finitos ou corrupção do padding**. Cada mediana interna usa 11 amostras, três aquecimentos e ordem giratória. Casos selecionados foram repetidos em três processos.

Os tempos GPU são timestamps Vulkan de dispatches; wall inclui begin/record/submit/wait. Excluem criação de pipelines, preenchimento e comparação. Tabelas: mediana das reduções contra a referência do mesmo processo; faixa mínimo/máximo entre processos, sem intervalo de confiança. Os tempos nas colunas são medianas independentes e podem produzir percentual ligeiramente diferente. Os novos números são de kernels/cadeias sintéticas; não são novo E2E ou velocidade do modelo completo.

A primeira varredura reutilizou protótipos da pesquisa anterior. A confirmação usou um diretório espelhado com links para os SPIR-V atuais, preservando executáveis/fontes dos harnesses. Isso importa: pair lazy e groupz não são binariamente iguais aos protótipos, mesmo removendo debug; down lazy é igual após normalização. Todas as tabelas positivas abaixo usam as referências de produção atuais; candidatos KT64/fusão continuam artefatos de pesquisa. [Correspondência dos shaders](artifacts/shader-followup-readonly-20261011/shader-equality.json). Os três headers correspondem aos SPIR-V e as três sequências estão presentes no ds4 e no test_vulkan_parity; spirv-val Vulkan 1.3 passou.

Não se carregou nenhum modelo. Guard específico mais restritivo: 4 GiB GTT / 16.000 MiB MemAvailable, Xorg vivo, além do fault gate existente. GTT máxima amostrada 0,205 GiB; MemAvailable mínima 90.788 MiB; nenhum fault novo. Contador de command submission permaneceu em 7. [Verificação agregada](artifacts/shader-followup-readonly-20261011/verification.json).

## 2. Integralidade da implementação

| Item | Implementação observada | Veredito e limites |
|---|---|---|
| S01 lazy Q8 | Pair M≥64, down M≥83; 2560→640→2560, slots10, PK8/RROWS2; rollback desliga apenas lazy. | Implementado. Shapes elegíveis dividem os outputs por oito, impedindo dereferência de referências não inicializadas na última linha. Não generalizar o shader sem guard de linha nas cargas e arrays compatíveis com RROWS/PK. |
| S02 output_a groupz | Groups8, group_dim4096/rank1024, M64 ou M≥256; caminho CM exige M múltiplo16. Fallback tile64 preservado. | Implementado. Os offsets de grupo/strides token-major e as barreiras packing→output_a→out_b estão corretos nas formas verificadas. Rank múltiplo16 e M múltiplo16 garantem fragmentos CM completos. |
| S03 K-slice RR4/TR12 | Full_in6144, k_cnt3072, out2560, x_stride3072, x_elem_off0, M17/M83. | Implementado. x_elem_off0 não significa k_off0: as janelas de pesos k_off0 e k_off3072 são elegíveis. Demais formas mantêm a geometria anterior. |
| Integração | Makefile inclui fontes/headers; gerador percorre os shaders; seletores, fallback, headers e binários presentes. | Nenhum opt-in exigido para os caminhos novos no código atual. A família DeepSeek liga coopmat pelo engine em ds4.c:20090. |
| Hipóteses negativas/condicionais | Fusão, grid indireto, atenção esparsa, D3/Q4 e geometria universal não promovidos. | Isso corresponde à decisão do audit; não são implementações obrigatórias ausentes. |

Fontes: [seletores Qwen](../../ds4_vulkan.c:6444), [output_a](../../ds4_vulkan.c:17089), [K-slice](../../ds4_vulkan.c:18432). Wrappers reexecutados sem build: Qwen **121 checks/0 falhas**, output_a **226/0**, K-slice rc0 e memcmp nos dois offsets, incluindo M17/M83. Wrapper completo output_a mediu 1,1032× em M64 e 1,0268× em M256 nesta repetição, incluindo packing e out_b.

## 3. Achados que impedem dizer “tudo integralmente correto”

### R01 — P1: o executável padrão do worker ainda é anterior ao lote

Líder atual: SHA256 722d271bd1df5b759799d5271d789291391fb4827149e42c94944bc07a4744f4. Worker padrão /root/ds4-cluster/ds4: 304029cf8aa2233dac024cf405482818c020023f54d925765a7d76087accd5b2. O novo existe apenas em /root/ds4-cluster/audit-shader-next-20261011/ds4 e tem o hash do líder.

Os A/B anteriores foram corretamente executados com a cópia temporária alinhada. Porém, scripts/tp-final-run.sh usa o executável padrão do worker quando DS4_WORKER_BIN não é definido; o script base registra hashes mas não bloqueia seu desencontro. Portanto, a promoção no fonte está completa, a ativação no executável padrão dos dois nós não. Alinhar os executáveis e rejeitar desencontro de hashes antes de qualificação/operação com a configuração padrão. Nenhum arquivo remoto foi substituído nesta auditoria.

### R02 — P1: o gate de trajetória admite truncamento e não-finitos

O modo traj de [compare-logits.py](../../scripts/compare-logits.py:73) usa o mínimo dos comprimentos e não verifica finitude de todos os logits/logprobs. Duas fixtures CPU reproduziram sucesso indevido:

- Referência com dois passos versus dump com um: exit0, “tokens 1/1 idênticos”, OK.
- Mesmo número de passos, top-20 com logit não selecionado 1e999: exit0, “top-k max=inf”, OK.

[Fixtures e retornos](artifacts/shader-followup-readonly-20261011/gate-probes/results.json). A correção deve exigir comprimento igual e esperado, dados estruturais válidos e logits/logprobs finitos em todos os passos, preservando o contrato existente de tokens/near-tie/drift. Os exemplos não afirmam que os dumps reais estejam inválidos.

Reanalisei os oito dumps reais: todos têm 32 passos, logits e logprobs finitos, 32/32 tokens iguais e drift dentro do contrato. Qwen é byte-exato entre braços. DeepSeek ON2 é byte-exato ao OFF limpo; ON3 tem drift selecionado máximo 0,045792 e top-k 0,075556, sem divergência de tokens. Todos os 16 labels de performance tinham exit/verdict OK, hashes iguais nos dois ranks, stdout igual por modelo e zero deltas de fault. Taxas recalculadas: Qwen +10,293%, DeepSeek +0,297%. O pequeno ganho E2E DeepSeek tem quatro pares positivos, mas amostras sobrepostas; não é qualificação estatística/homogênea final. [Rechecagem independente](artifacts/shader-followup-readonly-20261011/implementation-review.json).

### R03 — P1: fault gate detectou falhas; o envelope de memória segue aberto

O último dump DeepSeek OFF e sua repetição tiveram dois erros de command submission cada no líder; pico amostrado 80,562 GiB e MemAvailable mínima 7.991/8.039 MiB. Nenhum ON daquele lote registrou fault, e os labels sujos não entraram nos números de performance. Ainda assim, não se pode declarar a campanha inteira zero-fault. O limite 82/5000 não preveniu os eventos; revisar admissão, picos transientes e margem do desktop antes de nova bateria longa. Pico amostrado não determina o pico contínuo ou um limiar seguro exato.

Há também uma tentativa anterior Qwen OFF com o binário 94d978ce943ca65a que falhou em header guard RDMA l12/tagb16/seq122/frag0; o audit consolidado destaca as falhas finais de memória, mas não enumera essa tentativa inicial. Ela não pertence ao conjunto de performance do binário final. A assinatura foi seguida de retries Qwen limpos, mas isso não demonstra sua causa raiz. Toda a história de falhas foi preservada na rechecagem JSON.

As mensagens do kernel não identificam o PID causador: ocorrer sob um label OFF não prova causalidade do shader OFF, nem caracteriza por si só falha ambiental resolvida. Mantém-se como incidente de sessão/admissão em aberto, sem atribuição causal inventada.

### R04 — P2: cobertura local não equivale à matriz inteira de aceitação

O wrapper Qwen lazy exercita quatro experts, dez slots, apenas um slot local/token e zera scratch antes de cada braço. A bancada maior cobre 256 experts e distribuições uniformes/skew/mistas, mas só pair→SwiGLU→down; deixa gather, tile-build, weighted merge e comunicação fora. Os testes do lote não constituem prova dedicada de reutilização de scratch com remotos e dados antigos, troca/growth/shrink de M, REPL/continuação e todos os tamanhos ativados pelos intervalos ≥64/≥83/≥256. Não houve nova suíte completa ou pesos GGUF nesta sessão.

Preservar como gates para qualquer expansão: tensors completos, CPU/oráculo existente, scratch reutilizado, remotos, skew, ambos offsets/strides relevantes, wrapper completo, trajetória repetida e E2E por shape real. As verificações cobertas passaram; não extrapolar isso para uma prova universal.

### R05 — P2: logs de seleção podem esconder mudanças de caminho

Em output_a, loop tile64 e groupz compartilham reported_tile64. Depois de um caminho aparecer, o outro pode não ser anunciado no mesmo processo; isso é relevante para REPL e troca de M. Pair/down lazy e RR4/TR12 também anunciam a seleção antes da criação efetiva do pipeline, que pode falhar e usar fallback. Reportar por caminho efetivamente despachado. Os logs dos A/B por processo e o dispatch trace dos wrappers sustentam os casos medidos; o defeito é de observabilidade, não erro numérico demonstrado.

## 4. Próximos alvos medidos

### N1 — expandir groupz por shape, preservando a exclusão M128

Mesmo shader groupz de produção, groups8/4096→1024, contra o loop tile64 vigente nas caudas abaixo de M256. Três processos por caso:

| M | Referência GPU ms | groupz GPU ms | Redução GPU | Faixa | Redução wall |
|---:|---:|---:|---:|---:|---:|
| 96 | 2.070614 | 1.908827 | 7.88% | 7.74–8.01% | 8.03% |
| 144 | 3.230378 | 2.822523 | 12.70% | 12.63–12.77% | 15.73% |
| 192 | 4.250997 | 3.643443 | 14.30% | 13.96–14.35% | 13.29% |
| 240 | 4.824727 | 4.629396 | 3.88% | 3.62–4.42% | 2.87% |

Prioridade principal de integração: ganho forte sem nova aritmética. Implementar apenas depois de medir packing→output_a→out_b nos novos M e confirmar frequência no grafo real. A bancada mede x F16 já pronto; não inclui packing ou out_b. Uma extensão universal M≥64 seria errada: o controle atual M128 regrediu **6,49% GPU / 6,98% wall** em três processos. Controles M256 e M512 confirmaram groupz mais rápido que loop em 2,97% e 6,09% GPU. Não extrapolar para M>512.

### N2 — KT64 somente em shapes específicas de output_a

Candidato já existente da pesquisa: tile de K64, oito dispatches de grupo, contra o caminho atualmente selecionado. M192 hoje usa loop KT128; M384/M448 usam groupz KT128.

| M / referência atual | Referência GPU ms | KT64 GPU ms | Redução GPU | Faixa | Redução wall |
|---|---:|---:|---:|---:|---:|
| 192 / loop | 4.250997 | 3.454564 | 18.76% | 18.74–18.86% | 19.49% |
| 384 / groupz | 7.150506 | 6.915540 | 3.58% | 2.74–3.83% | 4.46% |
| 448 / groupz | 8.234045 | 8.002966 | 2.64% | 2.59–3.33% | 3.22% |

KT64 em M192 supera também a proposta groupz KT128 em cerca de 5% no tempo de kernel; é outra decisão de geometria e exige wrapper completo próprio. Não substituir KT128 globalmente: KT64 regride 16,05% em M256, 11,86% em M272, 1,59% em M320 e 3,88% em M512 contra a referência atual. Não assumir que o resto M%64 explica sozinho o cruzamento.

### N3 — expandir RR4/TR12 para K-slice M33; M65 é secundário

Peso completo 6144→2560, janela3072; três processos por caso. A segunda fixture usa stride cheio6144 e k_off3072: não é a segunda janela compacta. Essa distinção deve ser mantida na futura qualificação.

| M / fixture | RR3/TR16 GPU ms | RR4/TR12 GPU ms | Redução GPU | Faixa | Redução wall |
|---|---:|---:|---:|---:|---:|
| 33 / compacta, k_off0 | 0.519267 | 0.475824 | 8.24% | 8.06–8.55% | 7.50% |
| 33 / stride6144, k_off3072 | 0.514978 | 0.477788 | 7.25% | 7.01–7.47% | 6.63% |
| 65 / compacta, k_off0 | 0.917263 | 0.901513 | 1.72% | 1.59–1.85% | 1.43% |
| 65 / stride6144, k_off3072 | 0.915900 | 0.901272 | 1.66% | 1.31–1.82% | 2.00% |

M33 é o primeiro alvo; o ganho absoluto é de aproximadamente 0,04 ms por matvec. M65 economiza aproximadamente 0,015 ms e requer ocorrência suficiente para justificar prioridade. Saídas completas, padding e finitude passaram. Antes de ampliar o seletor compacto, ainda medir k_off3072 com x_stride3072 e x_elem_off0 nos novos M, além de wrapper/TP/trajetória. O controle OFF por RR3/TR16 não restaura o antigo escalar de M17; naquele tamanho é necessário desativar a admissão token-tiled como faz o wrapper existente.

Negativos: em M48/80/96/112/127 RR4/TR12 perdeu aproximadamente 1,3%/3,1%/1,7%/4,2%/2,8% contra RR3/TR16 na varredura. Não há regra “toda cauda usa 4×12”.

### N4 — down lazy em M64 depende das rotas; não baixar o corte global

Baseline atual em M64 é pair lazy + down hoisted; candidato acrescenta down lazy. Mesmo shader down de produção, três processos:

| Rotas M64 | Baseline GPU ms | lazy_both GPU ms | Redução GPU | Faixa | Redução wall |
|---|---:|---:|---:|---:|---:|
| uniform | 17.250015 | 16.501233 | 4.36% | 4.34–4.40% | 3.82% |
| skew | 13.492516 | 13.014448 | 3.54% | 3.53–3.60% | 3.17% |
| mixed | 13.888348 | 13.923495 | -0.25% | -0.37–-0.21% | -0.34% |

Uniforme e skew destas fixtures são todos locais; mixed tem metade das rotas remotas. O último é o controle que impede simplesmente promover down desde M64. No alvo TP 50/50, medir histogramas reais de entradas locais/ocupação T4 antes de criar um seletor. Preferir metadata já conhecida no remap host; um readback GPU adicional pode apagar o ganho. Não ajustar propriedade de experts ou split com o 8500G temporário.

### Negativos e hipóteses sem prioridade demonstrada

Fusão lazy pair→SwiGLU→down: redução GPU mediana 0,31% em M83 e 0,49% em M128 misto, mas wall mediano regrediu 0,15% e 0,70%. Não recomendar integração com esta evidência. Grid exato/dispatch indireto continua sem medição de preparação/sincronização completa sobre o caminho lazy atual. Gather/scan/tile-build/merge merecem perfil antes de uma nova alteração; esta bancada não os cronometra. Atenção esparsa, D3 INT8 e Q4/F16 não foram reabertos sem evidência nova.

## 5. Ordem recomendada e critérios de promoção futuros

1. Fechar R01/R02/R03: executáveis alinhados nos dois nós, gate estrito de comprimento/finitude e envelope de memória controlado. São pré-condições da próxima campanha, não supostos ganhos de shader.
2. Levantar frequência das shapes em pesos/prompt reais, preservando o split50 e sem usar tracing como braço de performance.
3. N1: wrapper completo groupz em M96/144/192/240; manter o controle M128. N3 M33 pode ser executado em seguida por ter escopo pequeno e contrato F32 preservado.
4. N2 KT64 em M192/384/448, separado de N1 para atribuição. N4 somente com histograma que demonstre oportunidade sem novo stall host/GPU.
5. Candidato que funcionar, passar o contrato e for mais rápido deve ser automático apenas nas shapes comprovadas; descartar o que não passar. E2E alternado ≥4+4 e amostras com eventos de kernel excluídas explicitamente. Números do par 8700G/8500G continuam parciais; qualificação final em 8700G/8700G.

## 6. Evidências e conclusão de sessão

[Resultados CSV](artifacts/shader-followup-readonly-20261011/results.csv), [comparações contra produção](artifacts/shader-followup-readonly-20261011/comparisons.csv), [amostras](artifacts/shader-followup-readonly-20261011/samples.json), [paridade](artifacts/shader-followup-readonly-20261011/parity.json), [README](artifacts/shader-followup-readonly-20261011/README.md). A reprodução usa os mesmos executáveis de bancada existentes e as três filas documentadas, sem rebuild de produção.

Veredito: S01/S02/S03 presentes e corretos nas formas cobertas; ativação padrão do worker e encerramento completo dos gates permanecem pendentes. O novo audit identifica defeitos de gate/observabilidade e próximos candidatos mensuráveis, sem corrigi-los porque o pedido atual é readonly. Pi-resume final confirmou nenhum processo ds4, GTT 0,20 GiB, MemAvailable 88,7 GiB, Xorg vivo e contador de submissão 7. Estado final e preservação estão documentados nos artefatos e no novo handoff. Nenhuma alteração de produção ou commit.
