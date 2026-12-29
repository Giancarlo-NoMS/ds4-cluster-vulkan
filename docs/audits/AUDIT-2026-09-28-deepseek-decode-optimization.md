# Auditoria do decode M=1 — DeepSeek V4 no ds4

Data: 2026-09-28  
Escopo: caminho de geração M=1 no Vulkan, TP-EP atual, plano anterior ao DSpark.  
Status: auditoria read-only; nenhum código foi alterado nem benchmark novo foi executado nesta etapa.

## Conclusão executiva

Priorizar RMSNorm/HC, dense Q8, submissões dos gates TP e atenção M=1. Essas frentes tendem a continuar úteis na migração de IQ2 para Q4. O MoE merece uma campanha direcionada desde o início a Q4_K × Q8_K; uma campanha ampla focada em IQ2 tem retorno de portabilidade menor.

O decode TP-EP atual mede aproximadamente 10,6–10,8 tok/s, ou 91–94 ms/token no regime curto. O líder soma cerca de 77,3 ms/token de kernels GPU; a comunicação exposta é perto de 2 ms/token. O resultado anterior de 10,9 ms/token entre soma de kernels e chegada do produtor aponta para bolhas nos intervalos entre os 86 gates, mas não mede 10,9 ms inteiramente removíveis. Decode não é limitado pela rede.

Classificações de portabilidade usadas neste documento:

- **COMMON-Q2-Q4** — a otimização sobrevive conceitualmente e com o mesmo tipo de implementação nas duas quantizações.
- **Q4-REIMPLEMENTATION** — o conceito é portátil, mas o decoder/kernel que lê os weights precisa ser refeito para Q4.
- **Q2-SPECIFIC** — depende essencialmente do formato Q2/IQ2.
- **UNCERTAIN** — faltam medições ou o benefício/risco ainda depende de validação.

Os tempos removíveis e ganhos E2E abaixo são estimativas de planejamento. São tetos locais, não promessas de ganho integral no wall: gates, sobreposição e trabalho replicado podem reduzir o impacto.

## Estado e alvo

| Item | Estado atual | Próximo alvo |
|---|---|---|
| Hardware | líder 8700G/96 GB; worker 8700G/48 GB | 96 GB + 96 GB |
| GPU | Radeon 780M, GFX1103, Vulkan | mesmo hardware |
| Distribuição | TP-EP 65/35 por limite de memória do worker | perto de 50/50, sujeito a rebaseline de memória |
| Modelo | DeepSeek V4 Flash Q2 do antirez | DeepSeek V4 Flash 0731 Q4 do antirez |
| Decode TP-EP | cerca de 10,6–10,8 tok/s | melhorar ordinary decode C1 antes do DSpark |

O baseline de desempenho vem da auditoria TP/EP de 2026-09-28 e dos perfis citados nela. O perfil curto é do estado Q2 atual; não é um benchmark do modelo Q4. O aumento de memória do worker deve permitir testar split mais equilibrado, mas o custo e a margem de memória do novo modelo precisam ser medidos novamente.

## Reconstrução do decode M=1

O modelo tem 43 layers, embedding 4096, 64 heads de 512, rank LoRA 1024, oito grupos de output, 256 experts com top-6, um expert shared, largura expert 2048 e vocabulário 129280. No TP, ambos os ranks avançam no mesmo grafo e trocam parciais em lockstep.

Em cada layer do decode:

1. HC pre, norm e projeções `q_a`, KV, compressor e indexer rodam replicados.
2. `q_b` e a atenção são divididos por heads; cada rank mantém K/V completos. `output_a` é dividido por grupos e `output_b` consome a janela K local.
3. Um gate ATTN troca uma linha de 16 KiB.
4. Norm FFN e router rodam replicados. Shared gate/up/SwiGLU é dividido por lanes; shared down é K-split. MoE routed é dividido por ownership dos experts.
5. `sum6` combina contribuições shared/routed e um gate FFN troca outra linha de 16 KiB. HC FFN consome os parciais.

Depois das 43 layers, o output head é dividido por vocabulário; o worker faz readback de aproximadamente 258 KiB e envia ao líder para sampling.

Resultado: 86 gates de linha por token (43 × 2), cerca de 1534 dispatches por rank e aproximadamente 87 `vkQueueSubmit` por token. Esses números distinguem o volume de trabalho GPU do custo de coordenação.

### Perfil medido do líder

| Componente | ms/token | Chamadas aproximadas | Observação |
|---|---:|---:|---|
| RMSNorm | 12,7 | agregado do perfil | replicado |
| matvec Q8_0 | 11,9 | 130 | `q_a`, KV e outras projeções |
| matvec F16/HC | 10,8 | 254 | mistura HC, compressor, indexer e router |
| routed MoE pair | 9,9 | 43 | ownership de experts |
| shared down K-split | 8,9 | 86 | includes k-slice dense Q8 work |
| output_a groups | 6,7 | 43 | quatro grupos locais por rank |
| sum6 | 5,6 | 43 | redução shared/routed |
| flash attention split + reduce | 5,7 | 43 | perfil curto |
| shared gate/up/SwiGLU | 3,4 | — | lane split |
| outros | 1,6 | — | — |
| **Soma de kernels** | **77,3** | — | aproximação de timestamps |

O perfil de Q8_0 separa aproximadamente 11,77 ms de matvec Q8_0, 8,95 ms de shared-down k-slice e 6,76 ms de output groups: cerca de 27,5 ms/token de Q8 denso no líder. As contagens e agregações variam por bucket do profiler; não somar buckets que possam se sobrepor.

Em contexto 4096, a auditoria TP mediu 82,2 ms/token de GPU no líder e 13,2 ms de atenção, com wall de cerca de 100 ms/token. O row gate do líder sobe para aproximadamente 3,2 ms/token.

## 1. Submissão e scheduling dos gates

O trace mede no líder aproximadamente 87,4 ms entre marcadores de chegada do produtor e 77,3 ms na soma das folhas de GPU. A diferença aproximada de 10,9 ms/token é compatível com bolhas de GPU entre batches/command buffers, submissões, sinais e dependências. O exchange exposto do líder é aproximadamente 1,96 ms/token; 17 µs/gate de RDMA é apenas uma parte dele. O worker gasta perto de 12,3 ms/token esperando skew do líder. Portanto, não atribuir os 10,9 ms à rede.

Cada gate encerra e submete o command buffer atual. Um timeline semaphore marca a chegada GPU; uma service thread espera por esse valor, faz a troca e sinaliza o valor que libera o próximo submit. O tamanho dos grupos está em 1 por gate. A dependência entre produtor e consumidor é real: reunir trabalho através do gate exige preservar o ponto em que o dado fica pronto no peer.

O uso de timeline não elimina a dependência producer/consumer. Reduzir submits pode ajudar se eliminar gaps de execução/submission e preservar a ordem do sinal. Gravar comandos antecipadamente já ocorre parcialmente; no TP, flushes em slabs foram deliberadamente restringidos devido ao escalonamento dos valores timeline e à vida útil dos slots. Command-buffer organization, batching de dispatches e maior continuação GPU são hipóteses razoáveis, mas mudança de protocolo/timeline tem risco alto de deadlock, stale merge ou colisão de valores. Grupos de tamanho 1 evitam bugs históricos de acumular gates.

`DS4_VK_DECODE_GRAPHS` existe, mas fica desligado por padrão. O histórico de replay adicionou submits e regrediu em outro alvo; não é uma otimização pronta para DeepSeek TP. O residual de 10,9 ms é o teto inicial para instrumentar, não um ganho já disponível. Faixa de ganho planejável: 2–5 ms/token se os gaps se mostrarem removíveis, confiança média-baixa.

Classificação: **COMMON-Q2-Q4**. O scheduling não depende do decoder dos experts. Fazer primeiro um perfil com timestamps por submissão/gate e análise de gaps antes de reorganizar a execução.

## 2. Compute replicado e dense

### RMSNorm

O shader atual usa uma wave de 32 lanes por linha, uma redução de quadrados e nova leitura para escala. Há antecedente útil no Qwen: para linha de 2560, uma geometria de 256 lanes reduziu a mediana isolada de 36,55 µs para 6,25 µs e melhorou o modelo em cerca de 4,3 ms/token. Esse fator não deve ser aplicado diretamente ao DeepSeek: o HC tem forma diferente, o perfil DeepSeek agrega 131 chamadas de RMSNorm e o breakdown exato por forma não foi confirmado.

Hipótese de campanha: testar redução larga/por linha em formas HC/norm relevantes, medir latência e ocupação em GFX1103, e incluir F16/HC matvecs M=1 como alvos de geometria locais. Não importar geometria gfx1151. A mudança de ordem da redução pode mexer em últimos bits; comparar logits e trajetória.

Classificação: **COMMON-Q2-Q4**. Prioridade alta, porque não depende dos weights de experts.

### Dense Q8 e F16/HC

O dense Q8 do líder custa cerca de 27,5 ms/token nos buckets acima. Estimativa de teto técnico removível: 4–6 ms/token; ganho provável E2E mais conservador: 1,5–3,5 ms/token. Os bytes lógicos aproximados de Q8 lidos pelo líder são 3,06 GB/token (cerca de 111 GB/s se divididos pelo tempo medido); são bytes do modelo, não uma medida de DRAM. Isso sugere investigar geometry/loads e reutilização antes de supor que existe muito compute aritmético para cortar.

O perfil F16/HC custa 10,8 ms/token em 254 chamadas heterogêneas. O perfil não permite atribuir todo o custo ao HC. Um teto inicial de 3–5 ms para as partes candidatas e ganho E2E provável de 1–3 ms exige quebrar o bucket por forma antes de escolher kernel. Os resultados Qwen de F16 token tiling dependiam de M grande e não provam benefício para M=1.

Classificação: dense Q8 e F16/HC **COMMON-Q2-Q4**. Manter a ordem de acumulação quando possível; caso a geometria altere a redução, quantificar risco numérico.

### q_a, KV, compressor/indexer e router

São computados nos dois ranks, mas a maioria é parte do estado necessário localmente ao próximo estágio. Criar gates extras de ativações pequenas pode custar mais do que economiza: a troca ATTN já é uma linha de 16 KiB e cada gate tem overhead de coordenação. Priorizar redução do custo local antes de particionar estes cálculos. Compressor/store é aproximadamente O(1) por token novo; o indexer score/top-k cresce com contexto. O router do perfil é pequeno frente aos matvecs, estimado abaixo de 1 ms/token; fica fora das primeiras campanhas salvo evidência diferente após o novo profile split.

Classificação de kernels dense/indexer/router: **COMMON-Q2-Q4**. Particionamento através de novos gates: **UNCERTAIN** e de prioridade menor.

## 3. MoE M=1

Avaliar routed e shared como um conjunto. Os buckets maiores são routed pair (~9,9 ms), shared-down k-slice (~8,9 ms) e sum6 (~5,6 ms); não são uma decomposição perfeitamente aditiva em todas as rotas do profiler. Gate/up + SwiGLU já têm caminhos fusionados e `sum6` já acumula contribuições. Fusão adicional shared/routed pode piorar occupancy e tráfego; o handoff Qwen mediu shared fusion mais lenta, e isso é evidência contra uma tentativa genérica sem microbench do shape DeepSeek.

No decode M=1 atual, o seletor do caminho Q8_K de MoE requer `n_tokens >= 2`; o perfil de M=1 usa caminho FP32. Portanto, Q8_K activation reuse/quantização do caminho MoE ainda pode ser uma oportunidade local no decode, diferente do prefill, em que `x` é quantizado uma vez e o caminho Q8_K está integrado. Uma campanha deve verificar custo de conversão, contrato numérico e se a quantização pode alimentar gate/up e down sem materialização/dispatch extra que supere a economia.

O runtime DeepSeek roteado Vulkan atual valida IQ2_XXS gate/up e Q2_K down. Embora existam kernels genéricos Q4_K no backend, a integração MoE M=1 não os seleciona e rejeita os tipos Q4. Assim, o trabalho de Q4 precisa de decoder e integração próprios. Packed integer dot, reuse de ativação e geometria Wave32 são conceitos portáveis, mas decoder de weights não é. Recursos específicos de VGPR/LDS/occupancy precisam ser medidos em GFX1103; não assumir recursos ou geometria de gfx1151.

Experiência Qwen M=1 alerta contra grandes campanhas IQ2: multi-wave IQ2 rows8/rows16 deu somente 1,006×/1,022× e fusão gate/up foi mais lenta (20,76 vs 15,85 ms). Não é benchmark de DeepSeek nem de Q4, mas reduz a prioridade de repetir a mesma hipótese sem mecanismo novo.

Classificação:

- reuse de ativação/ideia Q8_K: **COMMON-Q2-Q4**;
- roteamento/packed dot no Q4_K × Q8_K: **Q4-REIMPLEMENTATION**;
- otimização focada no decoder IQ2: **Q2-SPECIFIC**;
- ganho de occupancy/dispatch em M=1 sem dados de ISA: **UNCERTAIN**.

Estimativa agrupada para routed/shared: teto técnico local de 4–7 ms/token; ganho E2E provável 2–4 ms/token se decoder, conversão e dispatch não anularem o benefício. Risco numérico alto para mudança de quantização ou ordem da soma; risco de estabilidade médio.

## 4. Atenção e long-context decode

O perfil curto atribui cerca de 5,7 ms/token à atenção. Em contexto 4096, o bucket de atenção chega a 13,2 ms e o indexer a aproximadamente 1,45 ms no trace TP. O compressor e o armazenamento da linha KV corrente ficam aproximadamente constantes por token; varrem o passado a atenção e o indexer.

O DeepSeek alterna razões de compressão 4 e 128 (além das primeiras layers sem compressão), usa janela raw de 128 e ativa atenção indexada acima do limiar de cerca de 1024 compressed keys, selecionando até 512 posições. Consequências qualitativas aproximadas:

| Contexto | Compressão 4 | Compressão 128 | Tendência |
|---:|---:|---:|---|
| ~2K | ~512 chaves | ~16 | abaixo do limiar de indexação; atenção percorre sequência comprimida |
| 8K | ~2K | ~64 | indexer começa a selecionar; scoring/top-k cresce com contexto |
| 32K | ~8K | ~256 | atenção selecionada limitada a ~512; indexer ainda percorre prefixo maior |
| 64K+ | ~16K+ | ~512+ | indexer/compressor de seleção e atenção passam a ser fração maior; top-k limita leitura final |

Em contexto longo, a atenção indexed e o custo do indexer podem dominar o caminho de attention-side. A contagem efetiva depende da posição, máscara e layer; a tabela é uma estimativa de forma, não um perfil completo em cada contexto. A trajetória/top-k e o limiar são semanticamente sensíveis: não mudar threshold ou seleção sem comparação de logits/frontier/greedy. Ganho possível em short decode: remover tecnicamente 2–4 ms, provavelmente 1–2,5 ms E2E; em longo contexto o teto pode ser maior, mas não medido por completo aqui.

Classificação: **COMMON-Q2-Q4**, pois a atenção/indexer não depende do tipo dos experts. A implementação deve seguir os shapes e limites de GFX1103 medidos localmente.

## 5. Gufo e batching entre requests

Gufo (`gufo-org/gufo`) serve como referência arquitetural, não como baseline de performance para GFX1103. O código consultado é ROCm/HIP e o alvo citado é gfx1151; geometria de waves, LDS e recursos não devem ser copiados cegamente para 780M/GFX1103/Vulkan.

Ideias observadas em Gufo relevantes ao ds4:

- batches físicos de sessões C=2..8 com projeções dense compartilhadas entre tokens;
- estado/KV privado por sessão, com armazenamento de compressor/indexer dimensionado ao uso;
- scheduler de geração contínua e buckets de tamanho de batch;
- expert assignments agrupados por expert no caminho batched;
- variantes de projeção com ativações pré-quantizadas e reuse de weights por batch.

ds4 já tem APIs/scheduler de sessões e cache/state persistente. Porém, no Vulkan, o caminho atual `eval_batch` para múltiplas sessões executa grafos M=1 em série; não há equivalente a um tensor físico [C] compartilhando projeções por layer como em Gufo. Portanto, há oportunidade arquitetural para transformar vários M=1 em M>1 e amortizar leitura de dense weights e gates. Não há persistência mágica que remova a dependência producer/consumer do TP.

Continuous batching é uma campanha separada e não melhora a latência C1 por si. Modelo ilustrativo, não medição: se 50–70% do tempo for amortizável pelo compartilhamento, o limite ideal de speedup agregado seria C2 ~1,3–1,5×, C4 ~1,6–2,1× e C8 ~1,8–2,6×. Hipóteses sobreposição de tokens, scheduling, roteamento e capacidade de batch; os experts escolhidos podem diferir, reduzindo reuse. Não apresentar throughput C8 como ganho C1.

Classificação: scheduler/estado e batching dense conceitual **COMMON-Q2-Q4**; expert batching com pesos Q4 requer **Q4-REIMPLEMENTATION**; ganhos do C2/C4/C8 **UNCERTAIN** até benchmark de serviço. Benefício C1 previsto: nenhum.

## 6. Ranking de oportunidades

Ganho E2E provável é expresso como redução aproximada de latência de um token C1 do estado TP-EP de ~91–94 ms, salvo onde indicado. “Teto removível” é um limite técnico local aproximado; não deve ser somado entre linhas porque buckets e etapas podem se sobrepor.

| Ordem | Alvo | ms/token atuais | Teto removível estimado | Ganho E2E provável | Complexidade | Risco numérico | Risco de estabilidade | Portabilidade Q4 | Confiança |
|---:|---|---:|---:|---:|---|---|---|---|---|
| 1 | RMSNorm e geometria HC/norm | 12,7 RMS; F16/HC 10,8 agregado separado | RMS 9–11; F16/HC 3–5 | RMS 6–9 ms; F16/HC 1–3 ms | Média | Baixo–médio, depende da ordem de redução | Baixo–médio | COMMON-Q2-Q4 | Alta para testar; média para ganho |
| 2 | Dense Q8 M=1: q8_0, groups, k-slice | ~27,5 agregado nos buckets Q8 | 4–6 | 1,5–3,5 ms | Média | Baixo se preservar acumulação | Baixo–médio | COMMON-Q2-Q4 | Média |
| 3 | Bolhas entre gates / submits TP | gap ~10,9; gate exposto ~2,0 | no máximo ~10–11, não comprovado | 2–5 ms | Alta | Baixo se a aritmética ficar igual | Alto | COMMON-Q2-Q4 | Média-baixa |
| 4 | Attention M=1 e indexer | 5,7 curto; 13,2 em ctx 4096 | 2–4 curto; mais em contexto longo, sem teto medido | 1–2,5 ms curto; longo incerto | Alta | Médio–alto por seleção/softmax | Médio | COMMON-Q2-Q4 | Média para alvo; baixa para ganho longo |
| 5 | Routed + shared MoE M=1 | pair 9,9; shared-down 8,9; sum6 5,6 | 4–7 | 2–4 ms | Alta | Alto se alterar quantização/redução | Médio | Q4-REIMPLEMENTATION; reuse de ativação comum | Média-baixa |
| — | F16/HC isolado, após separar o bucket | 10,8 misto | 3–5 | 1–3 ms | Média | Médio | Baixo–médio | COMMON-Q2-Q4 | Média-baixa |
| — | Router/auxiliar | pequeno, <1 estimado | <1 | <0,5 ms | Baixa–média | Baixo | Baixo | COMMON-Q2-Q4 | Média; baixa prioridade |
| — | Continuous batching C>1 | não medido | depende da fração amortizável | C1: ~0; agregado especulativo C2 1,3–1,5×, C4 1,6–2,1×, C8 1,8–2,6× | Muito alta | Médio | Alto | COMMON-Q2-Q4, MoE Q4 reimplementa | Baixa |
| — | Multi-wave/decoder IQ2 dedicado | MoE incluído acima | dependente de IQ2 | sem ganho comparável demonstrado | Média | Médio | Baixo–médio | Q2-SPECIFIC | Baixa; não priorizar |

O teste depois da troca do worker para 96 GB deve rebaselinar 50/50 e 60/40 com footprint do Q4 e distribuição real de experts. O balanceamento pode reduzir o trabalho crítico local do líder sem novo kernel, mas não há medição 50/50 no hardware futuro; por isso não é contado como ganho já disponível nem como uma das cinco campanhas de kernel.

## As cinco campanhas para começar, em ordem

1. **RMSNorm + geometria HC/F16 M=1.** Separar primeiro os shapes no profiler; testar redução larga e kernels curtos no próprio GFX1103. Medir logits e trajetória por qualquer mudança na ordem de soma. É a melhor combinação de custo atual, portabilidade e risco manejável.
2. **Dense Q8 M=1.** Tratar matvec Q8_0, output groups e k-slice como variantes relacionadas, mantendo resultados por forma. Buscar redução de trabalho local e melhorar loads/reuse; comparar timestamps E2E para não confundir bandwidth lógico com DRAM.
3. **Instrumentar e reduzir as bolhas TP entre gates.** Primeiro decompor os ~10,9 ms por janela de GPU, host submit, espera de timeline e sinal do service thread; só então testar organização de command buffers/continuação. Preservar causalidade e protocolo do gate.
4. **Attention/indexer M=1 por faixa de contexto.** Perfilar ~2K, 8K, 32K e 64K+ separando scoring/top-k da leitura attention. Validar máscaras, ordenação e logits; evitar afinar threshold sem corpus.
5. **MoE decode portável: contrato Q8_K de ativação com decoder Q4_K novo.** Começar pela quantização/reuse de ativação e materialização no M=1; desenhar o decoder Q4_K desde o primeiro protótipo. Só abrir otimização IQ2 se a medição apontar um ganho que sobreviva à migração.

Continuous batching segue como campanha arquitetural distinta depois da primeira rodada de C1. Reportar latência C1 e throughput agregado de C2/C4/C8 em colunas separadas.

## Proveniência e limites

Autoridades locais consultadas:

- `docs/audits/AUDIT-2026-09-28-deepseek-tp-ep-performance.md` — dataflow TP/EP, perfil e interpretação de gates.
- `docs/audits/AUDIT-2026-09-28-deepseek-tp-p01-p02-implementation.md` — estado após as promoções P0 do TP/prefill; decode continua perto de 10,6 tok/s.
- Handoffs DeepSeek prefill/CoopMat e Q8_K: `HANDOFF-2026-09-21-deepseek-q8k-experts.md`, `HANDOFF-2026-09-22-deepseek-prefill-coopmat-dense.md`, `HANDOFF-2026-09-23-deepseek-prefill-coopmat-attn.md`.
- Handoffs Qwen de referência M=1: `HANDOFF-2026-09-09-qwen-decode-baseline-and-first-target.md`, `HANDOFF-2026-09-09-qwen-decode-moe-fusion-ceilings.md`, `HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md`, além dos handoffs Qwen sobre reuse/tiling/profiling.
- Fonte Vulkan sobre timeline semaphore: [Khronos Vulkan Samples — Timeline Semaphore](https://docs.vulkan.org/samples/latest/samples/extensions/timeline_semaphore/README.html).
- Gufo, código fixado em `eb915840ffb62a8ec4b5c1adb41b04b5c1c75892`: [benchmark DeepSeek V4 Flash](https://github.com/gufo-org/gufo/blob/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892/docs/models/deepseek-v4-flash/BENCHMARKS.md), [runtime graph batch](https://github.com/gufo-org/gufo/blob/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892/src/models/deepseek_v4_flash/runtime/rocm_graph.cpp), [scheduler](https://github.com/gufo-org/gufo/blob/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892/src/cli/serve/text_generation_scheduler.cpp), [qualidade/limites](https://github.com/gufo-org/gufo/blob/eb915840ffb62a8ec4b5c1adb41b04b5c1c75892/docs/models/deepseek-v4-flash/QUALITY.md).
- [README do modelo DeepSeek V4 antirez](https://huggingface.co/antirez/deepseek-v4-gguf/blob/main/README.md) para os nomes e formatos das variantes Q2/Q4.

Gufo é uma referência de arquitetura ROCm/HIP para gfx1151. Seus números de C1 não são comparáveis diretamente a este Vulkan/GFX1103, e throughput agregado C>1 não deve ser citado como latência C1. As estimativas desta auditoria não substituem ABBA, validação numérica, determinismo e medição E2E no modelo Q4 quando disponível.
