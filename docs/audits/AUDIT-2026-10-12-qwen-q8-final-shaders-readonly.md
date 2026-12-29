# Qwen Q8_0 final — auditoria readonly dos shaders recentes — 2026-10-12

**Resultado:** o caminho recente T4 lazy e o K-slice RR4/TR12 correspondem ao
Q8_0 final nas formas auditadas e passaram as paridades existentes. Encontrei
três problemas de robustez/gestão de memória que os testes normais não cobrem.
O próximo alvo de desempenho mais forte é **T8 lazy**: protótipo da cadeia
completa, bit-exato nesta bancada, com ganho wall mediano de **9,70% em M64,
14,55% em M65 e 12,81% em M128** sobre o T4 atual nas rotas TP reais. Isso é
ganho do wrapper de MoE; não é novo ganho E2E nem promoção de produção.

Nenhum fonte, shader, header, objeto ou executável do DS4 foi alterado.
**1.270 hashes de produção permaneceram iguais.** Protótipos, executáveis de
bancada, caches e documentos ficaram em
[qwen-q8-final-readonly-20261012](artifacts/qwen-q8-final-readonly-20261012/).
Não houve make, novo run do modelo GGUF, escrita no worker ou commit.

## 1. Escopo, suporte ao formato e ambiente

Referências: [fechamento T4 lazy](AUDIT-2026-10-12-fechamento-seletores-qwen-t4-lazy.md),
[execução dos seletores](AUDIT-2026-10-11-execucao-revisao-seletores.md) e
[revisão anterior](AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md).

O inventário dos **seis shards GGUF** locais, incluindo o primeiro shard sem
tensores, encontrou 1.224 tensores: **811 Q8_0, 389 F32 e 24 BF16**. O nome
Q8_0 do modelo não significa que todos os tensores tenham esse tipo.

| Família real | Quant e dimensões encontradas | Compatibilidade do caminho recente |
|---|---|---|
| Gate/up routed | 48 gate + 48 up Q8_0, `[2560,640,512]` | T4 lazy lê escala F16 + 32 pesos int8 por bloco de 34 bytes e usa ativação F32 direta. |
| Down routed | 48 Q8_0, `[640,2560,512]` | Mesmo layout, entrada F32 por token/slot; não há quantização intermediária herdada do IQ2/IQ4. |
| Router | 48 matrizes F32 `[2560,512]` | Seleção/remap e pesos de rota seguem separados da quantização dos experts. |
| QSA output | 12 Q8_0, `[6144,2560]` | K-slice lê a janela3072 dentro da linha completa6144; offsets0/3072 e stride compacto3072. |
| GDN output | 36 Q8_0, `[6144,2560]` | Não confundir suas chamadas com o seletor especial de caudas QSA. |
| `output_a` groupz/KT64 | Geometria recente groups8/4096→1024 | A especialização auditada anteriormente pertence a outra geometria; não constitui prova do output QSA final6144→2560. |

No host, `qwen_vulkan_moe_batch` reconhece o trio Q8_0/Q8_0/Q8_0 e chama o
bridge ownership-aware também em **single-node**. Com EP50/50 são 256 experts
por rank; sem TP são512. O T4 não está limitado ao caso distribuído, embora
os números E2E anteriores fossem do par assimétrico.

As oito combinações SPIR-V/header verificadas coincidem byte a byte. No
SPIR-V lazy, `ArrayStride=34`, a escala tem `Aligned 2` e os pesos `Aligned 1`;
não há evidência de um load F16 indevidamente alinhado em16 nesta versão.
As pipelines solicitam Wave32 no 8700G. Os shapes finais são múltiplos de32,
atendendo também à geometria RROWS2 e às janelas Q8. Os protótipos novos
passaram `spirv-val --target-env vulkan1.3`.

Ambiente novo: líder 8700G/780M, Mesa26.2.3, kernel7.2.7, **headless após
reboot**. Worker consultado somente via SSH root: continua8500G/740M, com
hash alinhado ao líder `2bcdedde…`. Todo benchmark foi local no8700G; não
calibrei geometrias/split pelo8500G. A meta continua8700G/8700G e split50/50.

## 2. Achados de correção e robustez

### Q01 — P1: remoto com peso zero ainda pode contaminar o merge

O gather T4 descarta IDs sentinela; pair/down não escrevem os respectivos
slots remotos. Porém `vk_hc_weighted_sum.comp` sempre lê o partial e faz
`acc += partial * weight`, incluindo peso0. O wrapper não estabelece uma
inicialização de todos os partials remotos em cada chamada. Assim, peso0 não
é uma proteção contra NaN/Inf antigo no scratch.

**Reprodução segura:** com pesos Q8 e ativações locais finitos, substituí
somente os partials dos slots remotos por um valor finito antigo ou NaN,
depois executei a cadeia de SPIR-V de produção. O lixo finito manteve o
resultado exato. NaN nos slots remotos contaminou **163.840 valores em M64**
e **327.680 em M128** nos casos representativos. É um teste de pré-condição
do scratch; não observei essa divergência em uma nova inferência GGUF.

O protótipo de merge que ignora pesos zero recuperou saída finita e bit-exata
em todos os probes correspondentes. Seu ganho de tempo na cadeia inteira
ficou próximo do ruído: a prioridade é **correção de robustez**.

Recomendação: merge específico do routed-Qwen que omita sentinelas remotos,
ou zeragem explícita desses partials. Preferir máscara de propriedade/ID para
não mudar inadvertidamente a semântica do HC genérico. Testar NaN/Inf antigo,
primeira chamada, mudança de propriedade, M crescente/decrescente e pesos
zero locais. Preservar a ordem original dos slots e evitar atomics F32 no
merge. Fontes: `ds4_vulkan.c:6360–6550`,
`vulkan/shaders/vk_hc_weighted_sum.comp` e `qwen_full_chain*.c` nos artefatos.

### Q02 — P1: admissão do input K-slice mistura elementos com bytes

Em `ds4_vk_matmul_q8_0_kslice_common`, `ds4_vulkan.c:18542`, a checagem é:

```c
ds4_gpu_tensor_bytes(x) < x_stride * (n_tok - 1u) + x_elem_off + k_cnt
```

O lado direito está em **elementos F32**, mas o esquerdo está em bytes.
Exemplo compacto M65/stride3072: a expressão exige199.680, enquanto o
kernel precisa **798.720 bytes**. A checagem atual aceita um tensor quatro
vezes menor que o necessário. Não submeti um dispatch de leitura fora do
buffer; a testemunha numérica está em `contract-witness.json`.

Os callers finais testados alocam buffers suficientes, então isso não
invalida sua paridade. A API, porém, não rejeita corretamente buffers curtos.
Recomendação: calcular a faixa em uint64 com guards de overflow e multiplicar
por `sizeof(float)`; validar `k_off <= full_in_dim` e
`k_cnt <= full_in_dim-k_off` antes da soma. Conferir casts para uint32 e
alinhamento das views usadas pelos loads vec4. Os callers compactos e de
stride cheio auditados usam3072/6144 e atendem a esse alinhamento.

### Q03 — P2: tile-count antigo perde o owner quando o scratch cresce

No bloco de crescimento T4 (`ds4_vulkan.c:6366–6378`), tile-expert e
tile-entry0 antigos são aposentados, mas o ponteiro
`g_qwen_moe_t4_tile_count` é substituído por uma nova alocação de4 bytes sem
aposentar/liberar o anterior. Isso perde o owner do tensor e mantém recursos
Vulkan antigos até o teardown. Não atribuo a esse achado os faults históricos
de alta memória; o payload solicitado é pequeno.

Recomendação: criar tile-count uma vez, como já faz outra família MoE do
arquivo, ou incluí-lo no mesmo ciclo de aposentadoria. Agrupar os buffers em
um workspace com crescimento transacional e limpeza verificável. A sequência
numérica M64→M83→M64 que passou não testa a contagem de alocações vivas.

### Q04 — P2: documentação/observabilidade requerem precisão

- A interpretação anterior de que `unsetenv(DS4_QWEN_MOE_Q8_T4_R2)` desligava
  R2 estava incorreta: o predicado em `ds4_vulkan.c:6439` tem defaultON.
  `setenv(...,"1")` torna o teste explícito, mas não demonstra que o braço
  antigo era legacy. A paridade166/0 atual permanece válida.
- O comentário do bridge ainda cita down-lazy desdeM83, enquanto o seletor
  efetivo usaM64. O comentário de push-constant tile-build diz28B; seus campos
  ocupam36B no shader e o structC tem40B com padding. Os offsets efetivos são
  compatíveis; o erro é no comentário, não um mismatch demonstrado de ABI.
- O aviso de flag desconhecida `DS4_QWEN_TP_ROUTE_TRACE` e o reporte uma vez
  por modo continuam limitações conhecidas. As rotas usadas aqui foram
  validadas pelos registros efetivos e digests cruzados, não pelo aviso.

## 3. Método e resultados novos

**61/61 labels principais rc0:** 59 casos de bancada e dois wrappers
existentes. Foram **1.022 relatórios de paridade sem diferença, não-finitos
ou corrupção de canários**, e **10.731 amostras de cadeia completa**.
O wrapper Q8 T4 existente passou166/0; o K-slice existente passou as caudas
compactas17/33/65/83 nos dois offsets e os controles de stride/numérico.

Cada mediana interna usa21 amostras, três aquecimentos e ordem giratória.
Casos p50 centrais foram repetidos em três processos. A cadeia medida inclui
gather/scan/scatter, tile-build, pair, SwiGLU, down e weighted merge. GPU é
timestamp Vulkan; wall inclui record/submit/wait e, no candidato host-plan,
count/pack e cópias de metadata. Criação de pipelines e preenchimento dos
pesos ficam fora do timer.

Os IDs de rota são reais, p10/p50/p90 capturados no Qwen Q8 TP50/50. **Pesos
Q8, ativações F32 e pesos de mistura são sintéticos** no formato/dimensões
finais. Não se mediram router/top-k, shared expert, rede, grafo completo ou
novo E2E. O caso512 reutiliza as rotas globais sem remap remoto e é uma bancada
de propriedade completa; não é execução single-node do GGUF de176GiB.

Percentuais abaixo são ganho de velocidade, `100*(T_ref/T_cand - 1)`, e não
redução percentual de tempo. Faixas são min/max observados, sem intervalo de
confiança. Um smoke inicial foi preservado, mas **excluído** das tabelas: ele
lia a rota CPU de um span mapeado. A versão medida lê os IDs CPU de memória
normal, como o remap atual; conta o upload do plano no wall.

### N1 — prioridade principal: T8 lazy para as formas medidas

O protótipo mantém PK8/R2 e altera apenas o número de entradas reutilizando
cada bloco de peso de4 para8, mais o tile-builder correspondente. Não muda
o formato Q8, a ativação F32 nem a ordem de produtos/redução de cada saída.

| Shape TP / seis fixtures | Ganho GPU mediano | Ganho wall mediano | Faixa wall |
|---|---:|---:|---:|
| M64 | 9,90% | **9,70%** | 6,89–16,23% |
| M65 | 16,15% | **14,55%** | 9,68–16,81% |
| M128 | 13,55% | **12,81%** | 10,72–15,90% |

As repetições p50 também ficaram positivas nos três processos:

| Caso | Ganho wall mediano | Faixa wall (3 processos) |
|---|---:|---:|
| M64 / rank0 | 6,89% | 5,38–7,99% |
| M64 / rank1 | 9,96% | 9,03–10,36% |
| M65 / rank0 | 14,42% | 14,02–15,26% |
| M65 / rank1 | 14,68% | 14,49–16,43% |
| M128 / rank0 | 11,11% | 11,09–11,20% |
| M128 / rank1 | 12,65% | 12,24–12,70% |

Com512 experts, os três percentis deram wall mediano+11,44% emM64 e+14,60%
emM128, também positivos. Isso sustenta testar a propriedade completa, sem
prometer o mesmo ganho no modelo single-node.

Em p50/rank0, os tiles caem112→86 emM64 e200→141 emM128; rank1 cai124→92 e
218→150. O preenchimento por tile diminui, mas o menor número de cargas de
pesos prevaleceu nesta bancada. ISA: pair112→128 VGPR, down64→80 VGPR;
ocupação reportada9→8 e16→12 subgroups/SIMD, **sem spills**. A queda de
ocupação não apagou o ganho de reutilização.

Recomendação de integração futura: começar por **M64/M65/M128**, mantendoT4
nos demais M até medi-los. Integrar pair/down/tile-count como uma decisão
conjunta. Validar wrapper de produção e A/B de trajetórias/throughput antes
de promover; se passar contrato e ganho, usar default por shape, conforme o
critério do usuário. Nenhum novo caminho foi ativado nesta auditoria.

### N2 — grade exata: ganho menor, com mecanismo de preparação obrigatório

| Comparação sobre T4 atual / 18 fixtures TP | Wall mediano | Faixa wall |
|---|---:|---:|
| Metadata GPU + grade exata conhecida | +1,81% | +0,73–3,72% |
| Metadata CPU + grade limitada | +0,03% | −1,34–+1,94% |
| Metadata CPU + grade exata | **+1,87%** | +0,36–3,73% |

No M64/p50/rank0, a grade limitada352 cobre somente112 tiles reais. O host
já possui os IDs/remap, então pode publicar o plano e o número exato sem
readback GPU adicional. Count/pack/upload custou aproximadamente8µs nesse
caso; os três dispatches atuais de metadata custaram aproximadamente5,8µs de
GPU por iteração no probe repetido. **Mover apenas a metadata não merece
prioridade de desempenho**; o ganho vem principalmente da grade exata.

Sobre T8, grade exata previamente conhecida ganhou mais **3,29% wall mediano**
em18 observações TP, faixa1,38–7,94%, contraT8 limitado. Esse protótipo ainda
usa metadataGPU e conhece o count pela fixture: falta qualificar o custo do
mecanismo real, como planoCPU T8 ou dispatch indiretoGPU. Não somar os
percentuais das tabelas como uma medição de integração combinada.

Um dispatch indireto exigiria API/argumentos e barreira específica no backend;
não inserir um submit/readback de tile-count para obter a grade. O planoCPU
aproveita uma fronteira já existente e exige uma refatoração menor.

### Controles negativos e limites de prioridade

PK4 permaneceu bit-exato, mas perdeu contraPK8 no wall mediano: **−6,55% no
pair**, −0,92% no down e **−7,42% nos dois**, nas18 fixtures TP. No pair,
80VGPR/12subgroups contra112/9 não bastou: ocupação maior não é critério
suficiente. Não recomendar essa mudança.

O probe M64/p50/rank0 mediu pair≈4,70ms, down≈3,08ms, SwiGLU≈0,042ms e merge
≈0,066ms. São estágios cache-hot submetidos separadamente, não um perfil E2E;
mostram por que fusionar microetapas ou reescrever somente scan tem teto
menor que aumentar a reutilização nos dois matvecs. O merge mascarado é
recomendado porQ01; sua aceleração na cadeia não foi consistente.

Não reabri como vencedores fusão pair→SwiGLU ou novos formatos de ativação:
as medições anteriores tinham ganhos pequenos/negativos no wall, e mudar
F32 direto para ativação quantizada exigiria outro contrato e qualificação.

## 4. Refatorações recomendadas

**Primeira etapa: plano de rota Qwen e workspace com ownership explícito.**
Separar seleção dos experts do executor Q8_F32. Um plano reutilizável deve
carregar M, n_owned, sentinela/remap, offsets, entradas, descritores T4/T8 e
count exato; o workspace deve crescer/aposentar todos os buffers em conjunto.
O TP mantém o top-k/normalização/digest atual e gera metadata durante o remap
CPU já existente. Essa etapa corrigeQ03, sustentaN1/N2 e permite um merge
Qwen com máscara em vez de depender de partials antigos.

`entry_of` e os dois words redundantes de cada entrada não são lidos pelo
consumidor T4 atual; a família IQ2/IQ3 usa estruturas compartilhadas.
Especializar o plano Q8 pode remover trabalho inútil, mas os≈5,8µs medidos de
metadata não sustentam vendê-lo como grande aceleração isolada.

**Segunda etapa, maior e condicional: frontend Q8 residente na GPU.** O final
Q8 chama o host-route bridge inclusive semTP: há um end/readback de logits
F32 M×512, top-k/remap CPU, cinco alocações host e novo begin por camada/chunk.
M64 lê128KiB eM128 lê256KiB de logits por camada, além da sincronização.
Refatorar um frontend GPU comum de router/seleção/metadata pode remover essa
fronteira, sobretudo emsingle-node. Ainda falta um perfil atual que separe
compute, submit/wait e CPU para quantificar seu ganho E2E.

No TP, essa refatoração só deve avançar com IDs, bits dos pesos normalizados,
desempates, digest e ordem de slots comprovados contra a seleçãoCPU nos dois
ranks. A disponibilidade de um routerGPU para outra quant não comprova esse
contrato do Q8 final. Implementar incrementalmente; não juntar mudança de
roteamento, T8 e nova aritmética em um único A/B.

## 5. Próxima execução e critérios

1. CorrigirQ01/Q02/Q03, com probes seguros para buffers curtos antes de
   qualquer dispatch e scratch remoto contaminado, além de contagem de owners
   durante crescimento/shrink/falha de alocação.
2. IntegrarT8 no executor Q8_F32 para as formas medidas; testar tensors
   completos, canários, oráculo, zero experts locais, rotas reais, cache e
   M crescente/decrescente. Reusar os artefatos deste audit como referência.
3. Fazer A/B GGUF Qwen com chunk64/128, caudaM65,32 tokens, seed/rota/digest e
   REPL; throughput pelo menos4+4, gates ativos e hashes alinhados. Os testes
   no par8700G/8500G seriam parciais; repetir no8700G/8700G para os números
   finais. Preservar50/50.
4. Medir o plano exato real sobreT8. Usar planoCPU ou indirectGPU sem nova
   fronteira de readback. Só depois perfilar e decidir o frontendGPU maior.

Candidato funcional, dentro do contrato e mais rápido deve ser default nas
formas comprovadas; descartar o que não atender. Este documento apenas
recomenda, pois a instrução desta sessão é readonly.

## 6. Evidência e estado final

[Medições completas](artifacts/qwen-q8-final-readonly-20261012/measurements.json),
[comparações CSV](artifacts/qwen-q8-final-readonly-20261012/comparisons.csv),
[resumo](artifacts/qwen-q8-final-readonly-20261012/summary.json),
[preservação de produção](artifacts/qwen-q8-final-readonly-20261012/preservation.json),
[inventário GGUF](artifacts/qwen-q8-final-readonly-20261012/gguf-inventory.json),
[ambiente](artifacts/qwen-q8-final-readonly-20261012/environment.json) e
[instruções de reprodução](artifacts/qwen-q8-final-readonly-20261012/README.md).

As filas foram destacadas, sequenciais e protegidas. O guard amostrou picoGTT
≈0,92GiB e mínimo MemAvailable≈86,73GiB. Após reboot, os contadores locais de
command submission/ring timeout/GPU fault estavam0 e permaneceram0; isso não
apaga os incidentes históricos do boot anterior. Não houve novo ensaio de
admissão do modelo sob alta pressão. Nenhuma configuração/produção foi mudada.

Retomada final: nenhum processo `ds4`, GTT local0,08GiB, MemAvailable87,6GiB,
Xorg ausente e contadorCS0. As três filas principais têm22/19/20 labels
concluídos, todos rc0. Estado bruto em
[post-resume](artifacts/qwen-q8-final-readonly-20261012/post-resume.txt).
