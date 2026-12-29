# docs/ — Índice da documentação de desenvolvimento

**Qwen scaling — referência vigente (15/09/2026):**
[EP em dois nós, meta 1,2×–1,5× em prefill e geração](audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md).
Inclui revisão do P3, evidência de falha no GDN experimental, direção de
otimização do EP e critérios para reconsiderar TP-expert.

Documentação do backend Vulkan + TP/RDMA do DS4 (fase 6). Consolidada
aqui em 2026-08-18 (antes ficava espalhada na raiz do projeto). A raiz
do repositório mantém só `README.md` (landing page) e `LICENSE`.

> **Nota do snapshot público:** os artefatos brutos de evidência
> (`docs/**/artifacts/**`: binários, dumps, logs e respostas volumosas) foram
> omitidos desta publicação; os `README.md` de cada diretório de artefatos
> foram preservados como resumo. Logs de runtime fora de `docs/logs/` e pesos
> de modelo também não fazem parte do repositório.

## Estrutura

| Pasta/arquivo | Conteúdo |
|---|---|
| `plan.md` | O **plano mestre** (arquitetura, fases 0-6, memória, RDMA, riscos). Comece aqui. |
| `plan_ot.md` | Planejamento OT (otimização posterior à paridade). |
| `AGENT.md` | Diretivas do agente (regras de código, "no C++", etc.). |
| `CONTRIBUTING.md` | Como o projeto é QA'd (paridade, gates). |
| `QA_BEFORE_RELEASES.md` | Checklist/matriz de QA antes de releases. |
| `STRIXHALO.md` | Parâmetros de boot/kernel da box (GTT, hugepages). |
| `MODEL_CARD.md` | Card do modelo DS4 Flash. |
| `audits/` | **Auditorias** por sessão (bug, decisões, medições). A linha do tempo inclui o audit Qwen4Exp de prefill e otimizações Vulkan, além dos audits de infraestrutura e paridade. |
| `audits/AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md` | **Status atual Qwen4Exp Vulkan:** Fases A/B/C1/C2, D1 e D4 seletor opt-in operacionalmente validados; QSA packed BF16 foi integrado e o default vigente é K/V BF16 + índice F32, com F32 e BF16 completo como alternativas explícitas; F16/híbrido continuam experimentais. D3 está funcionalmente verde em chunk32/chunk128 e geração longa, ainda opt-in; TP-EP permanece pendente por integração. ASAN funcional passou 11/11, mas o gate nativo é bloqueado por leak externo reproduzível do RADV. |
| `audits/AUDIT-2026-08-26-vulkan-push-constant-zero.md` | **Troubleshooting Vulkan no cluster:** decodificação da mensagem `push-constant block ... zero 64-bit word ... vk_rms_norm_spv offset 8` (falso-positivo benigno quando `has_w==0`, quando é sério, como silenciar/fixar). |
| `audits/AUDIT-2026-08-26-worker-reset-mem-instability.md` | **Estabilidade do worker no cluster TP:** reset abrupto sem `journalctl`, 6400 vs 8000 vs kit 9200, inversão TCP/RDMA/NICs, hipótese DDR5 overclock no IMC Phoenix + protocolo para voltar a 8000. |
| `handoffs/` | **Handoffs** de sessão (estado, pendências, comandos). O handoff Qwen4Exp contém o checkpoint operacional mais recente e o protocolo obrigatório antes de cada dispatch GPU. |
| `handoffs/HANDOFF-2026-08-26-qwen4exp.md` | **Retomada Qwen4Exp:** estado do executor Vulkan, gates reais, hashes/logs, saúde GPU/BTRFS e política vigente do cache QSA. |
| `measurements/` | Medições de fase (ex.: `MEASUREMENTS-2026-08-13-phase5`). |
| `resolutions/` | Resoluções de auditorias (decisão + o que mudou). |
| `studies/` | Estudos pontuais (ex.: `STUDY-2026-08-13-dspark-cpu-offload`). |
| `logs/` | Logs consolidados de run do par (`LOGS-2NODE-2026-08-14`, `-15`). |
| `expert_parallelism.pdf`, `2607.05147v1.pdf` | Referências de pesquisa (ScMoE etc.). |

## Notas

### Backend padrão — Vulkan no Linux (31/08/2026)

Em Linux, `make` agora constrói o backend Vulkan por padrão. Na execução, um
build Vulkan também seleciona Vulkan por padrão; `--cpu` ou `--backend cpu` é o
override explícito para o avaliador CPU. No Qwen4Exp, executor, GDN, QSA, PLE,
HC e MoE são ativados automaticamente e o grafo do modelo permanece na GPU.
Se uma etapa Vulkan falhar, a sessão falha de forma explícita em vez de cair
silenciosamente para CPU. CUDA/ROCm continuam disponíveis pelos alvos de build
explícitos.

### Checkpoint Qwen4Exp — 31/08/2026

#### Política QSA vigente

O default operacional do executor Vulkan é `K/V BF16 + índice F32`,
selecionável por `DS4_QWEN_VULKAN_QSA_MODE=kv-bf16` (ou omitindo a variável).
As outras duas políticas suportadas são `DS4_QWEN_VULKAN_QSA_MODE=f32` para
a referência de qualidade e `DS4_QWEN_VULKAN_QSA_MODE=bf16` para economia
máxima, com K/V e índice live em BF16. Os aliases `balanced`, `quality` e
`memory` são aceitos; o índice raw usado no checkpoint permanece F32. A
matriz real dos §§359--364 do handoff confirmou as três seleções, sem erro
GPU/Vulkan ou novo evento Btrfs.

Retomada atual: o usuário recopiou os três shards para
`/home/terminator/ai_models/Qwen3.8-Flash-Next/` e ajustou a memória. Os avisos
históricos de Btrfs/SSD são não bloqueantes para testes controlados; devem ser
registrados, mas só interrompem a sequência se houver novo evento de I/O ou
GPU. Antes de qualquer teste Vulkan, atualize o handoff com o preflight,
comando, hash e log; registre o pós-check antes do teste seguinte. O contador
atual documentado é `corruption_errs=72`, com
`write/read/flush/generation=0`; o usuário autorizou a continuidade controlada
e os testes recentes não produziram novo evento.

Para a reinicialização, o checkpoint consolidado está no handoff §334. Ele
registra todas as implementações, testes, métricas, logs, hashes e decisões
desta campanha. A decisão operacional atual é `kv-bf16` por default, com
`f32` e `bf16` como alternativas explícitas; cada novo dispatch Vulkan ainda
exige preflight e pós-check no handoff.
Na retomada de 31/08, a primeira sessão F32 após a recópia antiga repetiu
`csum failed`/SIGBUS no shard 3, mas a nova recópia criou os inodes
`4187615/16/17` e passou a sessão F32/lifecycle com exit `0` e quatro
comparações `max_abs=0`. O log e o pós-check estão no handoff §237. Naquele
ponto não houve novo erro BTRFS e `corruption_errs=70` permanecia histórico;
o pós-check posterior do gate ampliado registrou novo checksum no shard 2 e
levou o contador para `71`.
Na sequência, a carga real `ctx=1024`, `chunk=32`, `n=8` também passou com
`446/446` tokens, saída `or other)`, `-`, `1`, prefill `4,39 t/s` e geração
`3,30 t/s`; o resultado está no handoff §239.
O autotune real também passou em `chunk=64`, com tiled ativo, prefill
`4,49 t/s` e geração `3,32 t/s`; o próximo ponto é `chunk=128`.
`chunk=128` também passou com prefill `4,50 t/s`, geração `3,32 t/s` e a mesma
saída; a matriz `32/64/128` está verde, restando somente a seleção automática.
O perfil D3 no recopy (`Hello`, `ctx=32`, `n=1`) contou 2.134 dispatches e
2.134 barreiras em 39 kernels; a base confirma uma barreira full por dispatch e
orienta a próxima redução de ilhas.
O primeiro escopo D3 real foi validado com `DS4_QWEN_VULKAN_D3_NOBARRIER=1`:
em `ctx=1024`, `chunk=32`, `n=8`, foram 150.858 dispatches e 149.346
barreiras, contra 150.858/150.858 no baseline normal, sem mudar a saída ou
introduzir erro. A redução de 1.512 barreiras permanece opt-in até ampliar a
estabilidade; F32 default não muda.
O D4 automático também foi validado: `DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1`
escolheu `chunk=128` em `ctx=1024` e `chunk=auto` foi limitado a `32` em
`ctx=32`, ambos sem alterar a semântica; o override numérico permanece disponível.
O parity Q5 sob ASAN/UBSan manteve `11 checks, 0 failures`; o único bloqueio
foi um leak externo de 128 bytes em `libvulkan_radeon.so`/RADV, reproduzido
mesmo com supressão específica não casada. A limpeza do projeto foi mantida e
o build normal será revalidado antes dos próximos gates.
O build normal foi revalidado: o parity Q5 tiled voltou a `11 checks, 0 failures`
com o mesmo hash de referência, sem novo evento GPU/kernel ou incremento Btrfs.
O kernel BF16 isolado também passou `11 checks, 0 failures`; isso valida apenas
o shader/conversão, mantendo a integração BF16 do cache QSA como pendência.
O D3 no-barrier opt-in também passou a carga real em `chunk=128`, além do
`chunk=32`; a contagem ampla e promoção ao default continuam pendentes.
A contagem de `chunk=128` confirmou 131.918 dispatches, 131.486 barreiras e
delta exato de 432 (`3 × 36 × 4`), mantendo a flag experimental.
Uma campanha longa D3 (`n=256`) também concluiu `446/446` e 256 tokens gerados
sem erro; D3 está verde no escopo testado, ainda sem promoção ao default.
TP-EP Qwen continua pendente por integração: o caminho atual rejeita TP CUDA
para Qwen e não liga ownership/exchange distribuído no executor Vulkan.
O teste dedicado de ciclo `test_qwen4exp_vulkan_session` também passou exit `0`:
arena/page-touch limpos e quatro checks (`pre-load`, `post-load`,
`post-invalidate`, `post-rewind`) com `max_abs=0`; o log está no handoff §285.
Os kernels sintéticos de QSA packed BF16 passaram sem mismatch, e a integração
real do cache BF16 completou `446/446` sem erro GPU; porém cache completo,
K/V-only e índice-only divergiram da continuação greedy F32. BF16 permanece
experimental/opt-in até os gates teacher-forced e de qualidade.

Para continuar o trabalho Qwen4Exp, leia nesta ordem: o fechamento mais recente
do [handoff Qwen4Exp](handoffs/HANDOFF-2026-08-26-qwen4exp.md), a seção final do
[plano Qwen](../plan_qwen.md) e a seção final do
[audit Vulkan de prefill](audits/AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md).
O cache QSA usa `kv-bf16` por default; F32 continua disponível como caminho de
referência explícito. O F16 packed está implementado e passou a
matriz/lifecycle, mas permanece experimento opt-in.
Uma continuação greedy diferente passa a ser tratada como divergência numérica,
não como prova isolada de perda de qualidade; qualquer promoção depende dos
gates teacher-forced, de contexto longo e de memória do audit §27.13. O perfil
hot F32 + cold F16 permanece candidato de investigação, mas os tamanhos
hot32/512/1024 testados não atingiram o gate de qualidade.

O plano KV foi implementado até o lifecycle nativo de F32, K16/V32, K32/V16
e híbrido hot/cold. O default QSA atual é K/V BF16 com índice F32: os gates teacher-forced ampliados
reprovaram hot32, hot512 e hot1024 por degradação de NLL acima do limite de
0,5%, embora a memória QSA tenha caído aproximadamente 30--40% e o throughput
curto tenha permanecido estável. O híbrido F16 segue experimental; o cache BF16
foi integrado com as três políticas documentadas no handoff.
As campanhas longas ainda devem preservar a telemetria dos checksum failures
históricos nos shards Qwen `...00002-of-00003.gguf` e
`...00003-of-00003.gguf`; após o último gate o BTRFS está em
`corruption_errs=72`, com os demais contadores zero. A continuidade foi
autorizada pelo usuário e os testes posteriores não produziram novo evento;
qualquer novo gate GPU continua condicionado ao preflight no handoff.

Para diagnóstico, o híbrido é habilitado somente com
`DS4_QWEN_VULKAN_QSA_KV_HYBRID=1` e aceita
`DS4_QWEN_VULKAN_QSA_HOT_WINDOW=N`; K/V F16 independente pode ser solicitado
com `DS4_QWEN_VULKAN_QSA_K_F16=1` e/ou `DS4_QWEN_VULKAN_QSA_V_F16=1`.
Essas flags são experimentais e não devem ser usadas no preset padrão.

O cache QSA BF16 agora é a política default somente para K/V, via
`DS4_QWEN_VULKAN_QSA_MODE=kv-bf16`; o modo `bf16` completo e as flags legadas
por componente continuam disponíveis. Os testes sintéticos de seletor/atenção
ficaram verdes. A divergência de contexto curto do modo completo não invalida
o default K/V-only, que foi escolhido pela matriz teacher-forced ampliada e
pelos ganhos de memória documentados no handoff §§350--365.

O lifecycle de sessão QSA BF16 também passou (`pre-load`, `post-load`,
`post-invalidate` e `post-rewind` com `max_abs=0`); isso valida o payload e a
restauração packed. A execução autoregressiva longa do modo BF16 completo
continua divergindo greedy do F32, razão pela qual ele permanece uma opção
explícita, enquanto o default usa somente BF16 em K/V.

A regressão Q5 pós-BF16 também passou `11 checks, 0 failures`; router,
device-router e experts permanecem cobertos pelo parity isolado.

Na retomada pós-reboot, o BF16 teacher-forced ampliado foi repetido com input
congelado e terminou `1024/1024`, `avg_nll=6,495307439` e memória QSA
`138.487.820` bytes (`−0,021180%` de NLL e `−44,986452%` contra F32). O
checksum novo observado durante a primeira tentativa foi mantido como
telemetria documentada; por autorização explícita, o rerun prosseguiu sem novo
incremento (`corruption_errs=72`, demais contadores zero).

Os isolamentos ampliados pareados fecharam a atribuição: K/V BF16 com índice
F32 marcou `avg_nll=6,355055531` (`−2,180004%`) e memória `−39,987957%`; o
índice BF16 com K/V F32 marcou `avg_nll=6,542768219` (`+0,709358%`) e memória
`−4,998495%`. Isso contrasta com o compacto K/V BF16 (`+0,946806%`), portanto
não há justificativa para tornar o índice BF16 parte do default. A decisão
posterior é K/V BF16 + índice F32 por default; F32 e BF16 completo permanecem
selecionáveis por `DS4_QWEN_VULKAN_QSA_MODE`.

O estado operacional atual está no [handoff Qwen4Exp](handoffs/HANDOFF-2026-08-26-qwen4exp.md), §§359--365, incluindo comandos, hashes, inodes,
preflights e pós-checks. O contador Btrfs corrente é `corruption_errs=72`, com
`write/read/flush/generation=0`; nenhum novo dispatch deve ser feito sem novo
preflight registrado no handoff.

O gate teacher-forced BF16 compacto ficou fora do limite de qualidade: NLL
`+0,8448%` contra F32, apesar de reduzir a memória QSA em `44,91%`. Esse
resultado isolado não desfaz a decisão posterior de usar K/V BF16 + índice F32
como default; o modo BF16 completo continua sendo uma alternativa explícita.

Os isolamentos compactos K/V-only e índice-only foram executados com input de
`3633` tokens, enquanto o F32 de referência anterior tinha `3566`; seus
percentuais não são comparações pareadas e ficam apenas como evidência bruta.
No contexto `4096/1024`, a comparação pareada BF16 passou o gate de NLL
(`−0,0212%`) e reduziu a memória em `44,99%`; esse resultado, junto à
atribuição K/V-only ampliada e à matriz de política, fundamenta o default
`kv-bf16`. O checksum continua apenas como telemetria documentada, sem novo
incremento nos testes posteriores.
Uma regressão F16 encontrada após a generalização packed também foi corrigida:
o view cold híbrido era validado contra `n_kv` em vez de `hot_start`. O gate
F16 longo voltou a `446/446` sem erro GPU, mas a divergência greedy permanece
e impede promoção semântica.

A requalificação greedy na recópia atual completou `446/446` com cache BF16
completo, prefill `4,37 t/s` e geração `3,28 t/s`, mas produziu `1`, `000,700`
contra `or other)`, `-`, `1` do F32. A divergência é reproduzida no estado
atual; BF16 não deve ser promovido globalmente. A primeira tentativa com
prompt vazio foi apenas erro de invocação e também está documentada no
handoff.

- O diretório **`log/`** na raiz do projeto continua sendo o diretório
  *vivo* de logs de runtime (worker*.log, `evidence-fase6-2026-08-17/`,
  layer dumps) — é referenciado pelos comandos de reprocessamento de
  evidência dos audits, então fica onde está.
- Linha do tempo resumida: **Phases 0-5** (Vulkan single-GPU, fechado
  2026-08-14, parity 1793) → **Phase 6** (TP-EP + RDMA 2 nós, em curso):
  `AUDIT-2026-08-17-rdma-rc-vs-tcp-ineficiencias` → resolvido
  (`resolutions/RESOLUTION-2026-08-17-rdma-rc-vs-tcp-ineficiencias.md`,
  F1-F5) → validado no par 2026-08-18 (sync=0, 602 gates, 11.33 t/s) →
  `audits/17-rdma-rc-vs-tcp-ineficiencias` + F6 fechado por perfil
  (GPU-bound, `audits/AUDIT-2026-08-18-fase6-perfil-token.md`) →
  **prefill do par auditado** (`audits/AUDIT-2026-08-18-prefill-eficiencias.md`:
  MoE re-stream por (token,slot) = ~40% do chunk a 350 tok; gap par×solo
  ~30-40% a atribuir (P0); ROWLISTS v2 expert-major proposto com GLSL;
  Sparse-Attention τ-bound avaliado; SMALLN arquivado).
