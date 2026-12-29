# Fechamento dos seletores Qwen T4 lazy — 2026-10-12

**Veredito:** o down-lazy foi promovido automaticamente a partir de M64 para a
forma final Qwen Q8 T4 (`n_embd=2560`, `n_ff=640`, 10 slots). As rotas reais
50/50, 30 microbenchmarks por rota, paridade do wrapper, execução TP e REPL
passaram. O ganho de GPU ficou positivo em todos os casos medidos. A validação
final ainda exige repetir no par 8700G/8700G; os números daqui são parciais,
orientados pelo líder 8700G e pelo worker temporário 8500G.

Este fechamento executa o N4 pendente do [audit readonly](AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md)
e amplia R04 com scratch crescente/decrescente e uma continuação REPL real.
R01/R02/R03/R05 e N1–N3 permanecem conforme o [audit de implementação](AUDIT-2026-10-11-execucao-revisao-seletores.md).

## Mudança e escopo ativo

Em `ds4_vulkan.c`, `qwen_t4_lazy_down` agora usa o mesmo corte de M64 que o
pair lazy, condicionado à geometria final e a T4 R2:

```c
t4_lazy_enabled && t4_r2 && qwen_t4_final_shape && n_tokens >= 64u
```

O caminho é default, sem novo opt-in. `DS4_QWEN_MOE_Q8_T4_LAZY=0` continua
disponível somente como rollback diagnóstico. Shapes menores que M64, outras
geometrias e fallbacks continuam fora desta promoção. Nenhum shader foi
alterado neste fechamento.

Também corrigi o teste `test_vulkan_parity`: o braço de referência agora força
R2 hoisted, o candidato força R2 lazy, e o comentário reflete o corte M64.
O wrapper de produção é exercitado em sequência M64 → M83 → M64, fazendo o
scratch crescer e depois ser reutilizado no tamanho menor. O teste filtrado
passou **166 checks, 0 falhas**, inclusive saídas e canários bit-exatos.

| Item do audit anterior | Estado após este fechamento |
|---|---|
| R01 — alinhamento dos binários TP | Confirmado: controle/candidato alinhados nos dois ranks em cada run; candidato atual também tem hash igual local/worker. |
| R02 — comparação fail-closed de trajetórias | Testes 8/8; A/B M64 e M65 com 32/32 passos idênticos e drift zero. |
| R03 — admissão e guard de memória | Guard desktop 78 GiB/10.000 MiB, pré-checagem 24.000 MiB e margem TP 12 GiB ativos; todas as filas passaram. |
| R04 — cobertura | Scratch M64→M83→M64, rotas reais remotas/skew, A/B de modelo e REPL concluídos para Qwen; matriz geral DeepSeek e combinações fora das formas exercitadas seguem abertas. |
| R05 — logs de dispatch | Pair/down informam caminho após dispatch bem-sucedido; o reporter registra uma vez por modo, não cada M. |
| N1–N3 | Groupz, KT64 e RR4/TR12 seguem ativos por shape e validados no audit de implementação. |
| N4 — down-lazy M64 | Promovido por padrão após histograma real e ganho de GPU nos percentis medidos. |

## Rotas reais e microbenchmarks

As rotas foram capturadas no Qwen Q8 TP com split 50/50. O digest das rotas
globais coincidiu entre os ranks em todos os traces. `local` mede as linhas
atribuídas ao rank, e `m_e>=16` é a fração dessas linhas em experts locais com
ao menos 16 linhas por chamada.

Os traces contêm `ds4-route-ids` por chamada/rank, e o parser validou IDs,
conjuntos de chamadas e digest global cruzado. O logger também emitiu o aviso
`unknown Qwen Vulkan flag DS4_QWEN_TP_ROUTE_TRACE`; o aviso não suprimiu os
registros usados nesta análise, mas permanece uma inconsistência de
observabilidade para corrigir em trabalho separado.

| M medido | Chamadas/rank | Linhas locais R0/R1 | `m_e>=16` R0/R1 |
|---:|---:|---:|---:|
| 64 | 240 | 46,85% / 53,15% | 39,93% / 44,82% |
| 65 (cauda de M128) | 48 | 49,35% / 50,65% | 44,92% / 44,09% |
| 66 | 240 | 46,89% / 53,11% | 39,11% / 44,05% |
| 72 | 192 | 46,86% / 53,14% | 41,46% / 46,57% |
| 82 | 192 | 46,88% / 53,12% | 43,79% / 48,87% |
| 128 | 144 | 47,24% / 52,76% | 53,85% / 58,03% |

O seletor candidato foi comparado ao estado anterior (`lazy_pair`, pair lazy
com down hoisted), usando os SPIR-V de produção e as rotas p10/p50/p90 dos
dois ranks. Cada um dos 30 casos teve 3 aquecimentos e 11 amostras por
variante. A tabela mostra a redução de tempo de GPU de `lazy_both` contra
`lazy_pair`; cada shape tem seis casos (três percentis × dois ranks).

| M | Redução mediana de GPU | Faixa dos seis casos | Redução mediana wall |
|---:|---:|---:|---:|
| 64 | 3,225% | 1,886–3,544% | 3,175% |
| 65 | 3,348% | 2,758–4,408% | 2,893% |
| 66 | 3,213% | 1,498–3,555% | 3,079% |
| 72 | 2,797% | 2,013–3,075% | 2,399% |
| 82 | 2,350% | 1,693–3,610% | 3,016% |

Todos os 30 casos passaram paridade de gate, up, mid e down (`diff=0`), sem
valores não finitos ou padding alterado. Os 18 casos de M66/M72/M82 terminaram
`rc=0`. Houve um único wall-clock de M66 −0,116%; o tempo de GPU do mesmo caso
melhorou 1,498%. Assim, a variação de parede não contradiz o sinal consistente
do trabalho executado na GPU.

As rotas mistas sintéticas do audit anterior ainda são um controle negativo
válido. A promoção agora se apoia nos percentis de rotas reais do modelo e é
limitada à forma final Qwen Q8 T4; ela não demonstra o mesmo resultado para
outras partições de experts, modelos ou distribuições arbitrárias.

## Execução do modelo e estado contínuo

No A/B funcional M64, três controles e três candidatos executaram 32 tokens
cada no par 8700G/8500G, com verdict `OK`, 50/50 e sem delta de ring ou command
submission. As seis comparações de trajetórias deram 32/32 passos idênticos,
top-8 inicial 8/8 e drift zero; todos os seis arquivos de logprobs têm MD5
`7df3e2677b764f68f37669978e33a726`.

Para M65, controle e candidato também terminaram `OK`, com 32/32 tokens
idênticos e drift zero; os dois dumps têm MD5
`2ce8314d7cf3ac68dff78552c9d0e1d7`.

O A/B de throughput E2E M64, três execuções por braço, mediu prefill mediano
de 20,01 → 20,39 t/s (**+1,90%**) e geração de 6,67 → 6,68 t/s (**+0,15%**,
neutro). O ganho de wrapper não deve ser interpretado como ganho relevante de
decode do modelo completo.

Também rodei o REPL em A/B, com três turnos que alternam uma entrada longa,
uma curta e outra longa, chunk128, contexto1024, seed42 e um token gerado por
turno. Os dois braços terminaram `OK`, líder e worker com exit0, três turnos
concluídos e deltas de ring/command-submission iguais a zero. O stdout completo
é idêntico nos dois braços (SHA256
`1239df31fe7d3ab06894193b2957daca68669bf9f21e4daf7b9e0d53c890dac5`). O
REPL não produziu `logprobs.json`; portanto, este ensaio comprova continuação e
identidade do transcript, enquanto a comparação token a token continua sendo a
do A/B M64/M65 acima.

No controle REPL o down foi observado hoisted em M74 e lazy em M128; no
candidato M128 foi observado lazy e a cauda M29 hoisted. O reporter registra
cada modo apenas no primeiro dispatch, então não imprime novamente o down
lazy de M74 no mesmo processo. A seleção de M74 decorre do predicado M≥64 e
está coberta também pelos microbenchmarks M66/M72/M82.

## Verificações, hardware e pendências

- `make -j16 vulkan-incremental` e `make -j16 tests/test_vulkan_parity`: passaram.
- `DS4_VK_QWEN_Q8_SELECTED_ONLY=1 ./tests/test_vulkan_parity`: **166/0**.
- `make test-tp-verify-protocol test-qwen-t4-grid-bound test-compare-logits`:
  passaram; `test-compare-logits` ficou em 8/8.
- Todas as filas de traces, microbenchmarks e A/B relacionadas terminaram sem
  label pendente ou falho.
- SHA256 candidato local e worker: `2bcdeddecd90ed9dd3b91a385f7ae5a1d3ff95aa59549c7adcc8f410aedb87b4`.
  O controle anterior `ba2a444410f63f1e88cccf586d593708b7e0c85fcfc6d25e510c1e99e3bd1194`
  está preservado como artefato local e backup no worker.
- Hardware desta validação: líder Ryzen 7 8700G/Radeon 780M; worker Ryzen 5
  8500G/Radeon 740M. Não alterei split nem balanceamento.
- Pós-fila: nenhum processo DS4, GTT local 0,26 GiB, MemAvailable 88,9 GiB,
  Xorg vivo e contador amdgpu em 7, sem delta novo. Worker drenado.

Não rodei outra campanha DeepSeek de alta memória: os incidentes anteriores
chegaram a 80,56 GiB de GTT e cerca de 8 GiB livres, e essa rota não é
necessária para validar o seletor Qwen. A matriz geral de rota DeepSeek e de
estado/cache fora das formas exercitadas continua explicitamente aberta. O
fechamento final de desempenho e estabilidade permanece no par 8700G/8700G.
Nenhum commit foi criado.

Artefatos: [selector-completion-20261011](artifacts/selector-completion-20261011/).
Continuação: [handoff](../handoffs/HANDOFF-2026-10-12-fechamento-seletores-qwen-t4-lazy.md).
