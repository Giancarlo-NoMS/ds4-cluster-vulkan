# Execução das recomendações de seletores — 2026-10-11

**Veredito: R01/R02/R03/R05 corrigidos; R04 ampliado e validado para os caminhos exercitados, com lacunas restantes; N1–N3 implementados por shape e mais rápidos nos wrappers; nenhum desvio numérico observado.** N4 continua sem alteração porque a rota mista regrediu e ainda falta histograma real. O ganho fim a fim de QSA não foi mensurável no par temporário 8700G/8500G; os números finais continuam dependendo do par 8700G/8700G.

Este trabalho executa as recomendações de [revisão dos seletores e próximos alvos](AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md). Código e shaders foram alterados conforme os critérios do pedido; os candidatos aprovados ficam automáticos nas shapes medidas. Flags de rollback permanecem apenas para diagnóstico. O split continua 50/50.

## R01 — binários TP alinhados

O `ds4` local e o binário padrão `/root/ds4-cluster/ds4` agora têm SHA256 `ba2a444410f63f1e88cccf586d593708b7e0c85fcfc6d25e510c1e99e3bd1194`. `tp-final-run.sh` compara os hashes antes de iniciar e encerra com `FAIL:binary-hash-mismatch` quando divergem. O teste negativo observou esse aborto antes do alinhamento. O binário anterior (`304029cf…`) e a versão ativa imediatamente anterior (`08e51c69…`) foram preservados em `/root/ds4-cluster/ds4.pre-implementation-20261011` e `/root/ds4-cluster/ds4.pre-implementation-allowlist-20261011`.

As campanhas abaixo registram hash igual nos oito runs por shape, `tp_expert_percent=50`, margem de memória 12 GiB e gate ativo (`skip_memory_gate=0`). O worker segue 8500G/740M; essa qualificação é parcial e não orientou balanceamento. Meta final: 8700G/8700G.

## R02 — comparação de trajetórias fail-closed

`compare-logits.py traj` agora exige `--expected-steps`, rejeita comprimentos diferentes/incompletos, ordinais inválidos, estrutura incorreta, logits ou logprobs não finitos, IDs duplicados e token selecionado ausente. O modo `frontier` também falha para entradas vazias/não finitas ou argmax inconsistente. `make test-compare-logits` passou **8/8** testes de CPU; os probes que antes davam falso sucesso agora retornam erro.

Para M33 e M65, comparei controle repetido, candidato repetido e controle contra candidato. As **seis comparações** passaram com 32/32 passos, 32/32 tokens, top-8 inicial 8/8 e drift zero. Evidências e dumps estão em `artifacts/implementation-20261011/tp/` e no estado `state-tp-qsa-validated/`.

## R03 — admissão de memória mais conservadora

Desktop com Xorg usa agora guard de 78 GiB GTT e piso de 10.000 MiB `MemAvailable`; a fila exige 24.000 MiB para iniciar. Headless mantém 85 GiB/3.000 MiB. `tp-final-run.sh` exige margem TP de pelo menos 12 GiB, mantém o gate do engine ligado por padrão, verifica drenagem do worker e registra deltas de command submission/reset nos dois nós. Não afirmo que esses limites sejam um limiar físico exato; são uma margem operacional conservadora diante das falhas históricas perto de 80,5 GiB/8 GiB livres.

Os 16 runs Qwen TP desta validação tiveram `verdict=OK`, zero delta de command submission/reset e não adicionaram faults ao contador do kernel (permaneceu em 7). O guard observou pico local de GTT inferior a 1 GiB e `MemAvailable` acima de 90.000 MiB. Não forcei outra campanha DeepSeek de alta memória; os erros históricos tornam inadequado usar esta fila curta como prova do envelope sob pressão.

## R04 — cobertura dos candidatos

O teste de `output_a` compara o caminho completo packing F32→F16, `output_a` e `out_b`, verifica `low`/saída byte a byte e canários, e mede sete pares alternados por caso. Foram cobertos groupz M64/96/128/144/192/240/256/512 e KT64 M192/384/448. As execuções com M512 passaram **856 checks, 0 falhas**; as três repetições por shape mantiveram ganho positivo nos candidatos promovidos. M128 permanece excluído.

O wrapper K-slice compara o resultado completo, canários e os offsets compactos de peso `k_off=0` e `k_off=3072`; stride cheio 6144 foi medido só como diagnóstico e não é elegível no seletor. Os testes passaram bit-exatos. Os runs TP de Qwen exercitaram a janela compacta real nos dois nós e cobriram trajetórias. Assim, o gap de wrapper/offset/remoto foi fechado para as shapes implementadas; a matriz ampla de skew, estado/cache/REPL e distribuição de rotas DeepSeek continua pendente, sem estender os seletores para shapes não medidas.

## R05 — logs refletem dispatch executado

Os logs de `output_a` agora distinguem loop tile64, grid.z groupz, KT64 e caminho convertido e são escritos após dispatch bem-sucedido. Um trace diagnóstico opcional agrega chamadas por M e caminho. K-slice registra família, M, offsets, stride e RR/TR só depois do dispatch efetivo; pair/down Qwen também anunciam o caminho após o dispatch. Os logs TP abaixo confirmam RR3/TR16 no controle e RR4/TR12 no candidato, em líder e worker.

## N1 e N2 — `output_a` Q8 groupz e KT64

O caminho groupz está ativo por padrão em M96/M144/M192/M240 adicionais, mantém M64 e as formas existentes M256..M512, e não extrapola além de M512. M128 segue no loop devido à regressão registrada no audit de origem. KT64 está ativo apenas para M192/M384/M448 e tem precedência sobre groupz. O restante continua no tile64 loop, com fallback se o pipeline do candidato não puder ser criado.

Os tempos são speedup do wrapper completo candidato/referência, cada mediana interna de sete pares alternados, repetida em três processos locais no 8700G. A tabela mostra mediana e faixa dos speedups por processo:

| Seletor/shape | Speedup mediano | Faixa (3 processos) |
|---|---:|---:|
| groupz M96 | 1,033× | 1,019–1,084× |
| groupz M144 | 1,135× | 1,122–1,139× |
| groupz M192 | 1,106× | 1,093–1,128× |
| groupz M240 | 1,033× | 1,030–1,035× |
| groupz M512 (controle positivo do teto) | 1,064× | 1,036–1,067× |
| KT64 M192 | 1,045× | 1,036–1,082× |
| KT64 M384 | 1,035× | 1,025–1,039× |
| KT64 M448 | 1,016× | 1,015–1,046× |

Cada execução da cadeia completa de `output_a` foi numericamente exata e preservou canários. Os controles negativos e demais números estão nos logs `state-gpu/`, `state-repeat/` e `state-m512/`; não generalizei KT64 a M256/M272/M320/M512, que regrediram no audit.

## N3 — K-slice RR4/TR12 em M33 e M65 compactos

RR4/TR12 é padrão apenas para `full_in=6144`, `k_cnt=3072`, `out_dim=2560`, `x_stride=3072`, `x_elem_off=0` e M17/M33/M65/M83. Isso inclui as duas janelas compactas de peso (`k_off=0` e `k_off=3072`); stride cheio fica fora. M33 e M65 tiveram saídas bit-exatas, canários intactos e ganho em cada um dos três processos:

| Forma compacta | Speedup wrapper mediano | Faixa (3 processos) |
|---|---:|---:|
| M33, `k_off=0` | 1,088× | 1,086–1,093× |
| M33, `k_off=3072` | 1,071× | 1,063–1,076× |
| M65, `k_off=0` | 1,014× | 1,012–1,016× |
| M65, `k_off=3072` | 1,012× | 1,008–1,013× |

As prompts ajustadas produziram exatamente M33 (353 tokens de entrada, chunk64) e M65 (449 tokens, chunk128). Os 8 runs funcionais e 8 runs de throughput terminaram `OK` com os dispatches esperados em ambos os ranks. As trajetórias do grupo funcional foram idênticas.

O A/B de throughput sem dump de logprobs, quatro execuções por braço, ficou **neutro no modelo completo**: M33 mediana OFF 20,03 vs. ON 20,01 t/s (−0,10%); M65 OFF 23,02 vs. ON 23,02 t/s (+0,00%). Logo, não atribuo aceleração E2E a esta alteração. A promoção se apoia no ganho repetido do wrapper do kernel, no uso real confirmado e em ausência de regressão mensurável neste teste curto; a confirmação de impacto no modelo fica para o par homogêneo 8700G/8700G. Artefatos de performance: `state-tp-qsa-performance/` e `tp-performance/`.

## N4 e cobertura ainda pendente

Não baixei o limiar de down-lazy M64: a fixture com metade das rotas remotas regrediu. A regra permanece condicionada a histogramas locais/skew reais, sem readback GPU adicional. Também faltam rota-histogram DeepSeek e teste distribuído completo de suas formas output_a no modelo sob um envelope de memória que passe pela admissão. Os números do worker 8500G são comparativos parciais, não qualificam o par final nem autorizam mudança de split.

## Verificações e estado final

- `make -j16 vulkan-incremental tests/test_vulkan_parity tests/test_kslice`: passou após as mudanças; hash produzido `ba2a444…`.
- `make test-compare-logits`: **8/8**; `bash -n` dos três scripts alterados: passou.
- `spirv-val --target-env vulkan1.3 vulkan/shaders/spv/vk_matvec_q8_0_coopmat_tile64_k64.spv`: passou.
- Wrappers output_a e K-slice: exatidão/canários aprovados; filas de repetição aprovadas.
- TP funcional: **8/8**; TP throughput: **8/8**; 16/16 sem delta de submissão/reset.
- Trajetórias: 6/6 comparações aprovadas, cada uma com `--expected-steps 32`.
- Depois da fila: nenhum processo DS4, GTT local 0,25 GiB, MemAvailable 88,8 GiB, Xorg vivo, contador amdgpu permanece 7.
- Nenhum commit. O checkout tinha outras mudanças WIP, que foram preservadas.

Handoff: [execução das recomendações](../handoffs/HANDOFF-2026-10-11-execucao-revisao-seletores.md). Artefatos reproduzíveis: [implementation-20261011](artifacts/implementation-20261011/).

## Adendo de 2026-10-12

O status acima é o checkpoint de 2026-10-11. O N4 foi concluído no follow-up:
rotas reais, microbenchmarks e A/B M64/M65 justificaram down-lazy automático
desde M64 na forma Qwen Q8 T4 final. Leia o [audit de fechamento](AUDIT-2026-10-12-fechamento-seletores-qwen-t4-lazy.md)
para resultados, correção do teste de paridade, validação de scratch/REPL e
pendências que ainda dependem do par 8700G/8700G.
