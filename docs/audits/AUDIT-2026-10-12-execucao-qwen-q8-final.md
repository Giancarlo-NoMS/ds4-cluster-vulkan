# Execução da auditoria Qwen Q8_0 final — 2026-10-12

**Resultado:** Q01–Q04 foram corrigidos; o plano exato de rotas/workspace e
T8 lazy foram integrados ao caminho Q8_0 e promovidos automaticamente nas
formas medidas M64/M65/M128. T4 continua como fallback e atende às outras
formas. O merge genérico HC não mudou.

Base: [auditoria readonly](AUDIT-2026-10-12-qwen-q8-final-shaders-readonly.md).
O worker não recebeu binário nem fonte. Este checkout já continha bastante
WIP do usuário; os diffs existentes foram preservados. Nenhum commit foi feito.

## Implementação

- **Q01 — sentinelas remotas:** o merge específico Qwen recebe os IDs
  selecionados e `n_owned`; ignora um partial antes do load somente quando
  `id >= n_owned`. Assim o NaN/Inf velho nos slots remotos não contamina a
  saída, e slots locais com peso zero mantêm a multiplicação original. O
  merge é usado por T4/T8, pelo fallback Q8 selecionado de prefill/TP e pelo
  decode Q8 de token único.
- **Q02 — faixa do K-slice:** valida `k_off`/`k_cnt` sem overflow, calcula a
  faixa em elementos e converte para bytes F32 antes de admitir o dispatch;
  stride, dimensões e span de saída também usam checagens seguras.
- **Q03 — ownership do scratch:** tile-count é alocado uma vez. Crescimentos
  do workspace GPU alocam todos os buffers novos antes de trocar ponteiros e
  aposentar os antigos; o plano host reutiliza buffers em crescimento.
- **Q04 — precisão de documentação/telemetria:** corrigidos os comentários
  sobre tamanho do push constant e shapes efetivos, e as flags de trace Qwen
  foram adicionadas ao allowlist.
- **T8 + grade exata:** o planner host reaproveita os IDs/remap já calculados,
  preserva top-k, pesos e ordem dos slots, gera descritores T8 e count exato,
  e elimina os três dispatches de metadata. O seletor ativa T8 e o plano
  automaticamente em M64/M65/M128, quando R2/lazy está disponível. Fora
  dessas formas, mantém T4 e metadata GPU. M83 permanece no caminho antigo:
  a medição anterior não mostrou ganho do planner host nesse shape. Falha de
  pipeline T8 retorna ao T4.

O merge Qwen passou a usar uma máscara por ID, em vez de inferir ownership a
partir do peso. A alteração não afeta a semântica do HC genérico nem muda a
ordem das somas dos experts locais.

## Validação no 8700G/780M

`make vulkan-shaders`, `make -j2 vulkan-incremental` e o build dos dois
wrappers passaram. O novo `vk_qwen_moe_q8_weighted_sum.spv` passou
`spirv-val --target-env vulkan1.3`; `git diff --check` também passou.

O wrapper filtrado Qwen, com T4 de referência e candidato default, terminou
com **15.815 checks e 0 falhas**. Incluiu T4/T8 em M64/M65/M128, M83 em T4,
crescimento/encolhimento M64→M65→M128→M83→M64, partials remotos inicialmente
NaN e o caso de zero experts locais: o plano vazio produziu saída finita e
zero mesmo com a saída inicialmente NaN. O teste também comparou os buffers
com canários e preservou igualdade bit a bit entre referência e candidato.

O K-slice terminou com exit 0. A testemunha de input F32 curto foi rejeitada
antes do dispatch; caudas, janelas compactas/stride e paridades continuaram
passando. A linha `maxerr ... BUG REPRODUCED` é o controle negativo já
existente que demonstra o offset incorreto quando se omite `x_off`; o caso
correto é marcado `OK` na mesma execução.

Medição integrada alternada, sete pares depois do aquecimento, no 8700G:

| M | T4 + metadata GPU | plano host exato + T8 | ganho de velocidade |
|---:|---:|---:|---:|
| 64 | 1,547 ms | 1,333 ms | **16,07%** |
| 65 | 1,659 ms | 1,437 ms | **15,48%** |
| 128 | 3,036 ms | 2,610 ms | **16,31%** |
| 64 (repetição após crescimento) | 1,560 ms | 1,338 ms | **16,52%** |

Esses tempos incluem o wrapper, preparação/upload do plano e submissão, mas
usam a fixture integrada pequena (4 experts locais e 10 slots), não o GGUF
completo. A auditoria readonly anterior mediu os kernels T8 com IDs de rotas
TP reais e sustentou ganhos wall de 9,70%/14,55%/12,81% em M64/M65/M128.
Nenhum desses números é throughput E2E do modelo.

## Limites e próximo gate

O frontend maior com router Q8 residente na GPU continua condicional. O
próprio audit pede antes um perfil atual que separe compute, submit/wait e
CPU e, no TP, igualdade de IDs, bits dos pesos, desempates, digest e ordem
dos slots nos dois ranks. A fronteira CPU atual faz parte do contrato comum
dos ranks; não alterei o roteamento antes dessa medição.

Não houve A/B GGUF nesta execução: o líder está headless e o harness
`tp-final-run.sh` exige Xorg; o worker continua Ryzen 5 8500G e ainda tem o
binário anterior `2bcdedde…`. Não copiei nem executei este build no worker.
Os números finais devem ser repetidos no par 8700G/8700G, split 50/50; até
lá, a evidência desta sessão é de wrapper/microbenchmark local no 8700G.

A injeção de falha de alocação não foi simulada. O caminho de crescimento foi
revisado: os ponteiros antigos só são aposentados depois que todas as novas
alocações necessárias tiveram sucesso; em falha, os temporários são liberados
e o workspace antigo permanece válido.

Logs completos e comandos reproduzíveis:
[artefatos da execução](artifacts/qwen-q8-final-execution-20261012/README.md).
