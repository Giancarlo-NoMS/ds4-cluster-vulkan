# Handoff — Qwen TP-EP — 05/09/2026

## Resumo executivo

O bring-up físico de **Qwen TP-EP em dois nós** funciona no caminho
Q2/Vulkan. O payload por **RDMA/RoCE** foi validado no modo automático:
prefill agrupado e decode concluíram com `n=2`, sem fallback no caminho
saudável. O coordenador/rank 0 fez as 48 layers, a troca routed por layer,
output/argmax e sampling; o worker/rank 1 fez as 48 layers, sincronizou e
commitou o estado, mas não executou logits/argmax. Uma regressão do caminho
foi verificada no **DeepSeek** existente: 86/86 gates por rank em RDMA, sem
fallback, `exit=0` e `generated=2`.

Isto ainda é **bring-up experimental**, não promoção de produção do TP-EP.
O transporte está fechado como política operacional: `auto` é RDMA-first
quando ambos os nós têm verbs ativo, `--transport tcp` força o baseline/fallback
determinístico e `--transport rdma` exige RDMA ativo nos dois ranks. A antiga
`DS4_QWEN_TP_EP_RDMA_EXPERIMENTAL` é aceita apenas para compatibilidade e não
tem mais efeito. Permanecem abertos paridade/qualidade, repetição, contexto
longo, save/load/rebuild, Q4 e MTP.

Após os testes desta continuação, não há processo `ds4` ativo local ou remoto.
O nó 2 continua acessível por SSH; ao retomar, hashes, binário e estado RDMA
devem ser revalidados.

## Ponto exato da parada

- Host local `ai-terminator` / `10.10.10.1`: coordenador, rank 0, ~91 GiB RAM,
  Radeon 780M / AMD GFX1103 / RADV Phoenix.
- Nó 2 `root@10.10.10.2` (`cachyos-x8664`): worker, rank 1, ~46 GiB RAM (a
  descrição do usuário foi 48 GB), Radeon 780M / AMD GFX1103.
- Comunicação validada: **control-plane TCP na porta 50052 e payload
  RDMA/RoCE**; TCP é o fallback do payload. O caminho RDMA usou
  `rocep1s0f0`, GID IPv4 index `4`, RC e fast-status. O modo `auto` já
  prioriza RDMA para Qwen e DeepSeek; não há variável de opt-in necessária.
- Modelo Qwen: `Qwen3.8-Flash-Next-UD-Q2_K_XL`, 3 shards GGUF; líder em
  `/home/terminator/ai_models/Qwen3.8-Flash-Next/` e worker em
  `/home/giancarlo/ai_models/Qwen3.8-Flash-Next/` (movido por rename no nó 2,
  sem nova cópia do modelo).
- Configuração que carregou: `--tp-expert-percent 75` em ambos os processos,
  `-c 64`, `--raw`, `--temp 0`, `--seed 42`, prompt `Hello` no líder.
- Split efetivo: rank 0 = 75% = 384/512 experts; rank 1 = 25% = 128/512.
  O percentual é a parcela do líder/rank 0, não do worker.
- Sessão grouped RDMA longa: prompt de 16 tokens, `rows=16` em todas as 48
  layers, `rdma round=1 sync=1 ok=1` em 96 gates (prefill + decode),
  `exit=0`, `generated=2`, texto `eighteen`, `prefill=13.31 t/s`,
  `generation=8.79 t/s`.
- A/B token-only RDMA no mesmo prompt também produziu `eighteen`, `exit=0`,
  `generated=2` (`prefill=6.65 t/s`, `generation=14.74 t/s`). Isso é smoke de
  equivalência greedy, não ainda paridade completa de logits/estado.
- O teste de falha `DS4_TP_RDMA_FAIL=1` forçou o primeiro big gate para TCP;
  os 96 gates subsequentes concluíram nos dois ranks, `exit=0`,
  `generated=2`, sem desync.
- Após o rename do Qwen para `/home/giancarlo/ai_models`, o teste grouped
  RDMA foi repetido no caminho definitivo: 96/96 big gates por rank,
  `round=1 sync=1 ok=1`, sem fallback, `exit=0`, `generated=2`,
  `prefill=2.67 t/s` e `generation=8.53 t/s`.
- DeepSeek base no diretório já existente de Giancarlo, com `--tp-expert-percent
  65` (35% no worker, split escolhido para caber no memory gate atual): 86/86 row
  gates RDMA por rank (43 layers × 2), sem `TCP fallback`/erro, `exit=0`,
  `generated=2`, `prefill=6.64 t/s`, `generation=22.74 t/s`.
- Qwen no transporte automático, sem `--transport` e sem a variável RDMA
  legada: `auto` negociou RDMA nos dois ranks. Com `DS4_QWEN_TP_EP_BATCH=1`, o
  cap autotunado assimétrico foi corretamente espelhado em `1` row; houve
  `816/816` big gates RDMA por rank, sem marcador de erro/fallback, saída
  `eighteen`, `exit=0`, `generated=2` (`prefill=7.50 t/s`,
  `generation=8.60 t/s`).
- DeepSeek no transporte automático também negociou RDMA: `86/86` row gates por
  rank, sem marcador de erro/fallback, saída `#`, `exit=0`, `generated=2`
  (`prefill=7.24 t/s`, `generation=22.56 t/s`).
- Qwen no transporte automático com `DS4_TP_RDMA_FAIL=1` caiu para TCP no
  primeiro gate e concluiu `96/96` fallbacks por rank, sem desync, `exit=0` e
  `generated=2`.
- Qwen com `--transport tcp` explícito continua sendo baseline reproduzível:
  `exit=0`, `generated=2`, `prefill=3.94 t/s` e `generation=15.26 t/s`.

## Artefatos e hashes

Modelo Qwen no líder:

```text
/home/terminator/ai_models/Qwen3.8-Flash-Next/
```

Modelo Qwen no worker (nó 2):

```text
/home/giancarlo/ai_models/Qwen3.8-Flash-Next/
```

Arquivo passado ao loader:

```text
/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
```

SHA-256 local dos shards:

```text
a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86  ...-00001-of-00003.gguf
2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6  ...-00002-of-00003.gguf
ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9  ...-00003-of-00003.gguf
```

Os shards foram inicialmente sincronizados ao nó 2 por
`rsync -a --partial --append-verify`; depois o diretório remoto foi movido
localmente para `/home/giancarlo/ai_models/Qwen3.8-Flash-Next/`. Não é preciso
recopiar o Qwen se os hashes permanecerem iguais.

O DeepSeek usado na regressão já existia no nó 2 em:

```text
/home/giancarlo/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf
```

Uma cópia redundante do DeepSeek que havia sido criada em
`/home/terminator/ai_models` durante a preparação foi removida; o arquivo
original acima não foi alterado.

O `./ds4` local e a cópia usada no nó 2 têm SHA-256:

```text
8a356c66999826151b3fb0180c8efb3276c1ac7be9c4b671a58eb0f26bdebd56
```

Esse hash foi conferido novamente local/remoto após o rebuild Vulkan final e a
sincronização. Na retomada, recopie/recompile se o source mudar e compare
novamente os hashes; não assuma que um processo antigo ou uma cópia remota
ainda esteja ativo.

O worktree está deliberadamente sujo, com muitas alterações e artefatos de
sessões anteriores do usuário. Commit-base: `c50e4d4`. Não usar `git reset`,
`git checkout` ou limpeza ampla.

## Implementação TP-EP presente

| região | o que foi implementado |
|---|---|
| `ds4.c:71043` | Qwen TP-EP limitado a dois ranks Vulkan; CPU/layer-distributed permanecem fora. |
| `ds4.c:71053` | Qwen TP rejeita `--mtp`, `--dspark`, `--glm-mtp` e `mtp_draft_tokens>1`; valor neutro `mtp_draft_tokens=1` segue aceito. |
| `ds4.c:8144`–`8267` | Model-map sharded; tensores não-expert replicados; experts em spans contíguos com validação de faixa/overflow. |
| `ds4.c:72269` | Schedule Qwen: um gate FFN por layer, passo `DS4_TP_GATES_PER_LAYER`, 48 gates/token. |
| `ds4.c:54285` | TP Qwen usa prefill causal token-a-token até grouped ownership ser promovido. |
| `ds4.c:55406` e `55543` | Router/experts usam faixa local, BDA rebased e sentinel/zero-weight para experts remotos. |
| `ds4.c:59409`–`59641` | Troca de um vetor routed F32 `n_embd` já reduzido por layer; digest de rota no gate; shared separado/replicado. |
| `ds4.c:61644`–`61686` | Worker submete/sincroniza/commita e retorna; coordenador é autoritativo para output/argmax; reabre command buffer antes de logits se a troca routed o fechou. |
| `ds4_gpu.h:344`, `ds4_vulkan.c:1093` | APIs públicas de faixa de experts e estado TP Vulkan. |
| `ds4_tp.h:44`–`85` | ABI `DS4_TP_PARTITION_ABI_QWEN_CONTIGUOUS_V1`, contrato `DS4_TP_CONTRACT_QWEN_TP_EP_V1` (`QWP1`), world=2, `vocab_split=0`. |
| `ds4_tp.c:44`, `121`–`129` | Hello v10 incompatível valida família, contrato, ABI, dimensões, schedule e limites. |
| `ds4_tp.c:1983`–`2000` | Transporte agora é RDMA-first em `auto` para todas as famílias; `--transport tcp` permanece fallback/baseline e `--transport rdma` exige verbs ativo nos dois ranks. |
| `ds4.c:53835`–`53849` | No TP Qwen, o autotune assimétrico de prefill é clamped a `1` row no caminho automático; cap numérico idêntico nos dois ranks continua disponível para grouped explícito. |
| `ds4.c:52914`–`52918` | `DS4_QWEN_TP_EP_RDMA_EXPERIMENTAL` é compatibilidade legada com warning; não controla mais a seleção do transporte. |
| `ds4.c:72402` e lifecycle TP | Uma sessão Qwen TP ativa por par; session/epoch/op protegem gates/partials. |

O output head é replicado, mas `vocab_split=false`: apenas rank 0 calcula
logits/argmax. O route digest é calculado sobre experts/weights selecionados;
divergência deve abortar, nunca cair para CPU silenciosamente.

### Telemetria corrigida

O diagnóstico genérico agora informa apenas `TP gate service rank ...`
(`ds4_vulkan.c`); não há mais a linha enganosa `expert split 0/192` para o
Qwen. A linha autoritativa continua sendo `tensor parallelism bound: rank ...,
75/25 expert split`, que corresponde a 384/128 experts.

## Comandos de retomada

Subir o worker primeiro. O flag correto é `--coordinator`, não `--connect`.
O comando canônico omite `--transport`: o default `auto` é RDMA-first, usando
a porta 50052 no control-plane TCP e caindo para TCP no payload somente se
RDMA falhar. `--transport rdma` pode ser acrescentado quando a intenção for
fazer um teste estrito (falha se verbs não estiver disponível):

```sh
QWEN_LOCAL=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
QWEN_REMOTE=/home/giancarlo/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
RDMA_ENV='DS4_QWEN_TP_EP_BATCH=1 DS4_QWEN_TP_EP_TRACE=1 DS4_TP_RDMA_RC=1 DS4_TP_GATE_TRACE=1 DS4_VK_NO_PIPELINE_WARMUP=1'

# nó 2 — worker
eval "$RDMA_ENV" ./ds4 --vulkan --raw --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 \
  --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 75 \
  -m "$QWEN_REMOTE" -c 64 --temp 0 --seed 42 -n 2

# nó 1 — coordenador
eval "$RDMA_ENV" ./ds4 --vulkan --raw --role coordinator --tensor-parallel \
  --listen 10.10.10.1 50052 \
  --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 75 \
  -m "$QWEN_LOCAL" -c 64 --temp 0 --seed 42 \
  -p Hello -n 2
```

Para reproduzir somente o fallback/bring-up TCP, acrescente `--transport tcp`
nos dois processos (o modo grouped pode continuar habilitado). Para um teste
RDMA estrito, acrescente `--transport rdma` nos dois processos. O `eval`
acima é apenas uma forma curta de aplicar o mesmo conjunto de variáveis nos
dois processos; exportá-las uma a uma é equivalente.

Regressão DeepSeek (o default `auto` negocia RDMA; usar o shard/base
correspondente em cada nó):

```sh
DEEPSEEK_LOCAL=/home/terminator/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf
DEEPSEEK_REMOTE=/home/giancarlo/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf
env DS4_TP_RDMA_RC=1 DS4_TP_GATE_TRACE=1 DS4_VK_NO_PIPELINE_WARMUP=1 ./ds4 --vulkan --raw --role worker --tensor-parallel --coordinator 10.10.10.1 50052 --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 -m "$DEEPSEEK_REMOTE" -c 64 --temp 0 --seed 42 -n 2
env DS4_TP_RDMA_RC=1 DS4_TP_GATE_TRACE=1 DS4_VK_NO_PIPELINE_WARMUP=1 ./ds4 --vulkan --raw --role coordinator --tensor-parallel --listen 10.10.10.1 50052 --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 -m "$DEEPSEEK_LOCAL" -c 64 --temp 0 --seed 42 -p Hello -n 2
```

`DS4_VK_NO_PIPELINE_WARMUP=1` é opcional. As flags experimentais de router/
matvec não são necessárias no estado atual.

Ao religar o nó, o SSH desta máquina precisa de `-F /dev/null`:

```sh
ssh -F /dev/null -o BatchMode=yes -o StrictHostKeyChecking=no root@10.10.10.2 'hostname; free -h; ip -4 addr'
rsync -a --partial -c ./ds4 root@10.10.10.2:/home/terminator/ds4
# Só execute se os hashes dos shards divergirem; -c corrige também destino maior.
rsync -a --partial -c /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-0000{1,2,3}-of-00003.gguf root@10.10.10.2:/home/giancarlo/ai_models/Qwen3.8-Flash-Next/
sha256sum ./ds4 /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-0000{1,2,3}-of-00003.gguf
ssh -F /dev/null -o BatchMode=yes -o StrictHostKeyChecking=no root@10.10.10.2 'sha256sum /home/terminator/ds4 /home/giancarlo/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-0000{1,2,3}-of-00003.gguf'
```

Se o source tree tiver qualquer alteração, executar `make -B vulkan -j2`
antes de copiar.

## Testes já executados

- `make -B cpu -j2`: passou.
- `make -B vulkan -j2`: passou.
- `make -B tests/test_tp_verify_protocol -j2` e
  `./tests/test_tp_verify_protocol`: passou (`verify-protocol: ALL OK`, TCP,
  sem GPU).
- `make -B tests/test_tp_rdma_bulk -j2` e
  `DS4_TP_RDMA_RC=1 ./tests/test_tp_rdma_bulk 3`: passou (`ALL OK`, 3 rounds,
  RDMA multi-round, 2 MiB por round).
- `DS4_TP_RDMA_RC=1 DS4_TP_TEST_RDMA_FAIL=1 ./tests/test_tp_rdma_bulk 3`:
  passou com fallback coordenado no primeiro round e os três rounds íntegros.
- `DS4_TP_TEST_FULL=1 timeout 180s ./tests/test_vk_tp`: passou (row, batch 2,
  big 8 KiB, big 5 MiB, `ALL OK`).
- `timeout 240s ./tests/test_qwen_vk_microbench`: passou.
- `timeout 180s ./tests/test_vulkan_parity`: `exit=0`; a matriz completa ainda
  é limitada pelo memory gate.
- Qwen Vulkan single-rank, `c=64`, `n=2`: passou (`exit=0`).
- Qwen TP-EP físico, `c=64`, p75/p25, `n=1`: passou.
- Qwen TP-EP físico, `c=64`, p75/p25, `n=2`: passou (`exit=0`).
- Qwen TP-EP grouped RDMA, `c=64`, p75/p25, prompt de 16 tokens, `n=2`:
  `96` big gates por rank, `round=1 sync=1 ok=1`, `exit=0`, texto greedy
  `eighteen`, sem fallback.
- Qwen TP-EP grouped RDMA repetido após mover o worker para
  `/home/giancarlo/ai_models`: `96/96` gates por rank, `exit=0`, sem fallback.
- Qwen A/B token-only RDMA: mesma saída greedy `eighteen`, `exit=0`, sem
  fallback.
- Qwen RDMA fault injection (`DS4_TP_RDMA_FAIL=1`): primeiro big gate caiu
  para TCP e `96` fallbacks por rank terminaram sem desync.
- DeepSeek TP-EP RDMA regressivo, p65/p35, `c=64`, `n=2`: `86/86` row gates
  por rank (`43 layers × 2`), `exit=0`, `generated=2`, sem fallback/erro.
- Qwen TP-EP com transporte `auto` (sem `--transport` e sem opt-in RDMA):
  `816/816` big gates RDMA por rank, saída `eighteen`, `exit=0`, sem
  `TCP fallback`, desync, erro Vulkan ou NaN.
- DeepSeek TP-EP com transporte `auto`: `86/86` row gates RDMA por rank,
  saída `#`, `exit=0`, sem `TCP fallback`, desync, erro Vulkan ou NaN.
- Qwen `auto` com `DS4_TP_RDMA_FAIL=1`: `96` fallbacks TCP por rank,
  `exit=0`, sem desync.
- Qwen `--transport tcp` explícito: baseline concluído com `exit=0` e
  `generated=2`.

`make -B ds4 -j2` não é um teste válido aqui: escolhe CUDA padrão e falha se
`/usr/local/cuda/bin/nvcc` não existir. `git diff --check` acusa whitespace
preexistente em `tests/test_vulkan_parity.c` perto das linhas 3924–3925.

## Cronologia das falhas e correções

### Memória

- p55/p45: arena do worker ~49 GiB; ~44 GiB disponíveis; necessidade ~50 GiB;
  recusado pelo memory gate.
- p65/p35: arena ~45 GiB; necessidade ~46 GiB; recusado.
- p70/p30: arena ~43 GiB; necessidade ~44 GiB; falha no limite estrito.
- p75/p25: primeiro split que carregou; worker terminou com ~3,1–3,3 GiB
  livres em `c=64`.

Não testar contexto longo com 55/45 sem alterar o orçamento de arena/memória.

### Execução

1. Primeira falha: worker tentava output/argmax. Corrigido para o contrato
   `vocab_split=false`: worker só conclui graph/sync/commit; rank 0 amostra.
2. Segunda falha: output/argmax do líder encontrava command buffer inativo
   após a troca routed. Corrigido reabrindo o buffer antes de logits/argmax.
3. Trace final: 48 gates FFN por token, route digest/TCP válidos, sem expert
   remoto acessado indevidamente e sem fallback CPU silencioso.

## Logs preservados

No host local:

```text
/tmp/qwen-tp-leader-50052-gdn2.log   # n=1 final com diagnóstico
/tmp/qwen-tp-leader-50052-n2.log     # n=2 final, exit=0
/tmp/qwen-tp-leader-50052-gdn.log
/tmp/qwen-tp-leader-50052-diag2.log
/tmp/qwen-tp-leader-50052-debug.log
/tmp/qwen-tp-leader-50052-p75.log
/tmp/qwen-tp-leader-50052-p75-r2.log
/tmp/qwen-tp-batch-leader-rdma16-50052.log
/tmp/qwen-tp-token-leader-rdma16-50052.log
/tmp/qwen-tp-batch-leader-rdmafail-50052.log
/tmp/qwen-tp-batch-leader-rdma-moved-50052.log
/tmp/deepseek-tp-leader-rdma65-50052.log
/tmp/qwen-tp-auto-leader-50052.log
/tmp/deepseek-tp-auto-leader-50052.log
/tmp/qwen-tp-auto-fail-leader-50052.log
/tmp/qwen-tp-tcp-default-leaderfix-50052.log
```

No nó 2 (logs preservados):

```text
/tmp/ds4-qwen-tp-worker-50052-gdn2.log
/tmp/ds4-qwen-tp-worker-50052-n2.log
/tmp/qwen-tp-batch-worker-rdma16-50052.log
/tmp/qwen-tp-token-rdma16-50052.log
/tmp/qwen-tp-batch-worker-rdmafail-50052.log
/tmp/qwen-tp-batch-worker-rdma-moved-50052.log
/tmp/deepseek-tp-worker-rdma65-50052.log
/tmp/qwen-tp-auto-worker-50052.log
/tmp/deepseek-tp-auto-worker-50052.log
/tmp/qwen-tp-auto-fail-worker-50052.log
/tmp/qwen-tp-tcp-default-leaderfix-worker-50052.log
```

Trecho do baseline TCP histórico (o caminho saudável atual usa RDMA):

```text
ds4-tp: worker connected, transport=tcp
tensor parallelism bound: rank 0, 75/25 expert split, tcp transport
ds4: Qwen TP-EP prefill uses the causal token path until grouped batch ownership is promoted
processing 1 input tokens: 1/1 (100.0%)
processing 1 input tokens: 1/1 (100.0%)
ds4: generation stop reason=limit token=none generated=2 think=high
ds4: prefill: 3.74 t/s, generation: 14.45 t/s
```

Trecho do Qwen grouped RDMA após o rename do modelo:

```text
ds4-tp: fast-status protocol negotiated (RDMA status sync skipped on success)
ds4-tp: worker connected, transport=rdma
tensor parallelism bound: rank 0, 75/25 expert split, rdma transport
ds4-tp: big gate l=47 seq=96 rdma round=1 sync=1 ok=1
ds4: generation stop reason=limit token=none generated=2 think=high
ds4: prefill: 2.67 t/s, generation: 8.53 t/s
```

Trecho do Qwen com o default `auto` (sem `--transport` e sem opt-in RDMA):

```text
ds4-tp: fast-status protocol negotiated (RDMA status sync skipped on success)
ds4-tp: worker connected, transport=rdma
ds4: Qwen TP prefill auto-cap clamped to 1 row for mirrored ranks
ds4-tp: big gate l=47 seq=816 rdma round=1 sync=1 ok=1
ds4: generation stop reason=limit token=none generated=2 think=high
ds4: prefill: 7.50 t/s, generation: 8.60 t/s
```

Trecho da regressão DeepSeek RDMA:

```text
ds4-tp: worker connected, transport=rdma
tensor parallelism bound: rank 0, 65/35 expert split, rdma transport
ds4-tp: row gate l=42 g=1 seq=86 rdma round=0.003ms sync=0.000ms ok=1
ds4: generation stop reason=limit token=none generated=2 think=high
ds4: prefill: 6.64 t/s, generation: 22.74 t/s
```

## Gates abertos / próxima etapa

- **TP0:** hello v10, identidade, ABI, schedule, TCP e session guard estão
  presentes; falta manifesto completo de hashes/capacidades e
  PREPARED/DECISION/ACK do futuro MTP.
- **TP1:** Q2 decode e grouped/rowlist ownership foram exercitados no par;
  faltam harness por-slot completo e todos os tipos reais.
- **TP2:** token-only Q2 funciona em `n=1/2`; faltam 128 evals, 5 repetições,
  world=1 vs world=2 (logits, GDN/QSA/PLE, greedy), contexto e fault/rebuild.
- **TP3:** grouped/big prefill e batch RDMA já foram exercitados, inclusive
  prompt com 16 rows e fault injection; faltam save/load/rebuild, control-
  plane fault matrix, 5 repetições e contexto 4k/32k.
- **TP4:** política de transporte fechada como RDMA-first automático em Qwen e
  DeepSeek, com RC/GID4, fast-status, fallback TCP injetado e baseline TCP
  explícito validados. O TP-EP como produto permanece experimental até
  equivalência numérica/estado, lifecycle completo e matriz de desempenho.
- **TP5:** Q4 e outros layouts; Q2 é o único artefato validado.
- **MTP:** guard deliberado. Antes de habilitar: artefato reference-locked,
  `K` no hello, PREPARED/DECISION/ACK, snapshot/restore/replay de GDN/QSA/PLE
  e oracle greedy para todos os `accepted_count`. O MTP futuro deve ser
  validado já com TP-EP; não sobrepor draft local ao caminho atual.

As caixas de promoção do §143.14 de `plan_qwen.md` continuam desmarcadas. O
estado detalhado também foi atualizado em `plan_qwen.md`, §143.15.

## Retomada em ordem

1. Ligar nó 2; validar IP/RAM/GPU/RDMA (`rocep1s0f0`, GID4)/porta 50052.
2. Recalcular hashes dos 3 shards e sincronizar/recompilar o `ds4` atual;
   manter o Qwen remoto em `/home/giancarlo/ai_models`.
3. Repetir primeiro o caminho saudável com `auto` (sem `--transport`), `c=64`,
   p75/p25, `n=1` e `n=2`, worker primeiro; confirmar `transport=rdma`. Depois
   repetir o teste TCP explícito e a injeção de fallback.
4. Rodar 5 repetições e depois 128 tokens; guardar logs novos.
5. Comparar world=1/world=2 (logits/argmax e estados GDN/QSA/PLE); `exit=0`
   sozinho não fecha paridade.
6. Só depois testar contexto maior, mantendo p75/p25 até haver nova margem de
   memória. Repetir a regressão DeepSeek p65/p35; a seleção automática RDMA já
   está promovida, mas o TP-EP de produção ainda depende de lifecycle TP3/TP4,
   TP5 e, por último, MTP.

## Estado vigente após a correção de memória (06/09/2026)

O incidente de `-c 32768` foi reproduzido e explicado. A tabela
`per_layer_token_embd.weight` do Qwen (PLE, aproximadamente 26,82 GiB, IQ4_NL)
é host-only, mas o construtor de spans a incluía na arena Vulkan de cada rank.
Isso fazia o worker de 48 GiB carregar uma cópia desnecessária, somada ao
contexto e ao scratch, e explica o consumo aparentemente excessivo e o
congelamento por pressão de memória. Não era necessário reservar a tabela
inteira para o KV cache.

O código vigente remove a PLE da arena Vulkan e prepara somente os rows
selecionados: dequantização no host e upload para staging GPU, com variantes
token/grouped. Também passou a emitir admissão de memória antes do map (arena
selecionada + reserva de contexto + 8 GiB para gaps/alinhamento, respeitando
`MemAvailable` e a margem configurável). A soma de spans continua sendo
reportada separadamente do total exato de ranges do loader.

O grouped TP-EP agora é o default sem qualquer `export`; o escape
`DS4_QWEN_TP_EP_BATCH=0` é somente para diagnóstico/paridade do caminho causal.
O cap automático de prefill é 16 rows. O transporte automático continua
RDMA-first, e os testes explícitos usaram `rocep1s0f0`, GID IPv4 4 e a porta
50052 nos dois ranks.

### Evidência de execução

- Binário local/remoto: SHA256
  `4e121cc8e87fe0b10840c8a2d965f7db7233b3a0f7c525e9885e5714b19c4cda`.
- Qwen 32k, p75/p25, RDMA estrito: líder 41,20 GiB de arena selecionada;
  worker 14,43 GiB; admissão planejada 47,89/26,43 GiB respectivamente;
  worker com 30.684 MiB disponíveis após map e ~44 GiB livres ao fim; QSA
  1,13 GiB; grouped cap 16; `exit=0`, sem OOM/freeze; 15,89 t/s prefill e
  7,88 t/s generation nessa execução.
- Qwen 16k com o mesmo prompt ENSO: grouped default 16,19/5,97 t/s; o
  token-only diagnóstico 7,09/7,34 t/s. A variação de generation foi medida
  sob cargas/clocks diferentes; não é evidência de que se deva voltar ao
  token-only nem de que o problema de memória persista.
- DeepSeek 64, p65/p35, RDMA estrito: 86/86 row gates `ok=1` em cada rank,
  sem fallback TCP, `exit=0`, 5,64 t/s prefill e 21,03 t/s generation.

O worker foi encerrado após a validação; não há `ds4` ativo nos dois nós. Os
logs ficam em `/tmp/qwen-memory-final-leader.log` (e o mesmo nome no worker) e
`/tmp/deepseek-rdma-final-leader.log`/`/tmp/deepseek-rdma-final-worker.log`.

### Limite atual e retomada

MTP não foi implementado nesta etapa. O guard do Qwen TP-EP continua recusando
`--mtp`, `--dspark`, `--glm-mtp` e `mtp_draft_tokens>1`. A implementação futura
deve usar este grouped+RDMA como base e fechar K no hello, PREPARED/DECISION/ACK,
snapshot/restore/replay de GDN/QSA/PLE e o oracle greedy para cada
`accepted_count`; não usar draft local como atalho.

Antes do MTP, repetir 5 vezes em 16k/32k, coletar memória/GPUVM por rank,
comparar world=1/world=2 por logits e estado, e manter `DS4_VK_SKIP_MEM_GATE=1`
restrito a diagnóstico.

## Desempenho ENSO e teste 50/50 (06/09/2026)

Prompt usado: `Explique brevemente o sistema ENSO, El Niño, La Niña e
neutralidade.` Execuções sem exports, grouped TP-EP padrão, RDMA estrito
(`rocep1s0f0`, GID4, porta 50052), `--seed 42`, `-n 32`.

- p75/p25, 16k: `exit=0`, **13,23 t/s prefill** e **5,91 t/s generation**;
  arenas 41,20 GiB (líder) e 14,43 GiB (worker).
- p50/p50, 16k: `exit=0`, **13,28 t/s prefill** e **6,77 t/s generation**;
  arena de 25,16 GiB em cada rank; após o bind, líder com 67.002 MiB e
  worker com 19.854 MiB disponíveis. Ambos fecharam RDMA e a resposta chegou
  aos 32 tokens.
- p50/p50, 32k: o worker foi recusado pelo gate antes do map completo:
  `MemAvailable=44,54 GiB`, plano 37,16 GiB e margem 8 GiB. Não houve OOM nem
  freeze; o coordenador foi encerrado enquanto aguardava. Não usar
  `DS4_VK_SKIP_MEM_GATE=1` como configuração de produção.

Assim, 50/50 é viável em 16k e melhora a geração nesta medição, mas não é
admitido com segurança em 32k no worker de 48 GiB sob a política atual. A
divisão 75/25 continua sendo a opção validada para 32k até haver mais memória
ou uma redução mensurável do workspace/margem.

## Registro adicional — teste em condições de produção (06/09/2026, histórico)

Este bloco preserva a observação anterior ao diagnóstico; o estado vigente
está documentado em “Estado vigente após a correção de memória” acima.

Este registro é a observação feita pelo usuário após a retomada. Nenhuma
investigação, alteração de código ou novo teste foi executado nesta data.

### Configuração usada

O usuário executou o Qwen TP-EP com RDMA estrito, `rocep1s0f0`, GID IPv4 `4`,
porta `50052`, split `75/25`, `--seed 42` e sem `-n`, em modo interativo. O
coordenador usou o shard local em
`/home/terminator/ai_models/Qwen3.8-Flash-Next/`; o worker usou o shard em
`/home/giancarlo/ai_models/Qwen3.8-Flash-Next/`. Os dois processos foram
iniciados com `-c` igual e nenhum `export`/variável de ambiente adicional.

Forma resumida dos comandos executados:

```sh
# coordenador — nó 1
./ds4 --vulkan --raw --role coordinator --tensor-parallel \
  --listen 10.10.10.1 50052 --transport rdma \
  --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 75 \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c <contexto> --seed 42

# worker — nó 2
./ds4 --vulkan --raw --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 --transport rdma \
  --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 75 \
  -m /home/giancarlo/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c <contexto> --seed 42
```

### Resultado observado

- Primeira tentativa: `-c 32768`. O worker atingiu 100% da memória e travou.
  Não houve diagnóstico adicional nesta sessão.
- Segunda tentativa: `-c 16384`. A execução avançou, mas o desempenho medido
  com o prompt ENSO foi `6.80 t/s` de prefill e `6.34 t/s` de generation,
  menos da metade da referência single-node informada pelo usuário.
- Referência externa ao par: em um único nó com aproximadamente 96 GiB, o
  mesmo artefato suporta 32k de contexto sem o travamento observado.

### Ponto importante sobre o default atual

Como nenhum export foi usado, este teste exercitou o caminho de produção
atual. No código presente, `DS4_QWEN_TP_EP_BATCH` ausente mantém o prefill
Qwen TP-EP no caminho causal token-a-token; definir `DS4_QWEN_TP_EP_BATCH=1`
habilita o bridge grouped. Portanto, o resultado não deve ser interpretado
como uma validação do grouped em condições de produção. Se o grouped for
necessário para desempenho/capacidade, ele precisa ser promovido, validado e
deixado como padrão — não pode depender de um export manual.

### Retomada planejada para amanhã

1. Reproduzir separadamente `c=16384` e `c=32768`, medindo memória por rank,
   KV cache, GDN/QSA/PLE, scratch e cap de prefill antes de mudar qualquer
   parâmetro.
2. Comparar world=1 e world=2 com o mesmo prompt, separando custo de compute,
   gates RDMA, espera/sincronização e bytes transferidos.
3. Repetir a medição sem export e com grouped habilitado, registrando se a
   diferença é de caminho token-only, cap de batch, rede ou memória.
4. Só depois decidir se `DS4_QWEN_TP_EP_BATCH=1` deve deixar de ser opt-in e
   quais gates de correção/memória precisam ser fechados para promovê-lo.

## Margem Qwen 4 GiB e repetição 50/50 em 32k (06/09/2026)

O Qwen TP-EP passou a usar margem específica padrão de 4 GiB. A folga de 8 GiB
para gaps/alinhamento dos ranges continua sendo contabilizada separadamente;
não é uma alocação adicional. Pode-se elevar a margem com
`DS4_QWEN_MEMORY_MARGIN_GIB` (ou `DS4_MEMORY_MARGIN_GIB`), mantendo piso de
4 GiB no caminho Qwen.

Binário recompilado/sincronizado: SHA256
`32c56845bda7f23ce2892adc1eb070a4d749e3a4ae617b8fc6df769b296a6165`.

Repetição do prompt ENSO sem exports, grouped padrão, RDMA estrito, p50/p50,
`-c 32768`, `-n 32`:

- `exit=0`, resposta completa e RDMA nos dois ranks;
- **13,16 t/s prefill**, **7,00 t/s generation**;
- arena de 25,16 GiB em cada rank;
- worker: plano 37,16 GiB, margem 4,00 GiB, `MemAvailable=44,53 GiB`;
- worker com 19.871 MiB após o bind, sem OOM, freeze ou fallback.

O teste `test_tp_rdma_bulk` recompilado passou 3 rounds de 2 MiB em RDMA. Logs:
`/tmp/qwen-enso-p50-c32768-margin4-leader.log` e o mesmo nome no worker.

## Baseline TCP do mesmo ensaio ENSO (06/09/2026)

Foi repetido exatamente o cenário anterior trocando apenas o transporte para
`--transport tcp`: Qwen p50/p50, contexto 32k, grouped padrão, `--seed 42`,
`-n 32`, porta 50052 e o mesmo prompt ENSO, sem exports adicionais.

O carregamento e a admissão foram normais nos dois nós:

- arena líder/worker: 25,16 GiB cada;
- plano: 37,16 GiB, margem Qwen 4,00 GiB;
- `MemAvailable`: líder 88,91 GiB, worker 44,54 GiB;
- worker após o bind: 19.907 MiB disponíveis;
- ambos os ranks confirmaram `transport=tcp`.

Contudo, o grouped TP-EP falhou antes de produzir throughput. Nos dois logs
apareceu o mesmo ponto:

```text
ds4-tp: big gate desync: got l=9 tag=b16 seq=10, want l=9 seq=10
ds4: TP gate exchange failed (layer 9 gate 1 seq 10)
ds4: Qwen TP-EP routed batch exchange failed at layer 10 (rows=16)
```

O líder terminou com `exit=1` e `prompt processing failed`; não houve OOM nem
congelamento. Logo, este ensaio não tem `prefill t/s`/`generation t/s` TCP
válidos para comparação. A referência RDMA equivalente (p50/p50, 32k) foi
`13,16 t/s` de prefill e `7,00 t/s` de generation, `exit=0`.

Logs: `/tmp/qwen-enso-p50-c32768-tcp-leader.log` e
`/tmp/qwen-enso-p50-c32768-tcp-worker.log` (este último no worker). O erro
deve ser tratado como gap do grouped sobre TCP/fallback, não como uma medição
de desempenho inferior.

## Referência single-node no líder (06/09/2026)

Para completar a comparação, o mesmo prompt ENSO foi executado somente no nó
líder, sem `--tensor-parallel`, worker ou transporte distribuído, com Qwen
Vulkan, contexto 32k, `--seed 42` e `-n 32`.

- `exit=0`, resposta completa;
- prefill **16,51 t/s**;
- generation **11,12 t/s**;
- arena Vulkan selecionada: 46,62 GiB;
- QSA: 1,13 GiB; `MemAvailable` na admissão: 88,94 GiB;
- cap de prefill single-node: 128 rows.

Comparação direta desta rodada:

| modo | prefill | generation | resultado |
|---|---:|---:|---|
| single-node | 16,51 t/s | 11,12 t/s | `exit=0` |
| TP-EP p50/p50 RDMA | 13,16 t/s | 7,00 t/s | `exit=0` |
| TP-EP p50/p50 TCP (1ª tentativa) | — | — | desync no gate 10, `exit=1` |

A comparação não é perfeitamente simétrica: o single-node usa cap 128,
enquanto o TP-EP usa cap 16 para manter os dois ranks espelhados e executar o
intercâmbio de experts. Ainda assim, esta é a referência física válida para a
medição distribuída atual. Log: `/tmp/qwen-enso-single-c32768.log`.

## Repetição do baseline TCP (06/09/2026)

O ensaio TCP p50/p50 em 32k foi repetido sem qualquer alteração de parâmetros
(mesmo prompt ENSO, seed 42, `-n 32`, grouped padrão, margem Qwen 4 GiB).
Nesta segunda tentativa o desync não se repetiu:

- `transport=tcp` confirmado nos dois ranks;
- `exit=0`, resposta completa com 32 tokens;
- prefill **12,58 t/s** e generation **7,54 t/s**;
- arena 25,16 GiB por rank;
- worker: `MemAvailable=44,58 GiB` na admissão e 19.944 MiB após o bind;
- sem OOM, freeze, erro de gate ou fallback.

Assim, o primeiro resultado TCP (`layer 9`, `seq 10`, `exit=1`) foi um erro
intermitente, não uma falha determinística do grouped sobre TCP. A comparação
atual fica: single-node 16,51/11,12 t/s; TP-EP RDMA 13,16/7,00 t/s; TP-EP TCP
(segunda tentativa) 12,58/7,54 t/s. Ainda é necessário repetir mais vezes
para estabelecer a variância/frequência do desync TCP.

Logs da repetição: `/tmp/qwen-enso-p50-c32768-tcp-retry2-leader.log` e o mesmo
nome no worker.

## Referência DeepSeek 70/30 em RDMA (06/09/2026)

Foi executada uma rodada separada do DeepSeek V4 Flash IQ2XXS com split
70/30, RDMA estrito (`rocep1s0f0`, GID4, porta 50052), contexto 16k, `--seed 42`,
`--temp 0` e `-n 32`. O mesmo prompt ENSO foi passado aos dois processos:
`Explique brevemente o sistema ENSO, El Niño, La Niña e neutralidade.`

Resultado válido e concluído nos dois ranks:

- `exit=0` no coordenador;
- `transport=rdma` confirmado e split `70/30` negociado;
- trace do coordenador: **2.666/2.666 row gates RDMA `ok=1`**;
- prefill **11,36 t/s** e generation **11,20 t/s**;
- arena selecionada do rank líder: 58,93 GiB de um arquivo de 80,76 GiB;
- `MemAvailable` do líder no bind: 30.154 MiB;
- resposta concluída com 32 tokens, sem fallback, desync ou erro de inferência.

Após a conclusão da rodada, o worker deixou de aceitar SSH e precisou ser
reiniciado. Isso é registrado como ocorrência operacional posterior à execução;
não invalida a conclusão integral do teste confirmada pelo usuário.

Log do coordenador: `/tmp/deepseek-enso-p70-c16384-leader.log`. O log remoto
estava no worker em `/tmp/deepseek-enso-p70-c16384-worker.log` antes do reinício.
