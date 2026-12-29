# AUDITORIA DE CÓDIGO — Comunicação 2 nós TP-EP (DS4F)

> **Escopo:** auditoria do código de transporte TP e da maquinaria de gates
> Vulkan em HEAD `c1d7e8d` (2026-08-15), focada em "os dois nós não se
> comunicam". Entrada: `plan.md` §7.19–§7.22, `AUDIT-2026-08-15-2node.md`,
> logs `LOGS-2NODE-2026-08-15/{leader-run7,worker-run6}.log`,
> `LOGS-2NODE-2026-08-14/leader-run5.log`, e o código:
> `ds4_tp.c` (2641 linhas), `ds4_tp.h`, `ds4_vulkan.c` (máquina de gates +
> MoE), `ds4.c` (prefill, bind, checks de falha), shaders MoE/spin,
> `tests/test_vk_tp.c`, histórico git (7 commits de fix).

---

## 0. Resumo executivo

**A cadeia de falha de todos os runs 1–7 está reproduzida no código, e o
elo que a mantém viva ainda está presente em HEAD.** Os fixes de transporte
(`abf8f13` deadlines, `fd56aea` pré-post de recvs + header handshake,
`c1d7e8d` remoção do guard) são corretos em direção, mas:

1. **CRÍTICO — o prefill nunca aborta em falha de gate.** Os únicos checks
   de `ds4_gpu_tp_failed()` no engine estão nos caminhos de DECODE
   (`ds4.c` 61824, 62313, 62543, 66154). O loop de prefill
   (`metal_graph_prefill`, ~34590) não tem nenhum. Como o service thread
   escreve a release word **mesmo em falha** (por design, para o
   `end_commands` drenar), `ds4_gpu_tp_big_gate_wait()` retorna 1 e a camada
   "passa" — o grafo continua com partials stale → router produz ids lixo →
   leitura na faixa de experts do peer (não importada) → GPUVM fault →
   device lost nos DOIS nós. **Este é o mecanismo do fault em todos os
   runs, mesmo quando o gate falhou de forma limpa e limitada** (run 6/7).
   Os faults resolvem em GAPs do shard (verificado programaticamente, §2.3),
   não no compressor.

2. **CRÍTICO — o cap `max_recv_wr = 64` do QP quebra qualquer prefill real.**
   A janela de decode arma 16 recv WRs no setup; o pré-post do round
   (`tp_rdma_big_gate_post_first_recvs`) soma `C = ceil(bytes/16KiB)`.
   16 + C ≤ 64 → C ≤ 48 → **bytes ≤ 768 KiB**. O gate FFN troca
   `n_tokens × 16 KiB` → **qualquer prefill com mais de 48 tokens falha o
   gate 1 instantaneamente** (`ibv_post_recv` → ENOMEM), **sem fallback**
   (retorno precoce antes do status sync). O prompt de teste ("Hello
   there", 4 tokens) esconde isso; o alvo do plano (chunks de 1024) está
   21× acima do cap. O teste local (`test_vk_tp`, 8 KB de payload) não cobre.

3. **CRÍTICO — invariante de tempo violado: spin 52 s < header 60 s +
   exchange 35 s.** Com o skew do worker (10–15 s, cache de pipelines 4×
   menor), o pior caso legítimo é header até 60 s + round 20 s + sync 15 s
   = 95 s > 52 s do spin bound. O spin sai com partials stale **enquanto o
   exchange ainda roda** — exatamente a cascata do run 5, que os deadlines
   de TCP não eliminam. O comentário "spin bound > gate timeout + status
   timeout" ignora o header timeout (novo em `fd56aea`).

4. **ALTO — retornos precoces sem status sync/fallback** (post_first_recvs
   falhar, drain falhar): falha assimétrica — um lado aborta o gate, o
   outro fica no round/sync até os deadlines dele; se o lado que abortou
   não checou `tp_failed` no prefill (item 1), ele continua sozinho com
   partials stale → cascata.

5. **ALTO — corridas remanescentes no QP UC:** (a) o drain conta WCs de
   recv do round (tag BULK) no seu `recv_done`, podendo consumi-los antes
   do round → round timeout espúrio → fallback → deadline exaurido;
   (b) rounds 2+ de payloads > 1 MiB postam recvs depois do round 1
   completar localmente — mesma classe de corrida do run 6, um round depois.

6. **MÉDIO — o kernel que produz o fault não foi identificado.** Todos os
   kernels MoE (pair/sum6, variantes OT-3/AB/LS) têm bounds check com
   `tp_base/tp_count` + `ne02`. O endereço determinístico (±1 página entre
   runs) no gap sugere offset derivado de dado — mas nenhum leitor
   id-based do mapa de modelo sem bounds foi encontrado no grafo de
   prefill DS4F. Precisa de atribuição do RADV (ring dump/IB) no próximo
   run, ou um instrumento de debug — não de mais runs às cegas.

7. **MÉDIO — `hello` não valida `ctx_size`** (`peer_ctx` é armazenado e
   nunca usado): a divergência 512 vs 32768 dos runs 3/5 passa silenciosa
   e pode dessincronizar a contagem de gates se um lado chunkar diferente.

Detalhe por detalhe abaixo. Tudo que foi verificado como CORRETO (resolução
dos faults nos gaps, os fixes `abf8f13`/`fd56aea`/`c1d7e8d` em si, o
mecanismo do run 5) está na §5 — os fixes são bons; o que falta é o elo de
abort no prefill e o dimensionamento do QP/janelas para payloads reais.

---

## 1. Método e premissas

- Leitura integral de `ds4_tp.c` (transporte), `ds4_tp.h`, maquinaria de
  gates em `ds4_vulkan.c` (linhas 280–810), integração em `ds4.c`
  (bind 58390–58520, prefill 28160–30970, checks de falha), shaders
  `vk_tp_spin.comp` e MoE (pair/sum6 + variantes), `tests/test_vk_tp.c`,
  e os 7 commits de fix (git show).
- Resolução dos endereços de fault **programaticamente** contra os span
  dumps preservados (script; resultado na §2.3).
- Aritmética dos caps do QP verificada por script (§3.2).
- Constantes usadas: `DS4_TP_RDMA_MAX_MSG=16384`, `DS4_TP_RDMA_RECV_WINDOW=16`,
  `DS4_TP_RDMA_BULK_SLOTS=64`, `qia.cap.max_recv_wr=64`,
  `qia.cap.max_send_wr=256`, `DS4_TP_GATE_TIMEOUT_SEC=20`,
  `DS4_TP_STATUS_TIMEOUT_SEC=15`, `DS4_TP_HEADER_TIMEOUT=60`,
  `DS4_VK_TP_SPIN_BOUND_DEFAULT=6500000` (~52 s), watchdog amdgpu 60 s.

---

## 2. Verificação das evidências (o que os logs/dumps provam)

### 2.1 Linha do tempo dos runs × commits (correção ao AUDIT-2026-08-15-2node.md)

| Run | Hora | Binário real | Observação |
|---|---|---|---|
| 1–4 | 14/08 | `c456409`→`25108fd` | histórico §7.18–7.20 |
| 5 | 23:5x (14/08) | `25108fd` | fallback disparou, TCP sem deadline (fixado em `abf8f13`) |
| 6 | ~11:43 | **`abf8f13`/`08a455f`** (commits 11:23) | corrida de recv-post (0/11) |
| 7 | ~12:31 | **`fd56aea`** (commit 12:23) | regressão do guard |
| HEAD | 12:36 | `c1d7e8d` (12:34) | **nunca rodou no par** |

> **Erro de registro no documento de evidência:** a tabela §3 do
> `AUDIT-2026-08-15-2node.md` diz "Runs 6–7 usaram fd56aea". Pelos horários
> dos commits, o run 6 (~11:43) **não podia** conter `fd56aea` (12:23) — e
> a evidência interna confirma: o líder do run 6 logou `timeout waiting for
> bulk RDMA round (0/11 recvs, send=1)`, o que é impossível com o guard do
> `fd56aea` ativo (ele falha o gate ANTES do round — padrão do run 7). O
> run 6 rodou `abf8f13`. Corrigir a tabela.

### 2.2 Mecânica do run 5 (confirma a análise do §7.21)

Trace do código em `abf8f13`/`25108fd` (sem o header timeout):
- Worker completa o round 11/11 em ~2 s; líder perde 7/11 (UC dropa
  worker→leader, sem PFC) e espera o round timeout de 20 s.
- Sync do worker (deadline 15 s **do início do sync**) expira aos ~17 s
  enquanto o líder ainda está no round → worker entra no TCP payload.
- Os reads pendentes de 1 byte (status/ack) do líder consomem o primeiro
  byte do payload TCP do worker → **desync de 1 byte no stream** → partials
  lixo no líder → spin sai no bound → combine lixo → cascata. ✓ correto.
- O fix `abf8f13` (deadline ancorado no início do exchange, todo I/O TCP
  com deadline) é estruturalmente correto e **está validado no run 6**
  ("TP gate exchange failed" imprime ANTES do device lost — falha limpa).

### 2.3 Resolução dos faults contra os span dumps (verificação independente)

Resolvi todos os endereços contra as tabelas de spans importados dos logs
preservados (132 spans cada lado). **Confirma o documento de evidência em
todos os pontos:**

| Fault | Resolução verificada |
|---|---|
| Líder run 3/5 `0x80039abb8000/…ba000` (L18) | gap 448 KiB `[0xffff80039ab90000, 0xffff80039ac00000)` entre spans 101/100 ✓ |
| Líder run 6 `0x8003c79bf000` (L18) | gap 448 KiB `[0xffff8003c7990000, 0xffff8003c7a00000)` entre spans 99/98 ✓ |
| Líder run 7 `0x8003c79be000` (L18) | idem (1 página antes) ✓ |
| Worker run 3 `0x800207276000` (L12) | gap 1.6 MiB `[…07270000, …07400000)` entre spans 113/112 ✓ |
| Worker run 5 `0x800232e7a000` (L14) | gap 1.6 MiB entre spans 110/109 ✓ |
| Worker run 6 `0x80021487f000` (L14) | gap 1.6 MiB `[…14870000, …14a00000)` entre spans 112/111 ✓ |

- 0 overlaps entre spans importados; 131 gaps (448 KiB recorrente no líder,
  1.6 MiB no worker = faixas de experts do peer não importadas na arena).
- Todos os faults: leitura (`RW:0`, `PERMISSION_FAULTS 3`), determinísticos
  (±1 página entre runs com o mesmo layout de arena) → **offset derivado de
  dado (garbage), não ponteiro selvagem**. Compressor inocentado nos dois
  nós; a cascata do gate falho é o mecanismo. ✓

### 2.4 O que o run 7 prova

`TP gate exchange failed` SEM `timeout waiting for bulk RDMA round` e SEM
`TCP fallback` = o exchange retornou 0 antes do round (guard do `fd56aea`).
E o fault **ainda assim** aconteceu logo depois (L18, mesmo gap) — **prova
direta de que a falha limpa do gate NÃO aborta o prefill** (§3.1).

---

## 3. Problemas encontrados no código (HEAD `c1d7e8d`)

### 3.1 [CRÍTICO] O prefill não aborta em falha de gate — o habilitador da cascata em TODOS os runs

**Onde:** checks de falha existem só em decode:
- `ds4.c:61824` (`ds4_session_eval_probe_tp`) ✓
- `ds4.c:62313` (decode batch) ✓
- `ds4.c:62543` (mixed batch) ✓
- `ds4.c:66154` (GLM spec cycle) ✓
- `ds4.c:58972/66855/66869` usam `ds4_tp_failed()` apenas em guards de
  lifecycle (free/invalidate/rewind).

**O loop de prefill não tem nenhum:**
- `metal_graph_prefill` (caminho não-split, `ds4.c` ~34590):
  `for (il = 0; ok && il < DS4_N_LAYER; il++)` — `ok` vem só dos encodes.
- `ds4_session_sync`/`ds4_session_sync_internal` (59940+) — sem check TP.
- Os gates do prefill (`ds4_gpu_tp_big_gate_encode`, 29896/30508/41503)
  retornam **1 mesmo quando o exchange falhou**, porque o service thread
  escreve a release word incondicionalmente (por design, correto para o
  drain) e `ds4_gpu_tp_big_gate_wait()` só espera a word — não distingue
  sucesso de falha (`ds4_vulkan.c:780`).

**Consequência:** gate falha → release escrita → spin sai → combine com
partials stale → router lixo nas camadas seguintes → leitura em faixa de
experts do peer (gap não importado) → GPUVM fault → device lost nos dois
nós. Foi exatamente o que aconteceu nos runs 5, 6 e 7 — inclusive no 7,
onde o gate falhou "limpo" e instantâneo.

**Fix proposto:**
1. No loop de prefill (e no caminho split e nos caminhos GLM), checar
   `ds4_gpu_tp_failed()` a cada camada (ou no fim do `encode_layer_batch`)
   e abortar com `ok = 0` — mesmo padrão já existente no decode.
2. Melhor ainda: fazer a falha viajar pelo gate — o service thread escreve
   na release word um valor marcado com bit de falha (ex. `0x40000000|seq`)
   quando o exchange falhou, e `ds4_gpu_tp_big_gate_wait`/`gate_encode`
   passam a retornar 0 → o encode da camada falha sozinho, sem depender de
   checks espalhados. (O spin do GPU sai do mesmo jeito; quem decide é o
   CPU.)
3. O worker precisa do mesmo check (o prefill espelhado dele também
   continua com partials stale — o run 6 mostra o worker falhando depois).

### 3.2 [CRÍTICO] Cap `max_recv_wr = 64` vs pré-post: prefill > 48 tokens quebra o gate 1 sem fallback

**Onde:** `ds4_tp.c:836` (`qia.cap.max_recv_wr = 64`), janela armada no
setup (`tp_rdma_register_and_exchange` → 16 recv WRs para DS4F,
vec_bytes = 16384 = MAX_MSG → 1 WR/gate) e
`tp_rdma_big_gate_post_first_recvs` (1239) postando
`C = min(ceil(bytes/16384), 64)` recvs ANTES do drain.

**Aritmética (verificada):**
- Outstanding máximo permitido = 64. Janela = 16. Restam C ≤ 48 →
  **bytes ≤ 768 KiB**.
- Gate FFN troca `n_tokens × 16 KiB` → **n_tokens ≤ 48**.
- Gate ATTN troca `ceil(n_tokens/2) × 16 KiB` → n_tokens ≤ 96.
- Com `bytes > 768 KiB`, `ibv_post_recv` falha (ENOMEM) →
  `tp_rdma_big_gate_post_first_recvs` retorna 0 →
  `ds4_tp_big_gate_exchange` **`return 0` imediato, sem status sync e sem
  fallback TCP** (linha ~1945-1947).

**Consequência:** o prompt de teste (4 tokens) passa (C=4, 16+4=20 ≤ 64);
qualquer prefill real (o plano mira chunks de 512–1024 tokens: C = 512–1024)
falha o gate 1 instantaneamente — e com o item 3.1, ainda cascateia.

**Fix proposto:**
1. `max_recv_wr ≥ WINDOW×chunks_per_gate + payload_chunks_max` — para
   chunks de 1024 tokens no gate FFN: 16 + 1024 ≈ 1040; o QP precisa de
   ~1100+ recv WRs (mlx5 aceita; alocar também CQ maior que 512).
2. **E** o fallback em falha de `post_first_recvs` (3.4): nunca retornar 0
   antes do sync; cair no TCP bounded.
3. Cobrir no `test_vk_tp`: um big gate com bytes > 768 KiB (vec_bytes
   16 KiB e ≥ 64 linhas) para pegar a regressão localmente.

### 3.3 [CRÍTICO] Invariante de tempo violado: spin 52 s < header 60 s + exchange 35 s

**Onde:** `ds4_vulkan.c:355` (spin bound 6.5M ≈ 52 s) vs
`ds4_tp.c` big/batch gate: header handshake com `DS4_TP_HEADER_TIMEOUT=60 s`
(próprio) + exchange deadline 35 s ancorado no FIM do header.

**Pior caso legítimo:** skew do worker 10–15 s (medido; cache de pipelines
112440 vs 450064 B → primeiro prefill compila muito mais shaders). Header
absorve o skew (até 60 s) + round 20 s + sync 15 s = até **95 s** > 52 s.
O spin do GPU (lançado quando o GPU chega no gate, ANTES do header
completar) sai no bound com partials stale **enquanto o exchange ainda
está rodando legalmente** — é a assinatura exata do run 5, reintroduzida
pelo próprio `fd56aea` (o header timeout separado quebrou o invariante
"spin > tudo" que o `abf8f13` havia estabelecido para round+sync).

**Fix proposto:**
1. Reduzir `DS4_TP_HEADER_TIMEOUT` para caber no invariante:
   header ≤ spin_bound − (gate + status) = 52 − 35 = **17 s**, e tratar o
   skew na fonte (warm-up do cache de pipelines do worker: um prefill local
   antes do par — já recomendado na pendência 2 do audit anterior); OU
2. Não armar o spin do GPU antes do header handshake completar (exige o
   service thread sinalizar o GPU depois do header — quebra a simetria
   atual kick→arrival→spin, mais invasivo); OU
3. Combinar com 3.1: mesmo que o spin saia antes, o abort imediato do
   prefill (check por camada) impede a cascata — necessário de qualquer
   forma, mas sozinho não evita o gate falhar quando a rede está saudável.
- O comentário do shader (`vk_tp_spin.comp`) ainda diz "Default 5,000,000
  probes (~40 s)" — desatualizado (código: 6.5M).

### 3.4 [ALTO] Retornos precoces antes do status sync → falha assimétrica sem fallback

**Onde:** `ds4_tp_big_gate_exchange` (e o caminho batch): 
```c
if (!tp_rdma_big_gate_post_first_recvs(tp, in, bytes)) return 0;   /* ~1945 */
if (!tp_rdma_drain_decode_window(tp)) return 0;                    /* ~1947 */
```
Se qualquer um falhar (3.2 é um gatilho garantido; drain timeout de 20 s é
outro), o exchange retorna 0 **sem escrever o status byte e sem TCP
fallback**. O peer, que pode estar no round ou no sync, fica pendurado até
os deadlines dele (bounded, ok) — mas **este lado já voltou para o engine
com "gate falhou" e, sem o check do 3.1, segue o prefill sozinho** com
partials stale → cascata unilateral (o run 7 teve exatamente esse formato,
via guard).

**Fix:** tratar esses dois pontos como `round_ok = 0` e cair no fluxo
normal: `tp_rdma_status_sync(0)` + fallback TCP bounded — o sync com
`my_ok=0` é justamente o mecanismo simétrico já implementado para isso.
(Se o QP estiver quebrado de verdade, o sync/TCP também falham — mas de
forma simétrica e bounded, e o check do 3.1 aborta o run.)

### 3.5 [ALTO] Drain conta WCs de recv do round → round timeout espúrio

**Onde:** `tp_rdma_drain_decode_window` (`ds4_tp.c` ~1139): o loop conta
`recv_done++` para **todo** WC de RECV — inclusive os recvs do round
pré-postados (wr_id com tag BULK). Durante o skew do gate 1, o worker
completa o drain instantaneamente (janela já preenchida pelos dummy sends
do líder) e posta os round sends µs depois; se o último `ibv_poll_cq` do
drain do líder pegar os WCs do round no mesmo batch, eles são consumidos e
**o round subsequente nunca os vê** → 20 s de timeout → sync → fallback →
deadline de 35 s exaurido → gate falha limpo (e 3.1 decide se cascateia).

**Fix:** no drain, contar em `recv_done` apenas WCs SEM a tag BULK, e
creditar os WCs BULK consumidos ao round (ex. `r->bulk_recvs_preconsumed`),
ou simplesmente não pollar o CQ do round antes de um sync explícito.

### 3.6 [ALTO] Corrida multi-round para payloads > 1 MiB (rounds 2+)

**Onde:** `tp_rdma_big_gate_exchange` (1296): o round 1 usa os recvs
pré-postados; rounds 2+ postam seus recvs **depois do round anterior
completar localmente**. Se o peer completar o round N antes de nós, os
sends do round N+1 dele chegam com nossos recvs ainda não postados — UC
dropa silenciosamente. É a MESMA classe de corrida do run 6, um round
depois. Hoje mascarada pelo cap 3.2 (nunca chega ao round 2 com payload
válido); **vai reaparecer assim que 3.2 for corrigido**.

**Fix:** pré-postar recvs de TODOS os rounds (exige `max_recv_wr` do
tamanho do payload — casar com o fix 3.2), ou sincronizar cada round com o
próprio status byte, ou reduzir `DS4_TP_RDMA_BULK_SLOTS`/fazer rounds de
tamanho fixo com ack por round no TCP fallback (RDMA em UC sem PFC
provavelmente continuará caindo no fallback de qualquer forma — ver 3.9).

### 3.7 [MÉDIO] O kernel que gera o fault não foi identificado

Todos os kernels MoE (pair/sum6 e variantes OT-3/AB/LS) têm bounds check
com `tp_base/tp_count` + `ne02` — ids do peer são pulados, endereço nunca
dereferenciado fora da faixa owned. Os demais leitores do mapa de modelo no
grafo de prefill DS4F (matvecs, shared expert, router, indexer, compressor,
rope, HC) usam offsets **estáticos** — não explicam um read a ~184 KiB
dentro do gap. O endereço determinístico (±1 página entre runs 6/7, mesmo
seed 42/prompt) indica offset derivado de dado.

**Hipóteses em aberto:** (a) kernel não auditado com endereçamento
id/row-dependente no caminho de atenção misto/indexer; (b) leitura ocorrida
enquanto `g_tp_split_world != 2` (suspend) em algum caminho que o par
alcance; (c) vista/tensor com endereço calculado sobre o layout FULL do
modelo onde o layout é sharded. **Recomendação: instrumentar o próximo run**
(ring dump/IB do fault no `journalctl`/dmesg com mais linhas, `RADV_DEBUG=hang`,
ou um build debug que loga push-constants por dispatch) **em vez de mais
runs às cegas** — com os span dumps dos dois lados, um fault FORA de gap
mudaria a conclusão (seria bug real de compressor).

### 3.8 [MÉDIO] `hello` não valida `ctx_size` — `peer_ctx` é armazenado e nunca usado

`tp_hello_exchange` valida gguf/model/expert_percent mas NÃO ctx_size
(`ds4_tp.c:1467`); `ds4_tp_peer_ctx()` não tem chamador. A divergência
512 vs 32768 dos runs 3/5 passou silenciosa. Se um dia o prompt exceder o
ctx de um lado, os dois nós podem tomar caminhos de chunking de prefill
diferentes (limiares como `n_tokens > 2048`, split_commands) → contagem de
gates diferente → deadlock/desync. **Fix:** validar no hello como os
demais campos (ou remover o campo).

### 3.9 [MÉDIO] UC em link direto sem PFC: o RDMA nunca completou UM round

Runs: 0/11, 0/11, 6/11, 4/11, 0/11 — nenhum round RDMA completou no par
inteiro. O fallback TCP cobre, mas todo o caminho RDMA é peso morto neste
fabric: UC sem PFC dropa em rajada (os bulk rounds de 256 KB–1 MiB estouram
o buffering do switch/HCA). **Recomendação:** medir PFC/ECN
(`ethtool -S … pfc`, já na pendência 5 do audit anterior), e/ou considerar
(a) round com ack por chunk (transforma perda em retry explícito), (b)
rodar direto em TCP para o bring-up de correção (o par já prova que TCP
funciona no loopback do teste), (c) revisitar RC quando o kernel permitir.

### 3.10 [BAIXO] Itens menores de qualidade/código

- `tp_wc_status_str` imprime "wc status N" sem resolver o nome do status
  (`ds4_tp.c:982`) — diagnóstico pobre nos completions com erro.
- Comentário do `vk_tp_spin.comp` diz default 5M probes (~40 s); código
  usa 6.5M (~52 s) — atualizar.
- `worker-run6.log` preservado contém SÓ o span dump (132 linhas); a parte
  operacional do log do worker existe apenas como citações no
  `AUDIT-2026-08-15-2node.md` §4.2 — preservar o log completo.
- Tabela de runs do audit anterior atribui run 6 a `fd56aea` (errado, ver
  §2.1) — corrigir.
- `DS4_TP_GATE_TIMEOUT` (env) vs constante `DS4_TP_GATE_TIMEOUT_SEC` —
  naming inconsistente (documentar no README/comentário do §7.19).

---

## 4. O que está CORRETO (validado nesta auditoria)

1. **Resolução dos faults nos gaps** — reproduzi de forma independente
   (script): todos os 6 endereços caem em gaps entre spans importados
   (448 KiB líder / 1.6 MiB worker), todos leitura, determinísticos.
   Compressor inocentado nos dois nós. ✓
2. **Análise do run 5 (§7.21)** — o mecanismo do desync de 1 byte
   (sync deadline vs round de 20 s do peer) bate com o trace do código do
   `25108fd`; o fix `abf8f13` (deadline absoluto + I/O TCP bounded) fecha o
   mecanismo. ✓
3. **`fd56aea` (a)** — a corrida de recv-post do run 6 é real e a ordem
   FIFO proposta (window recvs → round recvs → dummy sends → round sends)
   é correta **para o primeiro round**; o pré-post antes do drain fecha a
   corrida do gate 1. ✓
4. **`c1d7e8d`** — a remoção do guard `recv_window_active` é correta: ele
   rodava antes do drain, quando a janela está armada por construção
   (§7.20). O run 7 é explicado pelo guard. ✓
5. **Maquinaria de gates Vulkan** — flag-word arrival (com tag para
   batch), release words separadas por tipo (row/batch), seqs monotônicos,
   barrier antes do fill, release escrita mesmo em falha (para o drain),
   queue com mutex — som consistentes; nenhuma condição de corrida de
   memória encontrada na troca CPU↔GPU. ✓
6. **Checks de abort no decode** (4 pontos) — presentes e desbloqueados
   para `DS4_VULKAN_BUILD` pelo `abf8f13`. ✓
7. **Bounds checks TP-EP nos kernels MoE** (todas as 6 variantes) — ids
   fora da faixa owned são pulados; sem fault via MoE garbage. ✓
8. **Protocolo de fallback simétrico** (status byte + ack antes do TCP) —
   desenho correto; o ack protege o payload; os 4 passos são
   deadline-bounded. ✓
9. **test_vk_tp** — cobre row gates em TCP/RDMA loopback + fallback
   assimétrico (`DS4_TP_TEST_RDMA_FAIL`) — exatamente o cenário de perda
   direcional do par. ✓ (mas não cobre o cap 3.2, ver recomendação).

---

## 5. Recomendações priorizadas (ordem de execução)

| # | Ação | Bloqueia |
|---|---|---|
| 1 | **Check de `ds4_gpu_tp_failed()` no loop de prefill** (e GLM/worker) — item 3.1. Sem isso, NENHUM outro fix impede o fault em cascata quando um gate falha. | tudo |
| 2 | **Dimensionar o QP** (`max_recv_wr`/CQ) para janela + payload real e tratar falha de `post_first_recvs` com sync+fallback (3.2 + 3.4). | qualquer prefill > 48 tokens |
| 3 | **Fechar o invariante de tempo** (3.3): header timeout ≤ 17 s OU warm-up do pipeline cache do worker (prefill local antes do par) OU abort via item 1 como segunda linha. | estabilidade do gate 1 |
| 4 | Corrigir a contagem de WCs do drain (3.5) e o multi-round (3.6) junto com o item 2 (mesmo arquivo, mesma lógica de recvs). | prefill grande em RDMA |
| 5 | Validar `ctx_size` no hello (3.8); corrigir tabela do audit anterior (2.1); preservar logs completos do worker (3.10). | higiene |
| 6 | Instrumentar o próximo run para atribuir o kernel do fault (3.7) — só rodar o par depois dos itens 1–4, senão o run só re-provará a cascata. | diagnóstico final |
| 7 | PFC/ECN no link ou decisão de rodar o bring-up em TCP puro (3.9). | decisão de transporte |

**Previsão para o próximo run do par com `c1d7e8d` + item 1:** gate 1 do
prefill de 4 tokens deve completar (RDMA, 32/64 KiB cabem no cap; ou TCP
fallback bounded). Se o gate falhar, o run aborta LIMPO na camada 0 (sem
fault, sem device lost). **Sem o item 1, o run 8 repetirá o run 7** (falha
limpa → cascata → fault no gap → device lost), só que mais rápido.

---

## 6. Anexo A — aritmética do cap (referência)

```
vec_bytes (DS4F)            = 4096 × 4 = 16384 B = DS4_TP_RDMA_MAX_MSG
chunks_per_gate             = 1
janela de decode (setup)    = 16 gates × 1 = 16 recv WRs
qia.cap.max_recv_wr         = 64
pré-post round (big gate)   = C = ceil(bytes/16384), máx 64
16 + C ≤ 64  ⇒  C ≤ 48  ⇒  bytes ≤ 786432 B (768 KiB)
gate FFN  bytes = n_tokens × 16 KiB  ⇒  n_tokens ≤ 48
gate ATTN bytes = ceil(n_tokens/2) × 16 KiB  ⇒  n_tokens ≤ 96
prefill 1024 tokens (alvo)  = 16 + 1024 = 1040 > 64  ⇒  post_recv ENOMEM
```

## 7. Anexo B — invariante de tempo (referência)

```
spin bound (GPU)      = 6.5M probes × ~8 µs ≈ 52 s   (< watchdog 60 s ✓)
exchange (round+sync+TCP) = gate 20 s + status 15 s = 35 s
header handshake (separado desde fd56aea) = até 60 s
pior caso legítimo = 60 + 35 = 95 s  >  52 s  ✗ VIOLADO
invariante correto: header + 35 s < spin bound, ou abort do grafo no
primeiro sinal de falha (item 3.1) como rede de segurança.
```

---

*Auditoria gerada em 2026-08-15 sobre HEAD `c1d7e8d`; evidências em
`LOGS-2NODE-2026-08-15/`, `LOGS-2NODE-2026-08-14/`,
`AUDIT-2026-08-15-2node.md`, `plan.md` §7.18–§7.22.*
