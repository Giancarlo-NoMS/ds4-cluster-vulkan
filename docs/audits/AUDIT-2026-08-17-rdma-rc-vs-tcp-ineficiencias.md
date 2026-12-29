# AUDITORIA — Onde estão as ineficiências do caminho RDMA (linha a linha)

> **Para auditoria.** Continuação direta de `AUDIT-2026-08-17-rdma-rc-vs-tcp-latency.md`
> (que fechou o *mecanismo* macro: RDMA-RC 0.268 ms × TCP 0.173 ms por exchange,
> +55%). Este documento **abre o código do transporte** (`ds4_tp.c`, caminho de
> serviço em `ds4_vulkan.c`), enumera **todas** as ineficiências do caminho RDMA
> com referências `arquivo:linha`, reprocessa os logs de evidência (incluindo
> percentis que a audit pai não tinha) e propõe o roteiro de correção (F1–F6)
> com as restrições de segurança que **não podem** ser quebradas (§5). Nenhuma
> linha de código foi alterada — documento-base para a correção futura.

---

## 0. Resumo executivo

| # | Ineficiência | Onde (arquivo:linha) | Custo/gate (decode) | Severidade |
|---|---|---|---|---|
| **N1** | Status sync two-phase incondicional: 4 mensagens TCP de 1 byte = **2 RTTs completos** no `data_fd`, pagos **mesmo no sucesso**, depois do round RDMA | `ds4_tp.c:1940-1968` (chamada), `ds4_tp.c:1910-1925` (impl), `ds4_tp.c:1895-1908` (leitura) | **~95 µs** (bate exato com o Δ medido 0.2684−0.1729 = 0.0955 ms) | **Dominante** |
| **N2** | `poll()` antes de CADA mensagem do sync (e antes do `writev` TCP): 8 syscalls por sync, sendo 2 polls de `POLLOUT` que retornam imediato (buffers de 4 MB sempre aptos a aceitar 1 byte) | `ds4_tp.c:330-343` (`tp_io_wait`), `ds4_tp.c:345-364` (`tp_write_full_dl`), `ds4_tp.c:1895` | ~5–15 µs (syscalls + setup) | Média |
| **N3** | `getenv()` por gate no caminho quente (trace, timeouts): varredura linear de `environ` 3–4× por gate | `ds4_tp.c:1175`, `ds4_tp.c:291-294`, `ds4_tp.c:1957`; `ds4_vulkan.c:599` e `:639` (service thread) | ~1–4 µs | Baixa (grátis de arrumar) |
| **N4** | Trace de row gate **não separa round × sync** — impossível decompor os 0.268 ms sem re-instrumentar (os big gates já separam: `round=%d sync=%d`) | `ds4_tp.c:1174-1178` (só imprime want_slot), `ds4_vulkan.c:599-643` | cego de medição | Média (bloqueia validação de F1) |
| **N5** | (estrutural, ambos os transportes) Serialização lockstep por gate: kick = `vkQueueSubmit` por gate, arrival = `vkWaitSemaphores` por gate, release = `vkSignalSemaphore` + wake de thread; **GPU ociosa durante o exchange** (o combine espera `signal_tl`) | `ds4_vulkan.c:743+` (`ds4_vk_gate_kick`), `ds4_vulkan.c:547-697` (service thread) | ~0.95–0.98 ms de `arrival_wait` médio por gate (mesmo valor nos dois braços — não é o delta RDMA/TCP) | Estrutural (é o teto de t/s, §6) |
| N6 | Itens que **parecem** ineficiências mas estão OK (não mexer): send sinalizado por gate, busy-poll de CQ sem comp-channel, mutex por gate, 1 `ibv_post_recv`/gate (slide da janela), `MSG_PEEK` a cada 16k polls | ver §3/N6 | ~0 | — |

**Conclusão:** o caminho RDMA de sucesso hoje é `round_RDMA(µs…dezenas de µs) +
2×RTT_TCP + 8 syscalls`, versus o TCP que é `1×RTT_TCP + cópia + clflush`. O wire
RDMA (16 KB ≈ 5 µs de serialização @25GbE + ~10–20 µs de HCA/CQ) é ~3–5× mais
rápido que o RTT TCP do par (~48 µs) — **toda a vantagem é consumida pelo sync**.
Corrigido N1 (+N2/N3), a projeção realista é **~50–100 µs/exchange** (p50-governado),
colocando o RDMA abaixo do TCP em ~2× — e o t/s do decode deve ficar ~paridade a
+1%, pois o passo não é wire-bound (audit pai §4; ver §6 daqui).

---

## 1. Metodologia

1. Leitura completa do caminho de dados: `ds4_tp_gate_exchange` (row/decode),
   `ds4_tp_batch_gate_exchange` / `ds4_tp_big_gate_exchange` (prefill),
   `tp_rdma_gate_exchange` (round), `tp_rdma_status_sync`/`tp_rdma_status_read`
   (sync), helpers de socket (`tp_io_wait`/`tp_write_full_dl`/`tp_read_full_dl`),
   e o consumidor no engine (`ds4_vulkan.c` service thread + `ds4.c:58455-58464`
   callbacks de exchange).
2. Reprocessamento dos logs de evidência da audit pai
   (`log/evidence-fase6-2026-08-17/{postfix-tcp,rc-validated}/worker-*.log`)
   pareando as duas linhas de trace por `seq` (chegada × exchange), agora com
   **percentis** (a audit pai só tinha média/máx).

### 1.1 Evidência reprocessada (602 row gates, worker, mesmos arquivos da audit pai)

| Métrica exchange/gate | TCP | RDMA-RC | Δ |
|---|---|---|---|
| p50 | **0.100 ms** | **0.200 ms** | +0.100 |
| p90 | 0.500 | 0.600 | +0.100 |
| p99 | 0.700 | 0.800 | +0.100 |
| máx | 0.900 | 1.300 | +0.400 |
| média | 0.1729 | 0.2684 | **+0.0955** |
| soma/token (÷86) | 14.9 ms | 23.1 ms | +8.2 ms |
| arrival_wait médio | 0.953 ms | 0.978 ms | ~0 (idem ambos) |

O Δ é **quase constante em todo o corpo da distribuição** (p50–p99: +0.100 ms) —
assinatura de um custo fixo aditivo por gate, não de contenção variável. Isso é
exatamente o que o modelo do sync prediz: `2×RTT(~48 µs) + syscalls ≈ 95-100 µs`.
A cauda (p99/máx) é skew de chegada dos dois GPUs (presente nos dois braços).

Comando de reprodução (por braço):

```bash
awk '/rows=0 seq=[0-9]+ big=0/ {match($0,/seq=[0-9]+/); s=substr($0,RSTART+4,RLENGTH-4); row[s]=1}
     /exchange=/ {match($0,/seq=[0-9]+/); s=substr($0,RSTART+4,RLENGTH-4);
       if (s in row) {match($0,/exchange=[0-9.]+/); print substr($0,RSTART+9,RLENGTH-9)+0}}' \
  log/evidence-fase6-2026-08-17/rc-validated/worker-rdma-rc.log | sort -n | \
  awk '{a[NR]=$1; s+=$1} END {printf "n=%d p50=%.3f p90=%.3f p99=%.3f max=%.3f avg=%.4f\n", NR, a[int(NR*0.5)], a[int(NR*0.9)], a[int(NR*0.99)], a[NR], s/NR}'
```

---

## 2. O caminho por gate, com custos (onde cada microssegundo vai)

### 2.1 Fluxo de um row gate RDMA-RC de sucesso (decode)

```
engine (encode thread)                service thread (ds4_vulkan.c:547)         peer
---------------------                ------------------------------------       ----
encode batch A (parciais)
ds4_gpu_tp_gate_encode (vk:~860)
 └ ds4_vk_gate_kick()                 [acorda via condvar]
    vkQueueSubmit (batch A)  ───────► vkWaitSemaphores(arrival_tl)   [~1 ms
                                      t1: trace exchange= start        médio,
                                      ds4_tp_gate_exchange(tp,l,g,seq) inclui
                                      │  (ds4_tp.c:1940)                espera
                                      │                                 do GPU
                                      ├─ tp_rdma_gate_exchange (1171)   local]
                                      │   mutex (uncontended, ~ns)
                                      │   ibv_post_send 16KB sinalizado (1205)
                                      │   spin ibv_poll_cq até recv_done≥seq (1217)
                                      │      ┄┄┄ espera peer + wire ┄┄┄ ──────►
                                      │      ◄────────── 16 KB SEND ◄──────────
                                      │   ibv_post_recv slide janela (+1) (1230)
                                      │   [round ≈ dezenas de µs p50]
                                      ├─ tp_rdma_status_sync (1910)    ◄── sync ─►
                                      │   1. poll(POLLOUT)+send(1B) my_ok=1
                                      │   2. poll(POLLIN)+read(1B)  in=1     ~RTT
                                      │   3. poll(POLLOUT)+send(1B) echo=1
                                      │   4. poll(POLLIN)+read(1B)  ack=1    ~RTT
                                      │   [≈ 95 µs = 2 RTT + 8 syscalls]
                                      └─ return ok
                                      vkSignalSemaphore(signal_tl) ──► GPU roda
encode/submit batch B (combine,        o combine (estava bloqueado no signal_tl)
  espera signal_tl)
```

Custo contábil por gate de sucesso (RDMA): **1 `vkQueueSubmit` + 1 wake de
condvar + 1 `vkWaitSemaphores` + 1 `vkSignalSemaphore` + ~4 chamadas verbs +
2 RTT TCP + 8 syscalls + N3**. Do TCP: o mesmo esqueleto de serviço, mas o
exchange = `poll+writev(header+16KB)` + `poll+read(header)` + `poll+read(16KB)`
+ `tp_flush_range` (256×`_mm_clflush` + `_mm_sfence`, `ds4_tp.c:389-400`) ≈
1 RTT + cópias + flush.

### 2.2 Por que o sync existe (o que NÃO quebrar) — §7.20/§7.21

O sync two-phase foi desenhado para a **transição de fallback RDMA→TCP**:

1. **Status (msgs 1–2):** cada lado informa o resultado do SEU round. Se só um
   lado falhou, ambos devem cair para TCP (senão um lê RDMA e outro lê TCP →
   desync). O round de um lado só é visível ao outro via essa mensagem — o
   sucesso do MEU round não implica nada sobre o do peer (o peer pode ter
   falhado o `ibv_post_send` localmente com a wire sã, por exemplo).
2. **Echo+ack (msgs 3–4):** garantem que o peer TERMINOU a leitura do status
   antes de qualquer lado escrever payload TCP — o 1º byte do header de
   fallback seria consumido por um `read` de status pendente (desync observado
   2026-08-14; run 5 §7.21). O ack só é **necessário antes de payload TCP**.

`DS4_TP_RDMA_FAIL=1` força `my_ok=0` após um round bom (hook de teste do
fallback, `ds4_tp.c:1964`) — qualquer redesign tem de mantê-lo funcional.

O sync aparece em **3 call sites**: row gate (`ds4_tp.c:1964`), batch gate
(`:2101`) e big gate (`:2232`). Correção em um só lugar (`tp_rdma_status_sync`
+ quem o chama) cobre os três.

---

## 3. Inventário detalhado das ineficiências

### N1 — Status sync two-phase incondicional (dominante) — ~95 µs/gate

- **Onde:** `ds4_tp.c:1957-1968` (row), `:2096-2101` (batch), `:2226-2232`
  (big); implementação `tp_rdma_status_sync` (`:1910-1925`) +
  `tp_rdma_status_read` (`:1895-1908`).
- **O quê:** comentário do próprio código diz "Unconditional sync … runs EVEN
  when the round failed" — na prática ele também roda **sempre no sucesso**,
  que é 100% dos gates de uma sessão sadia (602/602 nos logs). São 4 mensagens
  de 1 byte = 2 RTTs TCP (~48 µs cada no link direto) + 8 syscalls (N2).
- **Evidência:** Δ médio +0.0955 ms ≈ 2×RTT; Δ p50–p99 constante +0.100 ms
  (custo fixo). Projeção §8 da audit anterior (20–60 µs/exchange) assumia
  sync ≈ 0 — foi isso que "não bateu".
- **Correção:** ver F1 (piggyback/abort, 0 RTT no sucesso) e F2 (meia-medida
  segura, 2→1 RTT). Estimativa pós-F1: exchange ≈ round puro ≈ 50–100 µs.

### N2 — `poll()` antes de cada mensagem (syscalls demais no sync) — ~5–15 µs/gate

- **Onde:** `tp_io_wait` (`ds4_tp.c:330-343`) é chamado por `tp_write_full_dl`
  (`:345`) **antes de cada `send`**, inclusive de 1 byte num socket com
  `SO_SNDBUF` de 4 MB (`tp_socket_tune`, `:402-413`) — o `POLLOUT` sempre vem
  pronto: 1 syscall puro de overhead por mensagem. Idem no caminho TCP
  (`tp_io_wait(POLLOUT)` antes do `writev`, `ds4_tp.c:1987`).
- **O quê:** sync = 4 msgs × (poll + send/read) = 8 syscalls; fast-path
  correto = tentar `send()`/`recv(MSG_DONTWAIT)` direto e só pollar em
  `EAGAIN` (deadline permanece no caminho lento).
- **Nota:** `TCP_NODELAY` já está setado (`:408`) — não há armadilha de
  delayed-ACK/Nagle no padrão write-read-write-read de 1 byte; o custo é só
  RTT + syscall.
- **Correção:** F3.

### N3 — `getenv()` no caminho quente — ~1–4 µs/gate

- **Onde:** `tp_rdma_gate_exchange` (`ds4_tp.c:1174-1178`: `getenv("DS4_TP_GATE_TRACE")`
  por gate); `tp_status_timeout_sec()` (`:291`) chamado por gate ao montar o
  deadline (`:1957`); `ds4_vulkan.c` service thread consulta
  `getenv("DS4_TP_GATE_TRACE")` **duas vezes por gate** (`:599` e `:639`) e
  `getenv("DS4_TP_GATE_PROFILE")` por iteração (`:547`). `getenv` é
  varredura linear de `environ` (µs com ambiente grande; custa mais que o
  próprio `ibv_post_send`).
- **Contraste:** `rdma_fail_test` já é cacheado no hello (`:1744`) — o padrão
  correto existe no mesmo arquivo.
- **Correção:** F4 (trivial): cache em `static` inicializada uma vez (ou no
  `ds4_tp_create`/init do service thread).

### N4 — Cegueira de medição: row gate não separa round × sync

- **Onde:** o trace do row gate (`ds4_tp.c:1174-1178`) imprime só
  `want_slot`; o trace do service (`ds4_vulkan.c:599-602` e `:638-643`)
  imprime `arrival_wait` e `exchange` agregados. Os big gates já imprimem
  `rdma round=%d sync=%d ok=%d` separadamente (`ds4_tp.c:2236-2243`).
- **Por que importa:** sem decompor `round` × `sync` × `misc` não há como
  validar F1/F2 in loco nem explicar o resíduo (~0.17 ms de round aparente
  médio inclui skew do peer — hoje é inferência, não medida).
- **Correção:** F5 — medir `t(round)` e `t(sync)` dentro de
  `ds4_tp_gate_exchange` e incluir no trace (`round=%.3fms sync=%.3fms`),
  mesmo formato dos big gates.

### N5 — Serialização estrutural por gate (o teto de t/s — NÃO é o delta RDMA/TCP)

- **Onde:** `ds4_vulkan.c:743+` (`ds4_vk_gate_kick`: **um `vkQueueSubmit` por
  gate** — cada kick termina seu próprio batch no design stream-ordered),
  `:547-697` (service thread: condvar wake + `vkWaitSemaphores` arrival +
  `vkSignalSemaphore` release por gate), `ds4_tp.c` sync (N1).
- **O quê:** com gates stream-ordered, o combine do gate k só roda depois do
  exchange k ⇒ **GPU ociosa durante cada exchange**; 86 gates/token ×
  (arrival + exchange + maquinário). O `arrival_wait` médio ~0.95–0.98 ms
  (idêntico nos dois braços) mostra que o passo de ~104 ms é dominado por
  GPU/encode/skew — o wire é 14–23 ms. Trocar transporte NÃO mexe no teto
  (audit pai §1 conclusão 2, §4).
- **Correção:** só depois de F1+F5 (perfil por token, pendência §7.1 da audit
  pai): reduzir gates/token (fundir os 2 gates/camada onde a dependência
  permitir — ATTN e FFN da MESMA camada são sequenciais, fusão não é trivial),
  comprimir o maquinário por gate, ou overlap. Fora do escopo deste doc —
  documentado para o roteiro.

### N6 — Falsos positivos (não mexer; registrado para futuras auditorias)

| Item | Onde | Por que está OK |
|---|---|---|
| `IBV_SEND_SIGNALED` por send de 16 KB | `:1205` | contabiliza `send_outstanding`; 1 CQE/gate é nada |
| Busy-poll `ibv_poll_cq` sem comp-channel | `:1217-1230` | é o modo de MENOR latência (o comp-channel adicionaria IRQ/wakeup); `tp_peer_closed` (`:419`, `recv MSG_PEEK`) só a cada 16384 iterações |
| `pthread_mutex` por gate (`post_lock`) | `:1185/1232` | uncontended (~20 ns); protege drain/bulk transitions |
| 1 `ibv_post_recv` extra por gate (slide da janela) | `:1230` | desenho da janela deslizante; ~1–2 µs |
| `max_inline_data=0` / `r->max_inline` morto | `:178, :915, :922` | irrelevante p/ mensagens de 16 KB (inline típico ≤ 240 B); se F1 criar mensagens de controle pequenas, aí sim reabrir (hoje é campo morto, cosmético) |
| `tp_flush_range` (256 clflush) só no TCP | `:389-400` | correto: NIC DMA escreve o L2; flush seria desperdício no RDMA |

---

## 4. Modelo de custo (validado pelos números)

```
gate_TCP   ≈ syscalls(poll+writev + poll+read + poll+read) + 1×RTT + copy16KB + clflush256
           ≈ 173 µs (medido; p50 100 µs)
gate_RDMA  ≈ verbs(post_send + poll_cq + post_recv) + espera_peer/wire + 2×RTT + 8 syscalls
           ≈ 268 µs (medido; p50 200 µs)
Δ          ≈ 2×RTT(~48 µs) + Δsyscalls ≈ 95-100 µs  ✓ (Δ p50–p99 constante)
pós-F1     ≈ verbs + espera_peer/wire + ~2 syscalls  ≈ 50–100 µs esperado
             (p50-governado; cauda continua sendo skew dos GPUs, não wire)
```

Projeção conservadora pós-F1: soma de exchanges 23.1 → **~4–9 ms/token**
(86 gates × 50–100 µs), abaixo dos 14.9 ms do TCP. Impacto em t/s: pequeno
(~+0–1%; passo não é wire-bound — audit pai §4.1), mas o RDMA volta a ser
estritamente melhor que o TCP e o caminho fica limpo para N5.

---

## 5. Roteiro de correção proposto (F1–F6), em ordem

### F1 — Eliminar o sync do caminho de sucesso: status piggyback/abort (0 RTT)

**Alvo:** row/batch/big gates pagam **zero bytes TCP** quando o round RDMA
sucede; o handshake de status existe SÓ na falha.

Desenho (RC, que é o modo validado do par):

1. **Sucesso:** o completion do recv do seq (janela pré-armada) + o meu send
   aceitado ⇒ em RC a mensagem do peer chegou e a minha chegará (ou o QP
   erra). Ambos os lados prosseguem para o combine sem trocar nada. *A
   semântica que o sync cobria e o RC não* é a falha LOCAL do peer (ex.:
   `ibv_post_send` falha no peer com a wire sã) — coberta pelo item 2.
2. **Falha (abort byte):** o lado cujo round falhar escreve **1 byte ABORT**
   no `data_fd` imediatamente (não espera o peer). O loop de espera do CQ
   (`tp_rdma_gate_exchange:1216-1229`) passa a pollar o `data_fd` junto
   (poll de 0 ms na mesma cadence do `tp_peer_closed`, a cada 16k iterações —
   ou `poll(fd,0)` por iteração é barato demais p/ importar).
3. **Transição de fallback:** ao ver ABORT (ou timeout do round), ambos os
   lados executam o sync 4-mensagens **atual** (agora ele é barato porque só
   roda na falha) e então o payload TCP — preservando exatamente as
   invariantes §7.20/§7.21 (nenhum payload antes do ack).
4. **Negociação:** bit no hello (ex.: `rdma_status_mode` em
   `ds4_tp_hello_fixed`, `ds4_tp.c:73-95`, com bump de
   `DS4_TP_PROTOCOL_VERSION` ou default-off por env `DS4_TP_RDMA_PIGGYBACK=1`
   para o bring-up) — **par misto não pode desync**: se o peer não negocia o
   bit, cai no sync atual.
5. **UC (legado Thunderbolt):** mensagem dropada = recv nunca completa = cai
   no timeout → sync atual. Aceitável (UC já é caminho legado; RC é o modo do par).
6. Manter `DS4_TP_RDMA_FAIL=1` exercitando o caminho de abort (o hook passa a
   injetar o ABORT em vez do my_ok=0).

**Ganho esperado:** −95 µs/gate (N1 + metade de N2). Risco: médio (protocolo);
mitigado pela negociação + fallback preserved + o harness de correção que a
audit pai §3.4 já roda (tokens 8/8, signal_tl, zero colisão).

### F2 — Meia-medida segura ANTES de F1: 2 RTT → 1 RTT no sucesso (1 linha de regra)

Colapsar o sync quando **ambos** ok, com regra estritamente simétrica:

```c
/* dentro de tp_rdma_status_sync, após ler o status do peer: */
if (my_ok && in == 1) return 1;   /* nenhum payload TCP vai fluir:
                                     echo+ack são desnecessários */
/* caso contrário: as 4 mensagens atuais, sem mudança */
```

Prova de simetria (por que NÃO desincroniza): A lê `in = my_ok_B`; B lê
`in = my_ok_A`. Ambos pulam o echo **sse** `my_ok && in==1` — que ocorre sse
`my_ok_A == my_ok_B == 1`. Qualquer combinação com um falho ⇒ ambos executam
o 4-mensagens completo (o lado ok lê `in=0` → caminho completo; o lado falho
tem `my_ok=0` → caminho completo). O echo/ack — que existe só para ordenar o
payload TCP — nunca é omitido quando payload TCP pode existir.

**Ganho:** −~48 µs/gate com **zero mudança de wire format e zero negociação**
(mesma sequência de bytes no sucesso até a msg 2; um binário novo conversa com
um velho: o velho manda echo+ack que o novo… ⚠ **atenção**: par misto
novo×velho NO SUCESSO — o novo para após a msg 2 e o velho espera a msg 3
(echo). Então F2 também precisa de bit de negociação OU o velho precisa do
bit. Sem negociação, F2 só é seguro para pares com o mesmo binário — como o
par sempre roda binários idênticos (mesmo commit, audit pai §1), aceitável
com um `fprintf` de aviso, mas o correto é o bit no hello junto com F1.)

### F3 — Fast-path de socket sem poll prévio (aplica ao sync E ao TCP)

`tp_write_full_dl`/`tp_read_full_dl`: tentar `send()`/`recv(MSG_DONTWAIT)`
primeiro; só `tp_io_wait` em `EAGAIN`/`EWOULDTBLOCK` (deadline intacto no
caminho lento). Remove 2 syscalls do sync (F2) ou 4–6 (F1 abort path) e 1 do
`writev` TCP. Independente de F1/F2; pode entrar antes.

### F4 — Cachear os getenv do caminho quente

`static` por processo inicializada no primeiro uso (ou no `ds4_tp_create` /
spawn do service thread): `DS4_TP_GATE_TRACE`, `DS4_TP_GATE_PROFILE`,
`DS4_TP_STATUS_TIMEOUT`, `DS4_TP_HEADER_TIMEOUT`, `DS4_TP_RDMA_ROUND_TIMEOUT`.
Seguir o padrão do `rdma_fail_test` (`ds4_tp.c:1744`).

### F5 — Instrumentar round × sync no row gate (pré-requisito de validação)

No `ds4_tp_gate_exchange` RDMA (row): medir `t(round)`/`t(sync)` e imprimir no
trace existente do service thread (`ds4_vulkan.c:638-643`), formato dos big gates
(`ds4_tp.c:2236`). Depois: re-rodar o harness de 602 gates nos dois braços e
regenerar a tabela §1.1. Em seguida a pendência §7.1 da audit pai (perfil por
token `encode/execute/read`) para decidir N5.

### F6 — (depois de F1+F5) Atacar N5: serialização/gate count

Só com o perfil por token na mão. Candidatos na ordem de promessa:
comprimir o maquinário por gate (kick+arrival+release ≈ custo fixo × 86),
avaliar fusão ATTN+FFN por camada (dependências: FFN depende do combine do
ATTN — fusão exige reordenar o exchange, não trivial), e overlap prefetch
onde dados permitirem. **Expectativa realista: é aqui que mora o 1.5×, não no
wire** (audit pai §4/§7.4).

---

## 6. Ordem recomendada de execução e critérios de aceite

| Passo | Mudança | Aceite |
|---|---|---|
| 1 (F5) | instrumentação round/sync | trace mostra round e sync separados nos 602 gates |
| 2 (F3+F4) | syscalls fast-path + getenv cache | exchange TCP p50 ≤ 0.09 ms; RDMA p50 ≤ 0.17 ms; suíte tp verde |
| 3 (F2) | sync 1-RTT no sucesso (com bit hello) | RDMA exchange média ≤ ~0.21 ms; tokens 8/8 == solo; `DS4_TP_RDMA_FAIL=1` ainda cai p/ TCP corretamente |
| 4 (F1) | piggyback/abort | RDMA exchange média ≤ ~0.10 ms (p50 ≤ 0.07); soma/token ≤ ~9 ms; fallback simétrico preservado (testes de falha run-5 class); **RDMA ≤ TCP em TODA a distribuição** |
| 5 (F6) | serialização | decidir com perfil por token; meta 1.5× solo |

**Invariantes de segurança (todos os passos):** (a) spin bound > gate timeout +
status timeout (§7.20/21); (b) nenhum payload TCP antes do echo+ack na
transição de fallback; (c) par misto sem bit negociado ⇒ comportamento atual;
(d) `DS4_TP_RDMA_FAIL` continua exercitando o fallback; (e) os dois binários
do par no mesmo commit (como hoje).

---

## 7. Referências

- Audit pai (números, mecanismo, pendências): `AUDIT-2026-08-17-rdma-rc-vs-tcp-latency.md`
- Evidência: `log/evidence-fase6-2026-08-17/{postfix-tcp,rc-validated}/worker-*.log`
  (reprocessados aqui com percentis, §1.1)
- Código: `ds4_tp.c` (transporte; linhas citadas), `ds4_vulkan.c:365-861`
  (gates stream-ordered + service thread), `ds4.c:58455-58464` (callbacks),
  `vulkan/vk_setup.c:743+` (kick/submit por gate)
- Histórico dos invariantes: `AUDIT-2026-08-15-fase6-pair-status.md` §7.20-§7.22,
  `AUDIT-2026-08-15-fase6-stream-ordered.md` §5.2, comentários em
  `ds4_tp.c:1876-1908` (fallback coordenado) e `ds4_tp.c:930-1075` (QP setup RC/UC)
