# AUDITORIA — Par: RDMA-RC *mais lento* que TCP no decode (latência por exchange e t/s)

> **Para auditoria.** Sessão 2026-08-17 (pós-fechamento do bug 2, validação
> TCP e RDMA-RC no par). Observação empírica: no par 760M(leader)×780M(worker),
> no decode TP-EP, o transporte **RDMA-RC mede MAIS LENTO que o TCP** —
> tanto na latência por exchange (0.268 ms vs 0.173 ms, +55%) quanto no t/s
> (9.59 vs 9.70 t/s, −1.1%). Este documento fecha o **mecanismo** (um custo
> fixo de **2 RTTs de TCP** por gate no caminho RDMA que o TCP não paga) e
> deixa os números, a decomposição do passo e o caminho à frente.

---

## 0. Resumo executivo

| Item | Achado |
|---|---|
| Latência por exchange (decode, 602 gates) | **RDMA-RC 0.268 ms × TCP 0.173 ms** — RDMA **+0.0955 ms/gate (+55%)** |
| t/s decode (200 tok) | **RDMA-RC 9.59 × TCP 9.70 × solo 7.68** — RDMA ≈ TCP (−1.1%), ambos **1.25–1.26× solo** |
| Causa raiz | Todo gate RDMA paga `tp_rdma_status_sync()` = **4 mensagens TCP = 2 RTTs completos** no `data_fd`, **após** o round RDMA e mesmo no sucesso. O caminho TCP não tem sync (writev+readv do payload). Para 16 KB (1 mensagem RDMA, `DS4_TP_RDMA_MAX_MSG=16384`), o wire RDMA é µs ⇒ o sync de 2 RTTs domina e inverte o ganho. |
| Projeção §8 da audit anterior | **Não bateu.** Esperava RDMA ~20–60 µs/exchange e 12–12.5 t/s; medido 0.27 ms e 9.6 t/s (o mesmo do TCP). |
| Perf real | O par está a **~1.25× solo** (não 1.5×), e o decode **não é wire-bound**: o passo (~104 ms/token) é dominado por GPU serializada por rank + encode; as 86 trocas somam 15–23 ms. Trocar transporte não muda o teto. |
| Próximo | Remover/condicionar o sync do caminho de sucesso (o RC é confiável; o sync só é relevante na transição de fallback) + medir o perfil encode/execute por token para decidir onde cortar tempo no passo. |

---

## 1. O que a projeção (§8 da audit anterior) prometia vs o que medimos

A audit `AUDIT-2026-08-17-fase6-decode-gate-combine-wait.md` §8 projetou, para
pós-fix (86 exchanges reais por passo):

- TCP: ~86×(0.3–0.8 ms) ≈ 26–69 ms/passo ⇒ **~9–10 t/s** (vs 8.78 solo — ganho marginal);
- RDMA-RC: assumindo ~20–60 µs/exchange ⇒ **~12–12.5 t/s** — "o RC vira requisito para o alvo".

Medido no par (mesmo binário `b8d73d0…`, seed 42, ctx 512, TP-EP 60/40):

- Solo (referência fresca, 760M): **7.68 t/s** (130 ms/token);
- Par TCP: **9.70 t/s** (103 ms/token) = **1.26× solo**;
- Par RDMA-RC: **9.59 t/s** (104 ms/token) = **1.25× solo**.

Conclusões imediatas:
1. O ganho de RDMA sobre TCP é **nulo** (até levemente negativo) — o oposto da projeção.
2. O próprio TP-EP no decode está longe do alvo 1.5× (≈1.25×) — o comamos está na
   serialização das 86 trocas + trabalho GPU por rank + encode, **não no wire**.

---

## 2. O mecanismo: o sync two-phase de 2 RTTs TCP que todo gate RDMA paga

### 2.1 O caminho RDMA (row gate / decode) — `ds4_tp_gate_exchange` (ds4_tp.c:1908)

```c
if (tp->rdma_active) {
    const double deadline = tp_now_sec() + tp->gate_timeout_sec + tp_status_timeout_sec();
    const int round_ok = tp_rdma_gate_exchange(tp, layer, gate, seq);   /* (1) round RDMA */
    /* Unconditional sync: when the round failed, my_ok=0 still writes the
     * byte the peer is blocked reading — skipping it (via a short-circuit
     * &&) would feed the peer our TCP header instead. */
    const int sync_ok =
        tp_rdma_status_sync(tp, !tp->rdma_fail_test && round_ok, deadline); /* (2) sync */
    const int ok = round_ok && sync_ok;
    if (ok) return 1;
    tp_rdma_fall_back(tp, "row", seq);
}
```

Cada gate RDMA = **(1) round RDMA** (16 KB, 1 mensagem) **+ (2) sync TCP**.

### 2.2 O sync — `tp_rdma_status_sync` (ds4_tp.c:1910)

```c
static int tp_rdma_status_sync(ds4_tp *tp, int my_ok, double deadline) {
    const char out = my_ok ? 1 : 0;
    char in = 0, ack = 0;
    if (!tp_write_full_dl(tp->data_fd,   &out, 1, deadline)) return 0;   /* 1: escreve status */
    if (!tp_rdma_status_read(tp, &in,    deadline))        return 0;   /* 2: lê status do peer */
    if (!tp_write_full_dl(tp->data_fd,   &in, 1, deadline)) return 0;   /* 3: ecoa ack */
    if (!tp_rdma_status_read(tp, &ack,   deadline))        return 0;   /* 4: lê ack do peer  */
    return my_ok && in == 1;
}
```

São **4 mensagens de 1 byte sobre o socket TCP de dados** = **2 RTTs TCP completos**
(escreve-status → lê-peer → ecoa-ack → lê-ack), **por gate, sempre — inclusive
nos bem-sucedidos**.

### 2.3 O caminho TCP — sem sync (ds4_tp.c:1990+)

O fallback TCP é direto: `writev(header + 16 KB)` + `readv` do parcial do peer —
**1 troca de payload, sem handshake de status**. O header e o payload saem num
`writev` só (NODELAY não divide em dois segmentos), 16 KB cabem no buffer do
socket ⇒ sem deadlock.

### 2.4 O custo contábil por gate

- Gate RDMA: custo ≈ round_RDMA(µs) + **2×RTT_tcp(sync)**
- Gate TCP: custo ≈ 1×RTT_tcp(payload)
- O vetor decode é **exatamente 16 384 B = `DS4_TP_RDMA_MAX_MSG`** (1 mensagem
  RDMA; nada para amortizar). O wire RDMA de 16 KB é ~µs. ⇒ o sync de 2 RTTs
  domina e o RDMA fica **mais caro** que o TCP por exchange.

Medido: delta = 0.2684 − 0.1729 = **0.0955 ms ≈ 2 × RTT(~48 µs)** — bate com o
modelo (link direto 10.10.10.x, RTT TCP pequeno ~40–70 µs).

> Nota: a política de retry do RC (timeout 14 ≈ 135 ms, retry 7 — `e31ec94`)
> **não** adiciona latência no sucesso (não há perda sem PFC para acionar);
> o custo extra é 100% o sync two-phase.

---

## 3. Tabela de evidências

### 3.1 Latência por exchange — decode (602 gates; DS4_TP_GATE_TRACE; mesmo harness de correção; só o transporte muda)

| Métrica | TCP | RDMA-RC | Δ |
|---|---|---|---|
| média/exchange | **0.1729 ms** | **0.2684 ms** | **+0.0955 ms (+55%)** |
| máx/exchange | 0.90 ms | 1.30 ms | +0.40 ms |
| soma por passo (×86) | ≈ 14.9 ms | ≈ 23.1 ms | +8.2 ms |
| n | 602 | 602 | — |

*Fonte: `log/evidence-fase6-2026-08-17/postfix-tcp/worker-tcp.log` (TCP) e
`rc-validated/worker-rdma-rc.log` (RDMA-RC).*

### 3.2 t/s decode e prefill (CLI real, seed 42, ctx 512, TP-EP 60/40)

| Corrida | Prefill t/s | Generation (decode) t/s | Speedup decode vs solo |
|---|---|---|---|
| Solo (760M, mesmo binário) | 14.18 (348 tok) | **7.68** | 1.00× |
| Par TCP (sessão caiu p/ TCP) | 0.25* (2 tok) | **9.70** | 1.26× |
| Par RDMA-RC (wire RC) | — (worker morto) | **9.59** | 1.25× |

* O "prefill 0.25 t/s" de 2 tokens inclui load/arena/setup — irrelevante.
Prefill ≥32 do par **não medido** (worker é efêmero: 1 prompt/run; ver §6).

### 3.3 Big gates de prefill (RDMA-RC) — o mesmo sync, mas o payload é maior

| Métrica | RDMA-RC | UC+fallback (pré-RC) |
|---|---|---|
| 43/43 gates | `rdma round=1 sync=1 ok=1`, média 1.97 ms, máx 38 ms (1º = drain+round+sync) | perde 1 chunk de 16 KB no 2º gate → **5 s** de fallback TCP |
| payload | 32 KB (2 mensagens) | 32 KB |

O big gate > 16 KB já amortiza melhor o RDMA, e o sync ~95 µs é fração menor —
mas ainda pago por gate. O ganho real do RC aqui foi **eliminar a perda UC
(5 s/run)**, não a latência por exchange.

### 3.4 Fingerprint de corretude (por que estes números são válidos)

Ambas as corridas (TCP e RDMA-RC) passam nos critérios §11 da audit do bug 2:
tokens 8/8 == solo; signal_tl 595/645 deltas = 3 (zero deltas 1/2); zero
log de colisão/unbounded; arrival_wait sem 0.0 ms. ⇒ a diferença de latência
**não** é artefato de estado errado; é transporte puro.

---

## 4. Decomposição do passo decode: onde estão os ~104 ms/token

A 9.6 t/s o passo custa ~104 ms. A troca serializada contribui com:

- RDMA-RC: 86 × 0.268 ≈ **23 ms** (22% do passo)
- TCP:    86 × 0.173 ≈ **15 ms** (14% do passo)

O restante (~80–90 ms) é **encode (CPU) + execute (GPU por rank) + JIT/warmup
+ leitura de logits**. Hipótese dominante: o decode do DeepSeek-V4-32B(MoE)
nesta APU (760M/780M) é **compute/latência de GPU**, não wire — o TP-EP a 60/40
divide os experts mas a atenção comprimida e o template 86-gates serializam
muito.

> **Pendência de evidência (§7):** rodar o profile por token
> (`DS4_METAL_GRAPH_TOKEN_PROFILE=1`, leader) para separar
> `encode=…ms execute=…ms read=…ms` e cravar onde os ~104 ms realmente vão.

### 4.1 Por que o t/s não cai os 8% que os +8.2 ms/passo sugeririam

86 × 0.0955 = +8.2 ms/passo ≈ 8% do passo, mas o t/s medido só cai ~1.1%
(9.70 → 9.59). Explicações possíveis (a investigar):
1. **Overlap**: o gate k+1 é submetido (o wait é no submit) enquanto a service
   thread faz o exchange k — parte da latência do exchange está coberta pelo
   encode do resto do passo (o engine ainda está gravando os gates seguintes
   quando o exchange anterior roda);
2. **Medição/trace**: os 0.17/0.27 ms vêm das corridas do harness (trace ligado);
   o t/s vem das corridas CLI;
3. **Termo fixo domina**: trocas = 15–23 ms de 104 ms; o resto varia e o noise
   do run (-1.1%) é menor que o sinal do exchange.

---

## 5. O problema que o sync foi feito para resolver (para saber o que não quebrar)

O sync é **obrigatório por construção do fallback** (comentário + run 5/§7.21):
quando um lado falha o round e o outro não, o lado que vai mandar **payload TCP
de fallback** precisa ter certeza de que o peer não está bloqueado lendo um
**status de 1 byte** pendente — senão o peer "come" o primeiro byte do header
do fallback (desync observado 2026-08-14). Por isso o sync roda sempre e não
pode ser pulado com um `&&` curto-circuito.

**Mas**: em RC, o round é **confiável** — se ambos os lados completam o round
(CQ ok), ambos sabem o resultado **sem** trocar status. O status só importa
quando um lado falha e vai cair para TCP. Então há espaço de projeto para
cobrar o sync **só na falha/transição**, ou piggybackar o status no próprio
round RDMA (ex.: último byte de um chunk). Feito isso, o caminho de sucesso
RDMA vira 1 round RDMA puro (µs) e passa facilmente o TCP.

---

## 6. Fatores de contexto das medidas (honestidade metodológica)

1. **Worker efêmero**: o worker CLI sobrevive a **uma** sessão (sai/limpa depois)
   — cada corrida de par exigiu relançar o worker. O prefill ≥32 (348 tok) do
   par **não completou** na 1ª tentativa por worker morto ("worker prefill sync
   failed… status 1") — **não** é, até prova em contrário, bug do row-split (o
   mesmo prompt no solo roda: 14.18 t/s). Precisa re-medir com worker fresco.
2. O "run TCP" foi, na prática, uma sessão onde o QP do líder ficou **UC** (o
   CLI do leader não tinha `DS4_TP_RDMA_RC=1`) e caiu para TCP no 1º big gate,
   rodando o resto **todo em TCP** — é um número TCP legítimo (e o transporte
   é fiel, §4 da audit do bug 2), mas não foi uma sessão RDMA-UC limpa.
3. Todos os números de exchange têm `DS4_TP_GATE_TRACE=1` ligado (2 fprintf por
   gate); o custo disso é o mesmo nos dois braços.
4. Solo de referência **medido de novo** com este binário (7.68 t/s); o 8.78 da
   audit anterior era de outra sessão/binário e **não** deve ser usado.

---

## 7. Pendências

1. **Perfil por token** (leader): `DS4_METAL_GRAPH_TOKEN_PROFILE=1` num decode
   200-tok RDMA-RC → decompor os ~104 ms (encode/execute/read) — crava se o
   teto é GPU ou encode.
2. **Prefill ≥32 no par** (worker fresco): 348-tok → t/s e fechamento §9.3.
3. **Otimização do sync** (se a pair quiser investir): cobrar o sync só na
   falha / piggyback no round RDMA; esperança: exchange de decode cai para
   ~50–80 µs (wire RDMA + CQ), mas o t/s não deve mudar muito (troca não é o
   gargalo — o perfil do item 1 decide se vale a pena).
4. **Alvo 1.5×**: com trocas = 15–23 ms e GPU ~80 ms, o caminho é reduzir o
   tempo GPU/encode por rank ou **pipeline/overlap entre gates**, não o
   transporte. (Ex.: bater o número de gates por token, ou trocar o lockstep
   BSP por um prefetch/pipeline parcial onde os dados o permitirem.)
5. Re-validar DTX/`--debug-hash` (declarado, não implementado) — o hash
   cross-node por camada teria isolado qualquer efeito de transporte/perf mais
   rápido.

---

## 8. Arquivos de evidência (persistidos)

```
log/evidence-fase6-2026-08-17/postfix-tcp/worker-tcp.log       ← 602 decode exchanges (TCP) 0.1729 ms média
log/evidence-fase6-2026-08-17/rc-validated/worker-rdma-rc.log  ← 602 decode exchanges (RDMA-RC) 0.2684 ms
log/evidence-fase6-2026-08-17/rc-validated/leader-harness-rdma-rc.log
/tmp/perf-decode.log      ← par TCP via fallback: generation 9.70 t/s
/tmp/perf-decode-rc.log   ← par RDMA-RC: generation 9.59 t/s, sem fallback
/tmp/solo-decode.log      ← solo 760M: 7.68 t/s / prefill 2tok
/tmp/solo-prefill.log     ← solo 760M prefill 348tok: 14.18 t/s
```
