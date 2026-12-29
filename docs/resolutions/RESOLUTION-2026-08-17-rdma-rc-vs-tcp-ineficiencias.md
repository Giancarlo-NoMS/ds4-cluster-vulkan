# RESOLUÇÃO — AUDIT-2026-08-17-rdma-rc-vs-tcp-ineficiencias (F1–F5)

> **Status:** F1 (piggyback/abort), F2 (sync 1-RTT), F3 (fast-path de
> socket), F4 (cache de getenv), F5 (instrumentação round×sync)
> **IMPLEMENTADAS** em `ds4_tp.c` + `ds4_vulkan.c` (proto v7→v8).
> Validação local: suíte de transporte + parity 1793/1793 green.
> Pendências: F6/N5 (serialização por gate — fora do escopo, precisa do
> perfil por token) e a **re-prova no par** (2 nós reais, `rc-validated`).

---

## 1. O que mudou (por correção do audit)

### F1 — Eliminar o sync do caminho de sucesso (RC): 0 RTT
- `DS4_TP_HELLO_RDMA_FAST_STATUS` (bit 0 do `flags` novo no
  `ds4_tp_hello_fixed`) + bump `DS4_TP_PROTOCOL_VERSION` 7→8 (par misto
  aborta no version check — nunca desync).
- `tp_rdma_gate_sync()` (novo): round OK em QP **RC** ⇒ `return 1` com
  **zero bytes TCP**. O peer de dados é o completion do recv + o send
  aceito (RC retransmite; perda silenciosa não é classe de falha).
- Falha ⇒ o lado que falhou escreve o byte **ABORT (2)** no `data_fd`
  (antes do status) e ambos rodam o sync 4-mensagens ATUAL + fallback TCP.
  `DS4_TP_RDMA_FAIL=1` agora **injeta a falha DENTRO do round** (ABORT +
  sem send) — o round do peer nunca completa e ele é forçado a ver o
  ABORT (fallback determinístico, exercita o caminho real).
- Detecção: `tp_rdma_peer_aborted()` (PEEK+DONTWAIT, consome) no loop do
  CQ (cadência 0xFFF) e no pós-round do row gate + no loop bulk das
  big/batch gates. `peer_abort_seen` suprime o ABORT próprio para manter o
  stream balanceado.
- `tp_rdma_status_sync()` ganhou o ramo **ABORT-aware**: se o `read`
  inicial devolver 2, consome status+echo do peer e ecoa o próprio —
  o contador de bytes fecha exatamente (5×5 no par assimétrico) para o
  fallback TCP. O race residual (peer falha pós-send com wire sã) falha a
  gate limpa via deadline — nunca corrompe (§ invariantes preservadas).

### F2 — Sync 1-RTT no sucesso (UC, legado Thunderbolt)
- Dentro de `tp_rdma_status_sync`: `fast_status && my_ok && in==1 ⇒ return
  1` após 2 mensagens (1 RTT). Prova de simetria: ambos pulam o echo/ack
  **iff** `my_ok_A == my_ok_B == 1`; qualquer falha roda o 4-mensagens.

### F3 — Fast-path de socket (aplica a sync E ao TCP)
- `tp_write_full_dl`/`tp_read_full_dl`: `send/recv(MSG_DONTWAIT)` primeiro,
  `tp_io_wait` só em `EAGAIN`. `tp_rdma_status_read` idem. Novo
  `tp_sendv_full_dl()` (sendmsg DONTWAIT) substitui o poll+writev do row e
  batch gate TCP.
- Remove as 8 syscalls do sync e o poll antes do `writev` TCP.

### F4 — Cache de getenv no caminho quente
- `ds4_tp.c`: `tp_gate_trace()`, `tp_status_timeout_sec`,
  `ds4_tp_header_timeout`, `tp_rdma_round_timeout_sec` → static cache.
- `ds4_vulkan.c`: `ds4_vk_tp_gate_trace()`/`ds4_vk_tp_gate_profile()`
  (o service thread lia GATE_TRACE 2×+PROFILE 1× POR gate).
- `DS4_TP_RDMA_PIGGYBACK=0` força o sync legado (safety net de bring-up);
  padrão = negociado (bit no hello).

### F5 — Instrumentação round×sync no row/batch gate
- Novo trace `ds4-tp: row/batch gate … rdma round=%.3fms sync=%.3fms ok=%d`
  (mesmo espírito dos big gates; as big gates também ganharam os ms).
- Medido localmente (loopback, RC): `round=0.015ms sync=0.000ms` — o sync
  some por completo no sucesso F1. UC (F2): `sync=0.038ms` (1-RTT).

## 2. Arquivos

| Arquivo | Mudança |
|---|---|
| `ds4_tp.c` | hello v8 + flags; `rdma_fast_status`/`peer_abort_seen`; ABORT-aware sync; `tp_rdma_gate_sync`; checks no row/bulk; hook→abort; fast-path F3; cache F4; traces F5 |
| `ds4_vulkan.c` | cache GATE_TRACE/GATE_PROFILE no service thread |

Nenhuma mudança de contrato em `ds4_gpu.h`/`ds4_tp.h`/`ds4.c`.

## 3. Validação local (760M, este host)

| Teste | Resultado |
|---|---|
| `tests/test_tp_rdma_bulk` (RC, 3×2MiB) | **ALL OK** (fast-status negociado) |
| `tests/test_vk_tp` full RDMA/RC | **ALL OK** (row+batch+big+large-big) |
| idem + `DS4_TP_TEST_RDMA_FAIL=1` (hook assimétrico) | **ALL OK** — `peer aborted RDMA gate seq 1` → fallback TCP + gate c/ dados corretos |
| idem UC (F2) c/ e sem hook | **ALL OK** |
| legado `DS4_TP_RDMA_PIGGYBACK=0` + hook | **ALL OK** (sem fast-status, sync atual) |
| `tests/test_tp_decode_gates`, `test_tp_arrival_slots` | ALL OK |
| `tests/test_vulkan_parity` | **1793 checks, 0 failures** |

Build: `make` com `CORE_OBJS=…VULKAN…`; `ds4`/`ds4-server`/`ds4-bench`/
`tests/test_vulkan_parity` religados. `ds4_tp.c` compila `-Wall` limpo
(aviso pré-existente em `ds4_vulkan.c:3701` não relacionado).

## 4. Medição no par (2026-08-18, 2 nós reais, RC + F1 + fast-status v8)

**Run CLI (seed 42, "Hello there", n=8, split 60/40):** generation **11.33 t/s**
(solo 8.78 → ~1.3×), 0 falhas/fallback/desync (688 gates ok=1).

| Métrica `round` (F5, 602 row gates) | líder (760M) | worker (780M) | TCP (audit §1.1) | RDMA antigo (audit) |
|---|---|---|---|---|
| p50 | 0.007 | 0.040 | 0.100 | 0.200 |
| p90 | 0.114 | 0.471 | 0.500 | 0.600 |
| p99 | 0.330 | 0.685 | 0.700 | 0.800 |
| máx | 0.825 | 0.819 | 0.900 | 1.300 |
| média | **0.0426** | **0.1435** | 0.1729 | 0.2684 |
| soma/token | ~3.7 ms | ~12.3 ms | 14.9 ms | 23.1 ms |

**`sync=0.000ms` em TODOS os 602 gates, nos DOIS nós** (`sync_nonzero=0
sync_max=0.0`) — F1 removeu o sync de status TCP por completo; nenhum
fallback. Ambos os lados ficam ABAIXO do baseline TCP em todos os
percentis → **RDMA ≤ TCP em toda a distribuição** (meta do audit, §6
tabela passo 4). A assimetria líder×worker (~100 µs) é skew de chegada
(s/nó + agendamento do service thread — o worker chega ao gate primeiro),
não é custo de protocolo: sync=0 nos dois lados.

**Harness de correção (`/tmp/logits_dump`, n=8):** **tokens 8/8 == solo**
(3, 3955, 361, 582, 3778, 924, 3362, 582); drift argmax_logit média
**~2e-3** (máx 2.6e-2 no passo 7) — dentro do gate local-golden; o bug
antigo (divergência na token 2 "Hello mm, , user") não reproduziu.

## 5. Próximos passos (fora do escopo desta sessão)

1. **F6/N5** (serialização por gate): só depois de F1+F5 medidos no par —
   perfil por token (pendência §7.1 da audit pai), fusão ATTN+FFN (não
   trivial — FFN depende do combine do ATTN), compressão do maquinário
   kick/arrival/release ×86/token. É aqui que mora o 1.5×, não no wire.
2. Rodar o ramo **TCP do mesmo run** (para baseline pareado idêntico) se
   o par quiser rigor máximo — os números TCP do audit (§1.1) já servem
   de baseline e são superados em todos os percentis.

**Invariantes de segurança preservadas** (§5 do audit): (a) spin bound >
gate+status; (b) nenhum payload TCP antes do echo+ack no fallback o
ramo ABORT mantém o stream balanceado; (c) par sem o bit ⇒ sync atual
(env `DS4_TP_RDMA_PIGGYBACK=0`); (d) `DS4_TP_RDMA_FAIL` continua exercitando
o fallback (agora via abort-round); (e) binários idênticos no par.
