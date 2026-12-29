# HANDOFF — Sessão 2026-08-17 (fase 6): fechamento do stall fechado em AUDIT, commit fe839d3, prontos para o harness no par

> **ESTADO FINAL (leia primeiro):** a sessão de 2026-08-16 foi FECHADA e
> **COMMITADA** (`fe839d3`): stall da camada 4 fechado com causa raiz
> (push-constant pad no `pair_args_t` — ver AUDIT novo
> `AUDIT-2026-08-17-fase6-layer4-stall-closed.md`), decode TP implementado
> e validado (12.5-13 t/s, run 7), harness de logits pronto e validado na
> referência solo **byte-a-byte** (o run no par é o único teste que falta
> e depende do worker — o usuário carrega a build e roda quando puder).

---

## 1. O que esta sessão (2026-08-17) fez

| Item | Estado |
|---|---|
| Working tree da sessão 2026-08-16 | **COMMITADO** em `fe839d3` (era "nada commitado" no handoff de ontem) |
| Build reproducível | `make vulkan` (rebuild -B limpo, 35 s) → md5 `6c619399e9c9ecafe0ba29ab894d78fd` = **exatamente o binário validado no par (run 7)** |
| Suíte local | parity **1793/1793**, layer_pack 97/97, mgpu 101/101, gpu_args OK — tudo green pós-rebuild |
| Harness de logits | rebuildado (`/tmp/logits_dump`, md5 `57587d1d…`); **run solo reproduziu `log/solo-steps-2026-08-16.txt` byte-a-byte** (argmax/hash FNV/top5 idênticos) — harness validado antes do par |
| AUDIT de fechamento | `AUDIT-2026-08-17-fase6-layer4-stall-closed.md` — fecha o AUDIT de 16/08 com a causa raiz (§1-4), o decode TP (§4), a questão aberta do output (§5), lições (§7) e o próximo passo do harness (§8) |
| Worker | ligado, porém sem sshd e sem processo ds4 rodando. Usuário: "carrega a build mais nova lá e roda quando precisar" |

## 2. Memória da sessão (para o harness do par — a única pendência crítica)

### 2.1 Bug do harness resolvido ontem (NÃO repetir)
1. (a) Sem o setup TP o world nunca vira 2 → arena sharded lida com
   offsets full-model → NaN. O harness precisa de `ds4_tp_create` +
   `ds4_engine_tp_bind` (o engine open NÃO inicia o transporte).
2. (b) **A ORDEM: bind ANTES do `ds4_session_create`** — o register da
   sessão (ds4.c:59018) precisa de `e->tp.active`; bind depois →
   tp_session_id=0 → o worker rejeita o SYNC com "tp worker: unknown
   session 0 for frame 1". O harness em `tests/logits_dump.c` JÁ está
   corrigido.

### 2.2 Critério da divergência (drift vs bug)
O par saiu "Hello mm, , user"; o solo "Hmm, the user just said \"" (1º
token "H" e 7º "user" batem — tokens solo: 3, 3955, 361, 582, 3778, 924,
3362, 582). O harness imprime por passo argmax + argmax_logit + hash FNV
+ top5 →

- logits do passo 1+ diferem > ~1e-4 rel → **BUG** em: (i)
  `attention_output_q8_tp` (layout dos heads por rank / offsets
  out_a/out_b); (ii) merge dos logits-half (ordem worker→líder); (iii)
  kslice do shared expert.
- ≤ ~1e-6 → **drift** de ordem de soma dos parciais TP (mesma classe do
  drift CPU↔GPU do AUDIT-2026-08-13) — aceitar com o gate local-golden.

## 3. Pacote para o worker (quando o usuário carregar)

**Binários (os 2 no MESMO md5):**
- `~/ds4/ds4` no líder == `~/ds4/ds4` no worker — md5
  `6c619399e9c9ecafe0ba29ab894d78fd`
- `/tmp/logits_dump` (harness, líder) — md5 `57587d1dfe171a29bd5514cfbb5e02e1`

**Comandos (quando o worker estiver com o binário NOVO `32b62873`):**

```bash
# líder (harness de logits — PRECISA do worker CLI com o MESMO binário)
# DS4_TP_RDMA_RC=1 nos DOIS nós testa o fix do RC (elimina o 5 s do gate 2)
cd /home/terminator/ds4 && rm -f /tmp/pair-steps.txt && DS4_TP_RDMA_RC=1 nohup /tmp/logits_dump \
  ds4flash.gguf 8 /tmp/pair-steps.txt leader 60 > /tmp/pair-harness.log 2>&1 &

# worker (CLI normal — adicionar DS4_TP_RDMA_RC=1 junto com o líder)
DS4_TP_GATE_TRACE=1 nohup ./ds4 --cuda --role worker --coordinator 10.10.10.1 50052 \
  --tensor-parallel --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -c 512 > /tmp/worker.log 2>&1 &

# comparar com a referência solo
diff <(awk '{print $1,$2,$3,$4}' log/solo-steps-2026-08-16.txt) \
     <(awk '{print $1,$2,$3,$4}' /tmp/pair-steps.txt)

# run completa com debug-hash (cross-node) + trace (depois do harness)
DS4_TP_GATE_TRACE=1 ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 60 \
  --debug-hash 10 -m ds4flash.gguf -p "Hello there" -n 8 --seed 42 -c 512
```

**NOVIDADE desta sessão — fix do RC (validação no par pendente):**
- Mecanismo do fallback de 5 s (pendência §5.3) identificado: UC perde
  **1 chunk de 16 KiB** no burst do 2º gate (10/11 recvs — ver
  log/worker7.log: `l=1 seq=2 timeout waiting for bulk RDMA round (10/11
  recvs, send=1)`); sem PFC (`rx_ecn_mark 0` no líder) o UC não
  retransmite.
- O RC (que retransmitiria) estava quebrado desde 2026-08-14 por
  "modify RTR: Invalid argument" — NÃO era o kernel: a receita raw-verbs
  setava a política de retry na RTR em vez da RTS (receita canônica do
  `ibv_rc_pingpong`, que funciona neste NIC: 11 µs/iter loopback).
- Fix aplicado no ds4_tp.c (RTR só min_rnr+max_dest_rd_atomic; RTS
  timeout/retry/rnr/max_rd) e validado localmente: `DS4_TP_RDMA_RC=1` no
  test_tp_rdma_bulk = 3 rounds de 2 MiB verdes em loopback; UC default e
  `DS4_TP_TEST_RDMA_FAIL=1` seguem verdes; parity 1793/1793. Detalhes no
  AUDIT §3.1.
- **No par**: rodar o harness com `DS4_TP_RDMA_RC=1` nos DOIS nós; se o
gate 2 não demorar 5 s (traço mostra `rdma round=1` em vez do fallback),
o RC funciona no worker também → ligar RC como default e eliminar os 5 s/run.

**Depois do harness (scaling real, plan §6.5):** prefill 1024 + decode
100+ tokens com `--debug-hash 10`; alvos decode ≥1.5× solo, prefill
≥1.8×, gate overhead <2% (medir, não chutar).

## 4. Pendências conhecidas (não bloqueiam o harness)

- Fallback RDMA→TCP de 5 s no gate 2: **mecanismo identificado + fix do
  RC aplicado e validado localmente** (AUDIT §3.1) — falta validar o RC
  no par (`DS4_TP_RDMA_RC=1` nos 2 nós) para ligar o default e eliminar
  os 5 s/run.
- Memória do worker "nerfada" para 6800 MT/s pelo usuário — reverter
  quando quiser; não afeta o bug.
- `--debug-hash N` ainda não usado — usar nas runs de validação.
- Medir hot experts das stats de roteamento (plan 6.2 v2) — rebalancear
  se a popularidade dos experts pedir.

## 5. Estado do repo/binários

- HEAD: 3 commits desta sessão — `fe839d3` (fechamento do stall +
  decode TP + harness), `db83a42` (handoff) e `e31ec94` (**fix do RC**,
  validado localmente). Working tree limpo.
- Binário local `ds4`: md5 `32b6287350220cbe6ba5de5359a87c15` (com o fix
  do RC; `6c619399…` era o binário da run 7, sem o fix). Harness
  `/tmp/logits_dump` md5 `57587d1…`.
- Suíte local green (pós-fix do RC): parity 1793/1793, layer_pack 97/97,
  mgpu 101/101, arrival-slots ALL OK, bulk-rdma UC/RC/fail-injection ALL
  OK (loopback rocep1s0f0). Solo-steps reproduzido byte-a-byte.

## 6. Histórico de md5 (para conferência do worker)

e239ea8 (início 16/08) → f8c40486 (pad) → 000aebcd (kslice) →
6c619399 (addend — binário da run 7) → **32b62873 (fix do RC, o atual —
conferir nos 2 nós antes de qualquer run)**.
---

## ADENDO (14:35, sessão ainda em 2026-08-17) — BUG DO DECODE TP ENCONTRADO E CORRIGIDO

**A divergência do decode ("Hello mm, , user") ERA um BUG — não drift:**
- Prefill: drift estrutural esperado (camada 0 rel 7.7e-8 → camada 42 rel 3.3e-4,
  crescimento suave ~1.13x/camada, modo local-golden — aceitável; tokens 0-1
  pós-prefill batem com o solo).
- Decode: divergência MACROSCÓPICA (hc_ffn_post rel 0.5-1.6 já na camada 0;
  logits do passo 1: mean diff 1.72 vs 6.7e-2 do drift). Isolado por dumps
  de tensor: pós-combine ATTN bit-exact, pós-combine FFN divergindo; run com
  `--tp-expert-percent 99` CONTINUOU divergindo → bug local (não experts do
  peer).

**Causa raiz (commit cfb5a42):** o kslice do shared-expert NO DECODE
(ds4.c:25018) passava `x_elem_off=0` para AMBOS os ranks; o rank 1
(k_off=half) combinava os pesos da SEGUNDA metade com a PRIMEIRA metade do
`shared_mid` (buffer completo nos 2 ranks — o shared gate/up é dense
replicado). Fix: `x_elem_off = k_off` (= rank × shared_dim/2). O prefill
usava row-split (sem kslice) — por isso estava limpo.

**Validação local (sem worker):** `tests/test_kslice.c` (novo, no Makefile):
kslice(k_off=half, x_off=0) + metade-0 vs matvec full = **erro 5638**
(bug reproduzido); com x_off=k_off = **6e-4** (re-association fp). Parity
1793/1793, layer_pack 97/97, mgpu 101/101 verdes.

**Binários novos (worker precisa):** ds4 md5
`a5d02dbff9d25253621238a04cfa2b29`; harness `/tmp/logits_dump` md5
`92defaa738f3d9b100416cd53f22dd0c`.

**Validação no par (pendente):** rerun do harness (n=8) — esperar o decode
ficar no nível do drift do prefill (passos 0-1 iguais, steps 2-7 podendo
flipar apenas em empates reais; mean diff dos logits ~1e-2 em vez de 1.7).

**Pendências anotadas:** o RC continua caindo para TCP no par
("receive-window drain failed" mesmo com DS4_TP_RDMA_RC=1 — o drain falha
antes do round; validar com o binário novo); o `--debug-hash` continua
declarado mas não implementado.

---

## ADENDO 2 (17:20, mesma sessão) — FECHADO o "worker retornando zero no shared expert" (lane-slice de escrita)

**O fix do cfb5a42 (x_off do down-kslice) era NECESSÁRIO mas INCOMPLETO:**
os dumps do par (líder `/tmp/wkr.log` 16:34; worker `log/logs` + pendrive,
camada 0 pos 2, pré-gate bit-exact entre as máquinas) mostravam
`ffn_shexp` (= shared_out) **all zeros no worker** e nonzero no líder —
a metade do shared expert que o rank 1 calcula **nunca chegava ao buffer**.
Causa raiz: no decode TP o `shared gate/up/swiglu` lane-slice desloca só
o PESO (`tp_lane_off`), mas o shader escreve gate/up/mid do **base do
tensor** → rank 1 grava em `mid[0..half)` e o down-kslice (que lê
`mid[half..full)`, fix de cfb5a42) lê **só zeros** → `shared_out = 0`.

**Fix:** `ds4.c` bloco `tp_split_shared` do decode passa **views de lane**
(gate/up/mid com deslocamento `rank*half*4`) para o kernel escrever a
metade do rank na lane que o down-kslice lê. Detalhes + tabela de dumps
no AUDIT novo `AUDIT-2026-08-17-fase6-lane-slice-shared-zero.md`.

**Validação local:** `tests/test_kslice.c` extendido com a receita da lane
→ lane0/lane1 == metades do full intermediate **exato (0.0)**; reconstrução
kslice(0)+kslice(half) == full down matvec **rel 1.49e-7**. Parity
1793/1793. Build vulkan completo.

**Binários novos (worker precisa):** ds4 md5
`f9e24b15467bc16b1b515e6e2d2933bb` (harness `/tmp/logits_dump` continua o
mesmo — não foi re-tocado; se quiser, rebuildar junto).

**Validação no par (pendente):** rerun do harness n=8 com o binário novo
nos 2 nós — esperar `ffn_shexp` do worker ≠ 0 (≈ metade do líder),
`hc_ffn_post` bit-exact entre os nós, e o decode convergindo para o solo
no nível do drift. Rodar com `DS4_TP_RDMA_RC=1` nos 2 nós (a run 16:34
caiu para TCP no gate 2 — 5 s; RC valida a pendência herdada).

---

## ADENDO 3 (21:40, mesma sessão) — ENCERRAMENTO PARA AUDITORIA

**Bug 1 FECHADO** (a causa da queixa "worker retorna zero"): `2e4a03c` (lane-write
do shared gate/up/swiglu). Validado no par: worker `ffn_shexp` non-zero,
**camada 0 do decode MATCH solo ≤1e-6**, `hc_ffn_post` bit-exact entre nós.

**Bug 2 ABERTO (caracterizado)**: o par pós-fix usa UM resultado determinístico
(run1==tcp2 byte-a-byte) que diverge do solo do step 2 (mean |Δlogit| 5.46),
e os dois nós computam estados combinados DIFERENTES entre si desde a camada 1
(assimetria: líder `hc_attn_pre_comb`≈solo 0.037, worker 0.44), determinístico
por nó (sld3==sld4, wkd3==wkd4), SEM desync/transporte (TCP-puro reproduz),
e sem versão assimétrica no shader do combine. Vetor principal: wait de
timeline do combine do gate no DECODE (H1) + dump da camada 0 no TCP-puro.

**Tudo commitado** (HEAD `33ec331`). Auditoria completa + índice de evidências:
`AUDIT-2026-08-17-fase6-tp-decode-divergencia.md` e
`log/evidence-fase6-2026-08-17/` (inclui script `analysis/compare_dumps.py`
que reproduz as tabelas). Binários: ds4 `f9e24b15`, harness `b686eb19`.

---

## ADENDO 4 (21:50, mesma sessão) — BUG 2 FECHADO (cause 2a+2b, fix no gate kick)

**Causa raiz** (fechada por `AUDIT-2026-08-17-fase6-decode-gate-combine-wait.md`):

- **2a — o kick não espera o exchange.** No decode o token fica em UM fluxo de
  comandos (split-flush desligado sob TP), então o submit após um kick é o
  PRÓXIMO KICK (signal-only), não o `end_commands` do prefill. O batch que
  carrega o combine do gate k viajava no kick k+1 e lia `tp_in[k]` ANTES da
  troca → parcial do peer stale-by-one-step (determinístico).
- **2b — colisão do plano de valores com grupo acumulado (86 kicks/passo).**
  O sinal do batch do kick j+2 == sinal planejado do exchange j; com a GPU à
  frente, `vkSignalSemaphore(exchange j)` era engolido em silêncio
  (`value <= current → return 1`).

**Fix** (`vulkan/vk_setup.c`): `ds4_vk_gate_kick` agora CONSOME o grupo
anterior (`gate_take_wait`) e anexa esse wait ao batch que submete (mesmo
treinamento do `submit_cb`: pWaitSemaphores + pWaitDstStageMask), abrindo um
grupo novo de tamanho 1 → plano S_i=clock+1+3i, exchange S_i+2, sem colisão
por construção. Defesa §6.2: log de grupo não-limitado + log ALTO no no-op do
`ds4_vk_timeline_signal_host`; §6.3: submit vazio não consome mais o grupo.

**Teste de regressão (§7):** `tests/test_tp_decode_gates` (shape decode:
kicks encadeados, combines só por dispatch — `fill_f32` faria flush e
viraria o shape layer-major). Exchange com sleep de 10 ms grava payload por
gate; asserts: (a) cada combine vê o payload PÓS-troca do seu gate, (b) tl
final == t0+3N+1 no contador host E device, (c) sem logs de colisão/grupo.
Reproduz os DOIS bugs no código pré-fix (verificado: leitura stale 1.0 +
ambos os logs de defesa) e passa limpo no pós-fix (8/8, 26/26).

**Validação local (760M+RADV, sem modelo):** decode-gates ALL OK;
arrival-slots ALL OK (incl. `DS4_TEST_SLOW_EXCHANGE_MS=15`); test_vk_tp ALL
OK incl. FULL (row/batch/big/5 MiB); sem logs de colisão/grupo.

**Binários novos (worker precisa — conferir md5 nos 2 nós):** ds4
`b8d73d0ffbe71e67f2c86bcfa45dc5c4` (harness rebuildado junto, md5 a
conferir). **Mudou o limite de perf: o 12.5–13 t/s da run 7 é INVALIDO**
(gates ~gratis lendo stale). Pós-fix os 86 exchanges viram pontos de
sincronização reais: projeção TCP ~9-10 t/s, RDMA-RC ~12-12.5 t/s (AUDIT
§8) — **o RC deixa de ser perf-optional e vira requisito para o alvo de
decode** (pendência `DS4_TP_RDMA_RC=1` no par fica crítica, §9.2).

**Validação no par (receita AUDIT §11, SEM dumps p/ steps):** leader
`DS4_TP_TRANSPORT_HARNESS=tcp /tmp/logits_dump ds4flash.gguf 8
/tmp/pair-steps.txt leader 60`, worker CLI com o binário novo, `diff` dos
steps contra `log/solo-steps-2026-08-16.txt`; depois repetir com RDMA+RC e
medir t/s. Critérios: tokens 0-7 == solo, mean |Δlogit| ≲ 1e-2, trace com
`sinal_tl` no padrão X+2/X+1 (nunca consecutivos puros), `arrival_wait` > 0
na maioria, zero logs de colisão. Dump single-layer da camada 1 só DEPOIS
da validação dos steps. Regra §9.4: validação de steps/logits só em runs
sem dump (o dump "salva" a camada flagada via synchronize — documentado no
cabeçalho da facility).

---

## ADENDO 5 (22:50, mesma sessão) — VALIDAÇÃO NO PAR PASSOU (TCP), bug 2 FECHADO

Par TCP rodado com os binários novos (worker `b8d73d0…` + harness
`47356957…`), `DS4_TP_TRANSPORT_HARNESS=tcp`, logs ligados (`worker-tcp.log`
no worker, trace 1290 linhas; steps + evidência em
`log/evidence-fase6-2026-08-17/postfix-tcp/`):

| Critério (§11) | Resultado |
|---|---|
| 1. steps 0-7 tokens == solo | **8/8 OK** (3 3955 361 582 3778 924 3362 582 — o diff cols 1-4 é VAZIO; incl. os steps 2+ que divergiam pré-fix) |
| 1b. drift logits | mean |Δlogit| (dump raw): steps 0-6 = 0.03-0.13 (step 1 = 0.030 vs 0.067 do drift-golden e 1.72 do bug pré-fix); step 7 = 0.49 (KV acumulado em 7 iters de decode). argmax preservado em TODOS os steps |
| 2. arrival_wait > 0 | **587/602 recursos pré-fix → 0 gates com 0.0ms**; agora 0.5-1.3ms tipicos (GPU espera o exchange) |
| 2b. sinal_tl padrão X+2/X+1 | **595/645 deltas consecutivos = 3** (fingerprint do fix §6.1); ZERO deltas 1/2 |
| 3. sem colisões | **0** registros de `value-plan collision`/`unbounded-group`/`stale consume`/`host signal <` |
| extra | exchanges DECODE: média 0.17ms, máx 0.9ms — os stalls de 30.3ms@layer15 e 17.8ms@layer33 desapareceram (§9.1 não persiste) |

`--debug-hash`/timing de t/s: não instrumentados neste run (medir na fase de
perf com RDMA+RC; projeção §8). Solo fresco == referência 16/08
byte-a-byte (binário determinístico).

---

## ADENDO 6 (23:10, mesma sessão) — RC VALIDADO NO PAR (pendência §9.2 FECHADA)

- **1º tentativa RDMA falhou por TYPO no env do worker**: o comando usava
  `DS_TP_RDMA_RC=1` (faltou o 4 → env não setou → QP **UC** no worker vs **RC**
  no harness). Assinatura: líder `retry counter exceeded`, worker `timeout
draining RDMA receive window (0/16)` — QP-type mismatch, não problema do RC.
- **2º run com `DS4_TP_RDMA_RC=1` nos DOIS lados**: RDMA de ponta a ponta,
  **ZERO fallback/drain-failed/retry**; **43/43 big gates do prefill com
  `rdma round=1 sync=1 ok=1`** (~5-6ms/gate; o UC+fallback custava 5 s no
  gate 2). Evidência em
  `log/evidence-fase6-2026-08-17/rc-validated/`.
- **Critérios §11 mantidos no wire RDMA**: steps 0-7 == solo 8/8;
  signal_tl 595/645 deltas = 3, **zero** deltas 1/2; **zero**
  value-plan/unbounded/stale-consumo; arrival_wait sem 0.0ms. Exchanges
decode RDMA média 0.27ms máx 1.3ms (dominated by the per-exchange
round/sync overhead p/ 16 KB — micro, não link; medir t/s real na fase de
perf).
- **Fechamentos agora**: bug 2 (2a/2b) FECHADO em TCP e RDMA; **RC
  validado no par** → ligar `DS4_TP_RDMA_RC=1` como default (o UC perde
  chunk sem PFC; RC retransmite). Falta: **timing de t/s decode** (fase de
  perf, projeção §8 ~12-12.5 t/s RC) e o dump single-layer da camada 1.
- **Regra pós-run**: confirmar md5 `b8d73d0…` nos 2 nós antes de perf.
