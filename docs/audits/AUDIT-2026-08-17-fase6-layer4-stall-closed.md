# AUDITORIA — Fase 6: stall da camada 4 do líder FECHADO (causa raiz) + decode TP verde (2026-08-17)

Fecha `AUDIT-2026-08-16-fase6-layer4-stall.md` (sessão de 2026-08-15/16,
HEAD e239ea8) com a **causa raiz definitiva**: push-constant misaligned
no `pair_args_t` do MoE pair — o filtro de ownership TP nunca ativava, o
kernel lia os experts do peer com a base local e o GPUVM faultava no gap
do shard (as hipóteses H1-H5 do audit anterior — reset do GPU, Xorg,
re-fault de páginas, idle gap — foram todas descartadas pela evidência
do dmesg + gdb, §3).

Estado pós-fix: **prefill TP 43 camadas zero page-faults; decode TP roda
pela primeira vez (12.5-13 t/s ≈ 1.48× solo; gates 0.0-0.1 ms)**. Paridade
1793/1793 sempre verde após cada mudança. Única questão aberta: o output
do par ("Hello mm, , user") diverge do solo ("Hmm, the user just said
\"") no meio da geração — drift de ordem de soma vs bug restante, a ser
decidido com o harness de logits `tests/logits_dump.c` (referência solo
coletada e reproduzida byte-a-byte; o run no par depende do worker, §8).

---

## 1. Como a causa raiz foi encontrada (resumo da forense)

| Passo | Evidência | Conclusão |
|---|---|---|
| 1. dmesg do boot anterior (`journalctl -k -b -1`) | TODA run do par (runs 16-27 + 1-2) termina com 10-11 `[gfxhub] page fault` (cliente TCP, ring 24) → 60-62 s depois `ring gfx timeout` → reset → `device wedged` | O "stall" era um **fault GPUVM + watchdog**, não um job demorado |
| 2. Run 3 com dmesg ao vivo | camada 4 submetida em t=1380.252 → faults em t=1380.273 (**21 ms depois**); shader engine idle; VAs fixos entre runs e reboots: `0x0000800216fb8000` (A) e `0x0000800243db8000` (B), 723.4 MiB de distância, caminhada 4 KiB a 4 KiB | **Leitura de tensor** (varredura linear), não um salto aleatório |
| 3. Dump de spans (gdb, breakpoint no fim do registro do arena) | VAs caem exatamente no fim de 2 spans (offsets 8.3591 e 9.0603 GiB); parse do GGUF casa os spans com **`blk.4.ffn_gate_exps.weight` e `blk.4.ffn_up_exps.weight`** (slices dos experts 0-152 do líder) | Kernel MoE da camada 4 leu experts do PEER (ids ≥ 153) com a **base local** → caminhou ~212 MiB além do slice → gap → fault; o walk continuou nos spans vizinhos (mapeados) — o "garbage cascade" das runs 27 |
| 4. Por que só a camada 4? | Router replicado (top-6 igual nos 2 nós). Camadas 0-3: top-6 caiu todo em 0-152 (range do líder) → sem fault. Camada 4: top-6 incluiu ids ≥ 153. O worker (slice 153-255): ids ≥ 153 são dele; ids < 153 cairiam dentro do slice ou em memória mapeada (garbage sem fault) — por isso o worker NUNCA faulta | Explica a determinística camada-4 no líder |
| 5. **A CAUSA RAIZ — push-constant misaligned (FIX 1)** | `pair_args_t` do host: `clamp@96, n_expert@100, pad@104, tp_base@108, tp_count@112` (116 B). Shaders pair: `clamp@96, n_expert@100, tp_base@104, tp_count@108` (112 B). O `pad` extra do host deslocou tp_base/tp_count em 4 B → shader lia tp_base = pad (0) e tp_count = tp_base do host (0 no líder) → `if (pc.tp_count > 0)` FALSO → o skip de experts do peer nunca ativava. Para o worker: tp_count (shader) = tp_base do host (153) → ele PULARIA ids ≥ 153 (os DELE) e leria < 153 como locais | **Fix**: removido o `pad` (agora 112 B) + comentário de alinhamento obrigatório. O `sum_args_t` (sum6) NÃO tinha pad (84 B) — por isso os faults eram só nos slices gate/up, nunca no down |

**As hipóteses H1-H5 do audit anterior foram todas descartadas** pela
evidência do dmesg: não havia reset do GPU (o watchdog era a CONSEQUÊNCIA
do fault, não a causa), o busy 99% durante a cópia era o Xorg do líder
(irrelevante para o fault — o worker headless não faulta mesmo assim),
não havia re-fault de páginas (o touch cobre o arena inteiro e o fault é
em VA não mapeado, não em página não instalada), e o gap idle de 65 s
passava no teste local.

---

## 2. Fixes da sessão 2026-08-16 (todos validados no par antes do commit)

| # | Fix | Arquivos | Validação |
|---|---|---|---|
| 1 | **pad do `pair_args_t` removido** (116→112 B) — reativa o filtro de ownership dos experts do peer no MoE pair | `ds4_vulkan.c` | run 5 do par: prefill 43 camadas VERDE, **0 page faults no dmesg** |
| 2 | **Decode TP: stubs implementados** (fase 6.4, path `tp_world==2`): `matmul_q8_0_kslice` (shader novo `vk_matvec_q8_0_kslice.comp`, clone escalar do vk_matvec_q8_0 com nb_full/k_off_blocks), `matmul_quant_kslice` (roteia Q8_0; outros quants recusa — DS4F é Q8_0), `attention_output_q8_tp` (2 estágios: vk_matvec_q8_0_groups com offset por group0 + kslice), `matmul_q8_0_kslice_hc_expand_add` (kslice + add peer + hc_expand — path tier) | `ds4_vulkan.c`, `vulkan/ds4_vk_stubs.c` (4 stubs removidos), `vulkan/shaders/vk_matvec_q8_0_kslice.comp` (+spv/+spv.h), warm-up 63→64 | run 6 do par: **decode TP rodou pela primeira vez** ("Hello mm, , user", 12.97 t/s) |
| 3 | **addend do sum6** (shared expert): o Metal soma `tp_addend` no kernel down; o Vulkan ignorava. Campo `uint64_t addend` no `sum_args_t` (84→92 B) + nos 3 shaders sum6 (plain/ab/ls) | `ds4_vulkan.c`, `vk_moe_sum6*.comp` (+spv) | run 7 do par: inócuo no output atual (`tp_fold_ffn` inativo — o shared é somado explicitamente), correto para quando o fold ligar |
| 4 | Harness de logits por passo | `tests/logits_dump.c` (novo) | (a) sem setup TP o world nunca vira 2 → arena sharded lida com offsets full-model → NaN — corrigido com `ds4_tp_create` + `ds4_engine_tp_bind`; (b) **bind ANTES do `ds4_session_create`** (o register da sessão precisa de `e->tp.active`; bind depois → tp_session_id=0 → worker rejeita o SYNC "unknown session 0 for frame 1") — corrigido |

### 3. Runs do par (binários e resultados)

| Run | Líder md5 | Worker | Resultado |
|---|---|---|---|
| run 3 | e239ea8 | e239ea8 | stall camada 4 + faults capturados ao vivo (dmesg) |
| run 4 | e239ea8 | — | gdb span dump (sem worker) |
| run 5 | f8c40486 (pad fix) | f8c40486-era | **prefill 43 camadas VERDE, 0 faults**; decode falhou no stub attention |
| run 6 | 000aebcd (+kslice) | 000aebcd-era | decode TP rodou: "Hello mm, , user" 12.97 t/s |
| run 7 | 6c619399 (+addend) | 6c619399 | idem: "Hello mm, , user" 12.49 t/s (addend não mudou nada — fold inativo) |
| harness (1ª tent) | 6c619399 + /tmp/logits_dump | 6c619399 | (a) NaN (sem wait da rota); (b) "unknown session 0" (session antes do bind); (c) morto por shutdown do usuário na cópia do arena |

- Prefill do par: 1.78-1.79 t/s — o "1.78" inclui o fallback RDMA→TCP de
  5 s no gate 2 (problema conhecido, recorrente em TODA run; camadas a
  ~25 ms depois disso). Não é o custo real do prefill TP.
- Solo de referência (mesmo binário): prefill 9.21 t/s, gen 8.84 t/s,
  output "Hmm, the user just said \"", tokens 3, 3955, 361, 582, 3778,
  924, 3362, 582 (`log/solo-ref-2026-08-16.log`,
  `log/solo-steps-2026-08-16.txt`).

### 3.1 O fallback RDMA→TCP do gate 2 — mecanismo identificado + fix do RC

**Evidência (log/worker7.log, run 7):**

```
l=0 seq=1 rdma round=1 sync=1 ok=1        ← 1º big gate PASSOU por RDMA
l=1 seq=2: timeout waiting for bulk RDMA round (10/11 recvs, send=1)
                                               ← 1 chunk de 16 KiB perdido
l=1 seq=2 rdma round=0 sync=0 ok=0        ← fallback TCP (5 s; round timeout é 5 s por design)
```

**Mecanismo:** o UC (unreliable connected) perde 1 mensagem de 16 KiB no
burst de 11 do 2º gate (10/11 recvs = 1 chunk absorvido pelo silêncio —
sem PFC, `rx_ecn_mark: 0` no líder, sem retransmissão em UC). Já visto
nos dois lados em runs diferentes (run 6 líder 10/11; run 7 worker
10/11). O fallback TCP coordenado cobre corretamente (0.2 ms/gate após o
fallback) — custo real: 5 s/run + prefill por TCP.

**Fix do RC (2026-08-17, commit desta sessão):** o plan §6.3 pede a
evaluação UC vs RC (RC retransmite o chunk perdido). O RC estava
bloqueado desde o probe 2026-08-14 por `modify RTR: Invalid argument` —
mas a causa NÃO era o kernel: a receita raw-verbs setava a política de
retry (timeout/retry_cnt/rnr_retry) na transição **RTR**, quando a receita
canônica (rdma-core `ibv_rc_pingpong`, que FUNCIONA neste NIC — 11 µs/iter
em loopback) a seta na **RTS** (+ `max_dest_rd_atomic`/`max_rd_atomic`).

Corrigido: RTR carrega só `min_rnr_timer` + `max_dest_rd_atomic` (mask
`IBV_QP_MIN_RNR_TIMER|IBV_QP_MAX_DEST_RD_ATOMIC`); RTS carrega
timeout=14/retry=7/rnr=7/max_rd_atomic=1 (mask
`IBV_QP_TIMEOUT|RETRY_CNT|RNR_RETRY|MAX_QP_RD_ATOMIC`).** `make vulkan` +
`DS4_TP_RDMA_RC=1 tests/test_tp_rdma_bulk` = 3 rounds de 2 MiB VERDES em
loopback no ROÇEP1S0F0 real; UC default e a injeção de falha assimétrica
(`DS4_TP_TEST_RDMA_FAIL=1`) seguem verdes; parity 1793/1793.

RC permanece opt-in (`DS4_TP_RDMA_RC=1`) até validar no PAR (o worker tem
outro kernel/driver — conferir se aceita a mesлma receita; se verde,
ligar o default e eliminar o custo de 5 s/run).

### 4. Decode TP — números da primeira vez funcional (run 6/7)

- 12.49-12.97 t/s = **1.42-1.48× o solo (8.78-8.84 t/s)**.
- Gates: 0.0-0.1 ms por gate — muito abaixo do alvo de overhead <2%
  (86 gates/token; o orçamento de ~60 ms/token do decode faz 0.1 ms
  irrelevante).
- Chains: somente as camadas com MoE passam por gate; o prefill TP
  completo (43 camadas) roda com arrivals 20-30 ms e zero faults.

### 5. A divergência do output (QUESTÃO ABERTA — o próximo passo)

Par: "**H**ello m**m**, , **user**" (1º token "H" e 7º "user" batem com o
solo). Solo: "**H**mm, the **u**ser just said \"" — esperado: "Hmm, the
user just said \"" tem tokens 3, 3955, 361, 582, 3778, 924, 3362, 582.

Duas hipóteses (o harness decide):
1. **Drift de ordem de soma dos parciais TP** (aceitável): o par soma
   moe0+moe1+shared em kernels/ordens diferentes do solo; flips de
   argmax acontecem quando o top-2 é próximo. O drift CPU↔GPU já
   documentado (AUDIT-2026-08-13-vulkan-logit-drift) tem a mesma classe.
2. **Bug restante no decode TP** (a corrigir): suspeitos — (i)
   `attention_output_q8_tp` (layout dos heads por rank e offsets
   out_a/out_b); (ii) o merge dos logits-half (ordem worker→líder); (iii)
   o kslice do shared expert.

Critério do harness: `tests/logits_dump` imprime por passo argmax,
argmax_logit, hash FNV dos logits e top5. Se a partir do passo 1 os
logits diferirem > ~1e-4 rel → **bug** (investigar os 3 suspeitos). Se
≤ ~1e-6 → drift documentado — aceitar com o gate local-golden.

**Referência solo coletada e REPRODUZIDA byte-a-byte** (2026-08-17,
mesmo binário md5 6c619399): `/tmp/solo-steps.txt` ===
`log/solo-steps-2026-08-16.txt` (hash FNV/top5 idênticos) — o harness
rebuildado está validado antes do run do par.

### 6. Estado do repo/binários

- HEAD no commit: `5f2407d` (antes dos fixes). **Nada commitado na sessão
  de 2026-08-16**; os fixes da sessão + este audit + o handoff são
  commitados na sessão de 2026-08-17 (ver `git log` a partir daqui).
- Binário `ds4` local (2026-08-17, após o fix do RC):
  md5 `32b6287350220cbe6ba5de5359a87c15` (o tree reproduz
  `6c619399…` ANTES do fix do RC; o fix do ds4_tp.c mudou o binário —
  os dois nós precisam do MESMO novo md5).
- Harness: `/tmp/logits_dump` md5 `57587d1dfe171a29bd5514cfbb5e02e1`.
- Suíte local green (2026-08-17, pós-rebuild): parity 1793/1793,
  layer_pack 97/97, mgpu 101/101, gpu_args OK.
- Logs preservados em `log/`: `worker7.log` (run 7),
  `solo-ref-2026-08-16.log`, `solo-steps-2026-08-16.txt`,
  `pair-harness-2026-08-16.log`, `leader-harness-run.log`,
  `worker6.log`, `worker.log` (1ª tentativa do harness — bug (b)).
- /tmp (perecível entre reboots, já limpo): logits_dump, run-harness.sh,
  gdb dumps, gguf_list.py/gguf_tensors.txt, monitor-pair.sh.

### 7. Lições incorporadas (para não repetir)

1. **Push constants: o host e os shaders DEVEM compartilhar a mesma
   struct (layout idêntico) — nenhum `pad` implícito.** C ou GLSL
   alinham campos de 64 bits a 8 B; um uint32 a mais no meio desloca o
   resto. Comentar o layout byte-a-byte nos dois lados (o próprio fix
   adicionou o comentário com offsets `clamp@96, n_expert@100,
   tp_base@104, tp_count@108`).
2. **O dmesg é imprescindível para fault de GPU**: sem ele, um page fault
   + watchdog parece um "stall" ou um bug de performance. O primeiro ato
   do diagnóstico de stall de GPU é `journalctl -k` (guardado do boot
   anterior).
3. **O mapeamento VA→tensor via gdb + parse do GGUF fecha a causa raiz**
   (fault em VA fixo → offset no arena → tensor do GGUF): muito mais
   rápido do que instrumentar o kernel.
4. **O worker nunca faulta por design** (slice maior + ids fora do slice
   caem em memória mapeada): um par "verde" do lado do worker NÃO valida
   o líder. Conferir faults nos DOIS nós.

### 8. Próximos passos (dependem do worker — usuário carrega a build)

1. **Harness no par** (decidir drift vs bug). `DS4_TP_RDMA_RC=1` nos DOIS
   nós se quiser testar já o RC (o fix da §3.1) — senão UC+tcp-fallback
   segue OK.
   - Líder: `/tmp/logits_dump ds4flash.gguf 8 /tmp/pair-steps.txt leader 60`
   - Worker: CLI normal (MESMO binário md5 `32b6287350220cbe6ba5de5359a87c15`).
   - Comparar com `log/solo-steps-2026-08-16.txt`; critério do §5.
2. **Evaluação RC no par** (§6.3 do plan): `DS4_TP_RDMA_RC=1` no worker
   CLI + líder; se o 10/11 do gate 2 sumir (−5 s/run), ligar RC como
   default. Conferir o RTR/RTS debug line nos dois nós (não pode ter
   errno).
3. **Scaling real** (plan §6.5): prefill 1024 + decode 100+ tokens,
   `--debug-hash 10`; alvos: decode ≥1.5× solo, prefill ≥1.8×, gate
   overhead <2% (medir, não chutar). `DS4_TP_GATE_TRACE=1` + monitor.
3. **Pendências conhecidas** (não bloqueiam):
   - Fallback RDMA→TCP de 5 s no gate 2 de TODA run (§5.3 do handoff
     2026-08-15): `ethtool -S enp1s0f0np0 | grep -i pfc` nos 2 nós —
     decidir UC vs TCP-only.
   - Memória do worker "nerfada" para 6800 MT/s pelo usuário — reverter
     quando quiser; não afeta o bug.
4. **Medir hot experts** (plan 6.2 v2): com as stats de roteamento das
   runs, conferir se o split 60/40 por range contíguo é razoável ou se a
   popularidade dos experts pede rebalanceamento.