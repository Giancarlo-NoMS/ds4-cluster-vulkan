# HANDOFF 2026-08-14 — 2-node TP-EP RDMA run (porta 50052)

> Escrito às ~21:20 (-03) pelo assistente (pi), **antes do 2º run do par**,
> a pedido do usuário, para que qualquer travada não perca o contexto.
> Log técnico completo: `plan.md` §7.18 (crash) e §7.19 (hardening).
> Este arquivo é o **ponto de retomada**.

---

## 1. Estado imediato

- **Líder (esta máquina)** — `ai-terminator`, 10.10.10.1, Ryzen 5 8600G/760M,
  96 GB (91 visíveis). Antes do run: GTT ~55 MB, `free -g` = 85-88 livres,
  sem processos ds4 ativos. `vm.compact_unevictable_allowed=0` ✓
  (boot: `ttm.pages_limit=23068672` (88 GiB), `amdgpu.lockup_timeout=60000`).
- **Worker** — `cachyos` (hostname cachyos-x8664), 10.10.10.2, 8700G/780M,
  48 GB. Foi power-cycleado após o 1º crash; usuário relançou o ds4 worker.
  ⚠ **VERIFICAR antes de julgar falhas**: (a) o binário do worker é o novo
  (com o hardening `434a760`)? (b) o grub dele ainda tem
  `amdgpu.lockup_timeout=1000000` (1000 s — recomendado mudar para 60000)?
  O SSH líder→worker NÃO funciona (chave não autorizada — `Permission
  denied`); só ping. Não dá para inspecionar remotamente.
- **Repo (no líder)**: HEAD `f1c3284` (plan §7.19); hardening `434a760`.
  Parity 1793/1793. `test_vk_tp` ~2/3 verde (flake local do GPU compartilhado —
  o par é o teste autoritativo). **Zero ring resets** na bateria de testes
  (antes, o artifact local resetava o ring a cada ~61 s).

## 2. O que aconteceu no 1º run (19:56-20:03, HEAD `c456409`)
1. Worker conectou (`worker connected, transport=rdma`) — o usuário viu no worker.
2. O **primeiro gate** (layer 0 gate 1 seq 1, big gate do prefill) teve o
   exchange RDMA **nunca completado**: `timeout waiting for bulk RDMA round
   (0/11 recvs, send=1)` — o worker nunca entregou os 11 buffers.
3. O service thread do líder só escreveria o release após o timeout de
   **300 s** (`DS4_TP_DEFAULT_TIMEOUT_SEC`), mas o watchdog do líder é
   **60 s** → ring reset às 20:03:03 → **display morreu** (~20:01:53,
   `Not enough memory for command submission!` no teardown do Xorg) →
   RADV device lost → prefill morto no layer 8.
4. Worker: GPU **também pendurada** (hung tasks 20:05:11: `dma_fence` waits
   em `amdgpu_hmm_invalidate_gfx` + `drm_atomic_helper_wait_for_fences`) —
   watchdog dele é 1000 s, nunca disparou → congelado até power cycle.
5. O ds4 do líder ficou preso (`wait_woken`) segurando 54.4 GiB GTT; foi
   morto (SIGTERM) e a máquina drenou para 55 MB.

**Causa raiz da morte do display**: timeout de exchange (300 s) > watchdog
(60 s) + spin-wave **sem limite**. Qualquer release perdido = ring hang =
display morto.

## 2c. RUN 3 (21:57, com hardening) — 6/11 + fault determinístico em AMBOS os nós

1. **`6/11 recvs`** (antes 0/11): o worker ENVIOU — 5 chunks se perderam no
   wire. **UC QP + link sem PFC = drops silenciosos sem retransmissão**
   (exatamente o risco do §6.3).
2. **GPUVM fault determinístico em ambos**: líder `0x80039abba000` (layer 18,
   mesmo endereço do run 2 — não era o loop de teste!) e worker
   `0x800207276000` (layer 12), ambos PERMISSION_FAULTS 3 no
   **ratio-4 compressor state refresh** / attention batch encode. CS
   cancelado, sem ring reset, processo saiu sozinho (hardening OK), worker
   NÃO congelou (novo binário + watchdog).
3. **Teoria principal**: o fault é a CASCATA do exchange falho — partials
   stale → combine com lixo → router do layer seguinte seleciona experts
   lixo → tabela de endereços com ids inválidos → leitura em gap do shard
   (os gaps = faixas de experts do peer). Se o RC fizer o gate 1 passar,
   o fault pode sumir. Se persistir, o dump de spans resolve o endereço.
4. Worker: `vm.compact_unevictable_allowed=1` no log (⚠ risco kcompactd,
   regra §7.2e#27 — SETAR 0!) e `ctx=32768` (KV 0.78 GiB, não adotou o 512
   do líder — o comando do worker deve ter `-c 32768`; apertado no nó de
   48 GB mas passou).

## 2d. Fixes do run 4 (commit `ebd4c05`)

- **RC por padrão** no transporte RDMA (`DS4_TP_RDMA_UC=1` força UC):
  retransmissão cobre perda de wire e a corrida de recvs-atrasados
  (timeout 14, retry_cnt 7, rnr_retry 7, min_rnr_timer 1 no RTR).
- **`DS4_VK_DUMP_SPANS=1`**: imprime a tabela de spans (host + gpu addr)
  após o registro do modelo — resolve endereços de fault contra gaps.
- Validado: parity 1793/1793; test_vk_tp RDMA sobe QP RC limpo (flake
  local do GPU compartilhado inalterado — o par é o teste).

## 2e. Protocolo do RUN 4

1. Copiar o binário NOVO (commit `ebd4c05`) para o worker (self-contained,
   SPIR-V embutido).
2. NO WORKER: `sudo sysctl vm.compact_unevictable_allowed=0` (+ persistir:
   `echo 'vm.compact_unevictable_allowed=0' | sudo tee
   /etc/sysctl.d/99-ds4.conf`).
3. Worker: mesmo comando do run 3 (log em `~/worker.log`).
4. Líder: `DS4_VK_DUMP_SPANS=1` no comando — se o fault persistir, os
   spans resolvem o endereço (grep no leader.log: `span N: host ... gpu
   0x...`).
5. Resultados esperados: (a) gate 1 passa (RC) → prefill completo →
   **ambos os bugs eram a perda UC**; (b) gate passa mas fault persiste →
   o dump de spans identifica o tensor/gap culpado.

## 2f. RUN 4 (23:1x) — RC quebrado no kernel + fallback coordenado (commit `25108fd`)

- **RC raw-verbs quebrado neste kernel**: mlx5 rejeita até a transição RTR
  mínima (EINVAL, `state only` — probe isolado provou; não são os retry
  attrs). RC fica atrás de `DS4_TP_RDMA_RC=1` para um kernel futuro.
- **Volta ao UC + sobrevivência à perda**: fallback TCP coordenado (byte de
  status + ack em duas fases sobre o data_fd — o ack impede o status read
  pendente do peer de comer o header do fallback; desync que custou 3
  rodadas de debug), round limitado (gate timeout 20 s), reads com deadline
  (status 15 s; invariante: spin bound 40 s > 20 + 15 — o gate completa ou
  falha limpo, nunca corrompe), e RDMA desabilitado para a sessão após
  falha (recvs UC pendentes engoliriam a próxima rodada FIFO-wise).
- **Recv-window armada no setup do transporte** (não no primeiro gate): a
  corrida de arming dropava a 1ª mensagem do rank rápido TODA rodada local
  (RDMA test 0/5 → 5/5 com o fix). O bulk path drena a janela antes de
  postar os recvs dele (drain_decode_window existente).
- test_vk_tp: barreira de página compartilhada (mmap antes do fork — a de
  arquivos tinha race e pendurava), spin ~56 s < watchdog 60 s, e
  `DS4_TP_TEST_RDMA_FAIL` (worker reporta FAIL após round bom → validação
  do fallback assimétrico 3/3 verde — o cenário exato da perda do par).
- Parity 1793/1793; flake TCP local inalterado (artifact GPU compartilhado).
- **PROTOCOLO RUN 5**: copiar `25108fd` para o worker, relançar worker com
  log, líder com `DS4_VK_DUMP_SPANS=1`. Esperado: gate 1 passa (fallback
  cobre a perda UC) → prefill segue → OU completa OU o fault do compressor
  aparece com os spans para resolver.

## 2g. RUN 5 (23:5x, commit `25108fd` + `DS4_VK_DUMP_SPANS=1`) — RESULTADO

**Milestone: o fallback coordenado disparou no par pela primeira vez**
(log: `LOGS-2NODE-2026-08-14/leader-run5.log`):

1. `timeout waiting for bulk RDMA round (4/11 recvs, send=1)` — perda UC
   de novo (desta vez 4/11).
2. `RDMA big gate seq 1 failed — TCP fallback, RDMA disabled for the
   session` — o mecanismo funcionou no hardware real ✓.
3. MAS o gate ainda falhou (`TP gate exchange failed (layer 0 gate 1
   seq 1)`) e o GPUVM fault do layer 18 reapareceu
   (`0xffff80039abb8000`, PERMISSION_FAULTS 3).

**Resolução do endereço contra o dump de spans (132 spans no log):**
o fault está num **GAP entre spans do shard** — span 101 termina em
`0xffff80039ab90000`, span 100 começa em `0xffff80039ac00000` — o fault
`0xffff80039abb8000` está 0x28000 dentro desse gap de 448 KiB (= a faixa
de experts do WORKER, ausente no arena do líder). Não é o compressor em
si — é a **cascata do gate falho**: combine com partials stale → router
seleciona experts lixo → leitura num endereço full-model que cai no gap.

**Por que o gate falhou apesar do fallback (análise de amanhã):** a fase
TCP do fallback é SEM DEADLINE — o exchange total (round 20 s + skew do
worker + TCP bloqueante) ultrapassou o spin bound (40 s) → o spin saiu
cedo → combine com lixo → cascata. O invariant quebrado: o fallback
precisa de deadline na fase TCP (total ≤ 35 s = 20 gate + 15 status).

**Fix de amanhã (1º item):** deadline nas leituras TCP do fallback (usar
o mesmo `DS4_TP_STATUS_TIMEOUT` ou um novo) — o gate ou completa (spin
espera, dados certos, sem cascata) ou falha limpo (abort, sem display
risk). Depois: investigar o SKEW do worker (por que o gate-1 dele começa
10+ s depois do líder).

## 2h. SHUTDOWN 2026-08-14 — checklist antes de desligar (continuação amanhã)

1. **Logs preservados** (fora de /tmp, que é tmpfs):
   - `HANDOFF-2026-08-14-2node.md` (este arquivo, versionado no repo) ✓
   - `plan.md` §7.18-§7.20 (histórico técnico) ✓
   - `/home/terminator/ds4/LOGS-2NODE-2026-08-14/leader.log` + worker.log
     (copiar de /tmp antes do shutdown!)
2. **Nenhum processo ds4/test_vk_tp rodando** (pgrep limpo) e GTT drenado
   (mem_info_gtt_used pequeno, `free -g` ≥ 86).
3. **Worker**: confirmar que o binário copiado é o `25108fd` (ou o que
   estiver commitado) e que `vm.compact_unevictable_allowed=0` está ativo
   (o log do worker mostrou =1 no run 3!).
4. **Retomada amanhã**: ler §1-§2g deste arquivo + plan.md §7.18-§7.20;
   estado dos commits no `git log --oneline -12`; próximo passo = decidir
   o resultado do run 5 (fallback funcionou? fault do compressor resolveu
   com o dump de spans?).

## 2b. RUN 2 (21:22-21:51, com hardening `434a760`) — 0/11 + loop de teste

1. **Exchange do gate 1 falhou DE NOVO: `0/11 recvs, send=1`** — o worker
   NÃO entregou a bulk de novo. Reproduzível, não foi acaso. O run morreu
   limpo no leader (sem ring hang do spin — o hardening funcionou: release
   ≤ 20 s), MAS:
2. **Um LOOP de `test_vk_tp` rodou NESTA máquina de ~21:23 até ~21:31**
   (PIDs 126994→127362, um ring timeout a cada ~60 s, `Process test_vk_tp`
   no kernel) — resets do ring repetidos DURANTE o run do par → o ds4
   levou device lost no layer 18 (submit cancelado pelos resets do teste).
   Origem não identificada (sem cron/timer/histórico; usuário nega) —
   provável resquício da sessão anterior (o loop morreu; `pgrep -a
   test_vk_tp` limpo). **ANTES DE TODO RUN DO PAR: `pgrep -a
   test_vk_tp && pgrep -a ds4` — nada de testes locais durante o par**
   (mesmo GPU!).
3. **ds4 wedged pós-device-lost entrou em ciclo de retry patológico**: o
   processo continuou vivo e passou a causar ring timeouts do PRÓPRIO ds4
   (21:49:52, 21:50:54, ~60 s de período) — resubmitia CS pendurada (spin)
   em loop. Morto com `kill 130444`; GTT drenou; display sobreviveu.
   **Regra: após um device lost no par, matar o ds4 imediatamente**
   (`pgrep -a ds4` + `kill`), não deixar em retry. (Causa exata do hang do
   retry: em aberto — o release deveria sair em ≤ 20 s mesmo no retry.)
4. GPUVM fault reportado pelo RADV do ds4 (`0x80039abba000`, CLIENT TCP,
   PERMISSION_FAULTS 3) — provável vítima da confusão de resets do teste
   (não confirmado como bug próprio).
5. **Worker travou DE NOVO com o binário NOVO** (usuário confirmou) — e o
   log se perdeu de novo (/tmp é tmpfs; reboot apagou). Usuário ajustou o
   limine para `amdgpu.lockup_timeout=60000` (antes 1000000) — **precisa
   de reboot para valer**.

   **Hipóteses para o travamento do worker com o hardening ativo** (o spin
   limitado + release ≤ 20 s não impediu):
   - **(A) kernel rank-1 trava ANTES do gate 1** (loop infinito de shader
     no caminho worker-only — filtragem MoE tp_base/tp_count ou head-split
     em escala real). O spin bound não ajuda (a GPU nem chega ao spin).
   - **(B) perda unidirecional RDMA worker→líder** (UC QP/sem PFC): o
     worker acha que a exchange dele completou (recebeu a bulk do líder),
     o líder fica com 0/11; o travamento do worker seria um 2º evento.
   O log persistente do worker (item 6) decide: se o worker morreu no
   layer N com device lost → (A) no kernel N; se o worker completou a
   exchange e travou depois → (B) ou outro kernel.
6. **LOG DO WORKER É O PRÓXIMO PASSO OBRIGATÓRIO** — agora em `~/worker.log`
   (persistente). Com o watchdog de 60 s ativo, um hang do worker se
   auto-recupera e o RADV imprime o layer/op (`gpu layer N ... failed` +
   fault stats), nomeando o kernel culpado.

## 3. Fixes aplicados (commit `434a760` — no líder; copiar ao worker!)

- `vk_tp_spin.comp`: spin **limitado** — push constant `bound` (sondas
  atômicas, ~8 µs cada; default 5.000.000 ≈ 40 s < 60 s watchdog; `0` =
  ilimitado). Estourou → sai do loop → engine aborta via
  `ds4_gpu_tp_failed()` — nunca pendura o ring.
- Service thread (`ds4_vulkan.c`): **deadline no arrival** (90 s default,
  `DS4_VK_TP_ARRIVAL_TIMEOUT`; 0 = infinito) — GPU travada antes do gate
  falha o gate e escreve o release; exchange é pulado se o arrival não
  chegou (re-check antes do exchange).
- `ds4_tp.c`: `DS4_TP_GATE_TIMEOUT_SEC = 20` (env `DS4_TP_GATE_TIMEOUT`)
  nos 3 deadlines de exchange (row-gate wait, decode-window drain, bulk
  round). Dials continuam 300 s. Com release ≤ 20 s, o ring completa antes
  do watchdog mesmo no pior caso.
- `test_vk_tp.c`: envs do artifact local — spin ~44 s (**abaixo** do
  watchdog → falha limpa em vez de ring reset), arrival 150 s, gate
  timeout 120 s (modo FULL).

## 4. Comandos de lançamento

### Líder (rodar NESTA máquina, /home/terminator/ds4)

```bash
rm -f /tmp/leader.log && \
nohup ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -p "Hello there" -n 8 \
  --seed 42 -c 512 > /tmp/leader.log 2>&1 &
```

### Worker (10.10.10.2, diretório do ds4 dele) — SEMPRE com log redirecionado

⚠ **NUNCA usar /tmp para o log** — é tmpfs, o reboot apaga (run 2 perdeu o
log assim). Usar `~/worker.log` (ou /var/log).

⚠ **Flags corretos**: o worker usa `--coordinator HOST PORT` (NÃO
`--connect`; o flag no ds4_tp.c:487 valida `--role worker` +
`--coordinator`).

```bash
rm -f ~/worker.log && \
nohup ./ds4 --cuda --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -p "Hello there" -n 8 \
  --seed 42 -c 512 > ~/worker.log 2>&1 &
```

(`--tp-expert-percent` e `--role` obrigatórios e devem concordar com o líder;
confirmar os flags exatos do run anterior com `grep ds4 ~/.bash_history`.)

## 5. Se travar de novo — checklist de diagnóstico (nesta ordem)

1. `cat /tmp/leader.log` — procurar: `worker connected`, `TP gate exchange
   failed`, `timeout waiting for bulk RDMA round`, `device lost`,
   `CS has been cancelled`.
2. `journalctl -k -b --since "HH:MM" | grep -iE "amdgpu|ring|reset|timeout|
   drm|mlx5|rdma|wedged|CS has|fence"` — ring timeout? GPUVM fault?
3. Worker (se travar): power cycle; **antes de religar**, copiar
   `journalctl -k -b -1` (boot anterior) e `/tmp/worker.log` (se o disco
   aguentar) — ou anotar as linhas. É a única forma de fechar a pergunta
   em aberto (§7).
4. `ss -tnp | grep 50052` — conexões ainda ESTAB (processo vivo vs morto).
5. `free -g` + `cat /sys/class/drm/card1/device/mem_info_gtt_used` —
   drenagem pós-run (esperar ≥ 86-88 livres antes de outro run pesado).
6. `gpu_busy_percent` — GPU ociosa (~0-5) = nada rodando.

## 6. Interpretação de falhas (com o hardening ativo)

| Sintoma | Significado |
|---|---|
| `TP gate exchange failed` + run aborta em ~20-40 s, display vivo | **Comportamento correto** do hardening — a falha foi limpa. Olhar o log do worker para o gatilho |
| Ring timeout no líder (60 s) | Não deveria ocorrer mais (release ≤ 20 s, spin ≤ 40 s) — se ocorrer, bug novo no caminho de release |
| Worker congelado SEM ring timeout | Watchdog 1000 s ainda ativo (grub não alterado) ou kernel worker-only travou antes do gate (filtragem MoE tp_base/tp_count, head-split) |
| `0/11 recvs` de novo | Worker não chegou ao gate ou o RDMA dele falhou — log do worker decide |

## 7. Pergunta em aberto (única)

**Por que o worker nunca entregou a bulk no 1º run?** (a) GPU dele travou
antes do gate (kernel worker-only — MoE com tp_base/tp_count ou head-split
em escala real) ou (b) caminho RDMA do worker (post_send/UC). O log do
worker (que se perdeu por falta de redirect) responde. Com o hardening,
uma recorrência agora morre limpa e o log fica.

## 8. Resumo da conversa (para retomada rápida)

1. **Contexto**: usuário rodou o 1º run 2-node TP-EP RDMA (porta 50052,
   60/40, `--transport rdma`). Worker conectou; no instante, o líder perdeu
   o vídeo e voltou sem a sessão; worker congelado.
2. **Diagnóstico no líder**: `/tmp/leader.log` + kernel — device lost
   (ring reset 20:03:03, watchdog 60 s), prefill morto no layer 8, exchange
   do gate 1 falhou (0/11 recvs, timeout 300 s > watchdog), ds4 preso com
   54.4 GiB GTT (morto; máquina drenou). `test_vk_tp` às 19:55:44 já tinha
   causado um ring reset — artifact local é hang real de ring.
3. **Evidência do worker** (log do kernel, pós-reset): GPU também pendurada
   (hung tasks ~20:03:11); watchdog 1000 s nunca disparou; sem log do ds4
   (não foi redirecionado). USB re-enumerações periódicas = hub velho, não
   é crash.
4. **Causa raiz**: exchange timeout 300 s > watchdog 60 s + spin sem limite
   → qualquer release perdido = display morto.
5. **Fixes** (commit `434a760`): spin limitado (40 s), arrival deadline
   (90 s), gate timeout 20 s. Validado: parity 1793/1793, zero ring resets.
6. **Ações recomendadas ao usuário** (algumas já feitas): worker com
   `lockup_timeout=60000` no grub; worker sempre com log redirecionado;
   re-run do par com o mesmo comando.
7. **Agora**: usuário relançou o worker; líder será lançado a seguir (ver
   §4). Monitorar `/tmp/leader.log` (arena copy → `waiting for worker` →
   `worker connected` → prefill → `-n 8` tokens ou falha limpa).
