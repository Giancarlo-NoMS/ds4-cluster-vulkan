# HANDOFF — Fase 6 TP-EP: estado completo e histórico (2026-08-15, fim do dia)

> **ATUALIZAÇÃO 2026-08-16 00:35 (fim da sessão pós-auditoria stream-ordered):**
> HEAD **`e239ea8`** (pendências de docs/logs desta sessão NÃO commitadas —
> ver §7 do AUDIT-2026-08-16-fase6-layer4-stall.md), binário `ds4` md5
> **`ce970eb33d8b7b75f6d98d252148b853`** (o worker rodou e239ea8).
> **LEIA PRIMEIRO: `AUDIT-2026-08-16-fase6-layer4-stall.md`** — a análise
> completa da sessão. Resumo: (1) o fix do wait do gate (audit anterior §2)
> FUNCIONA no par — end_done sincronizado com o exchange, aborte limpo e
> imediato nos dois nós, sem garbage/device lost (2 runs); (2) o touch do
> arena agora usa sub-CSs de 2 GiB (o CS único de 75 GiB levava 60.15 s e
> estourava o watchdog; agora 226.8 ms) e o SOLO roda completo (prefill
> 9.18 t/s, gen 10.31 t/s); (3) **BLOQUEIO NOVO: stall determinístico de
> ~61-62 s na camada 4 do líder (2/2 runs)** com o GPU a 3% de busy (idle)
> — o worker passou a mesma camada em 22 ms; (4) **fato não explicado:** o
> busy do card1 ficou 99% por ~61 s DURANTE a cópia do arena (período sem
> submits do ds4) — 61 s ≈ watchdog (60 s) ≈ stall (61.6 s); sem dmesg
> (sudo) o mecanismo não fechou. Hipóteses H1-H5 + ordem de teste no audit
> §5-§6: dmesg com sudo → amostrar o Xorg (PID 824) → A/B do touch
> (`DS4_VK_NO_ARENA_TOUCH=1`) → A/B do display → re-touch pós-hello →
> `--tp-expert-percent 50`. Testes locais green (incl. `DS4_TEST_GAP_S=65`
> no test_tp_arrival_slots: gap idle de 65 s NÃO reproduz). Logs da run 2
> preservados: `log/leader.log`, `log/worker.log`, `log/monitor-layer4-stall.log`.
> O run da run 2 morreu sozinho; memória 88 GiB livres; worker precisa do
> md5 acima antes de qualquer rerun.

---

Documento de transição de sessão. Contexto da sessão anterior esgotado; este
arquivo contém TUDO o necessário para retomar: arquitetura, histórico das
runs 16-27, causas raiz, fixes, estado do repo/binários, pendências e
próximos passos. Leia também `plan.md` §6 (fase 6), `AUDIT-2026-08-15-fase6-code-audit.md`
e `AUDIT-2026-08-15-fase6-pair-status.md` (histórico das runs 1-16).

---

## 1. Status executivo (momento exato da escrita)

- **A implementação TP-EP do par (líder 8600G/760M + worker 8700G/780M,
  25GbE RoCEv2 UC) está FUNCIONAL nos gates** — o prefill layer-major
  atravessa camadas a ~20-30 ms/camada com exchanges RDMA de 0.2-0.4 ms
  (run 26: camadas 10-15 verdes; runs 22-27: camadas 0-9 sempre verdes).
- **Nunca completamos um prefill de 43 camadas + decode.** O bloqueio
  atual: **stalls de ~40-58 s de "first-touch"** (CPU-side) em camadas cujas
  páginas do modelo ainda não foram tocadas (ver §5.6), que estouram
  timeouts e causam device lost. Timeouts atuais (commit `1c1d18d`):
  arrival 60 s, exchange gate 43 + status 15 = 58 s, header 15 s.
  A run 27 (binário `3d57fab`) falhou: leader camada-10 stall 57.5 s
  (coberto), depois **device lost no submit da camada 11**; worker
  congelou na camada 16 (first-touch 40.9 s).
- **A arquitetura de gates antiga (flag/spin) está MORTA e substituída
  por gates stream-ordered com timeline semaphore** (§3) — 3 modos de
  falha de coerência CPU↔GPU em 3 runs mataram o design anterior.
- **Pendência imediata:** diagnosticar o device lost da camada 11 (run
  27, §5.7) e/ou eliminar os stalls de first-touch (§5.6) — possivelmente
  pré-tocando as páginas do modelo no load (mlock/leitura), ou warm-up
  de páginas por camada. Depois: run completa → decode → medir scaling.

---

## 2. Ambiente e regras de segurança (CRÍTICO — leia antes de rodar)

| Item | Valor |
|---|---|
| Líder (esta máquina) | 8600G / Radeon 760M (RADV PHOENIX), 96 GB RAM (~91 visível) |
| Worker | 8700G / Radeon 780M, 48 GB; IP 10.10.10.2; **sem SSH** (porta 22 recusada) |
| Rede | 25GbE RoCEv2 **UC** (rocep1s0f0, gid index 4); worker dial o líder |
| Modelo | ds4flash.gguf (DeepSeek-V4-Flash IQ2XXS), 80.76 GiB, 43 camadas, embd 4096 |
| Arena líder | 51.56 GiB (60% dos experts); worker 37.39 GiB (40%) — split 60/40 |
| Slab gates | ~14 MiB (43 camadas, embd 4096), flags_off=2819440 |

Regras (AGENT.md + plan.md):
1. **UM run pesado por vez.** `free -g` deve mostrar ≥ 86-88 GiB livres
   antes de rodar (páginas TTM drenam lazy; dois arenas = oops do display).
2. `vm.compact_unevictable_allowed=0` (verificar: `cat /proc/sys/vm/...`).
3. `amdgpu.lockup_timeout=60000` (watchdog de 60 s — central nos bugs).
4. `pkill -f "ds4 --cuda"` casa com o próprio bash — usar `pgrep`.
5. Testes seguros a qualquer hora: `tests/test_vulkan_parity`,
   `tests/test_tp_arrival_slots`, `tests/test_vk_clock`, layer_pack,
   mgpu, gpu_args. (test_vk_tp = 2 processos numa GPU — flaky por
   serialização shared-GPU, ver §5.8.)

**Comando do líder (sempre o mesmo):**
```bash
cd /home/terminator/ds4 && rm -f /tmp/leader.log && DS4_TP_GATE_TRACE=1 \
nohup ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
--transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 60 \
-m ds4flash.gguf -p "Hello there" -n 8 --seed 42 -c 512 > /tmp/leader.log 2>&1 &
```
Worker: mesmo comando com `--role worker --coordinator 10.10.10.1 50052`,
SEM `-p`. **O worker precisa do binário com o MESMO md5** — o usuário
sincroniza manualmente (não há SSH). **Sempre perguntar/avisar o md5.**

---

## 3. Arquitetura atual dos gates: STREAM-ORDERED com TIMELINE SEMAPHORE

(commit `9e56ab9`; substitui o design flag/spin morto)

**Design** (toda a sincronização é do driver — zero flags, zero spins,
zero coerência manual):

```
engine:  [kernels pré-gate] → kick → [kernels pós-gate/combine] → end_commands
kick    : ds4_vk_gate_kick() — submete o batch pré-gate SEM esperar; o
          sinal do timeline DESTE submit É o arrival marker. Enfileira o
          request {arrival_tl, signal_tl}.
service : vkWaitSemaphores(arrival_tl, timeout=60 s) — driver-mediated,
          sem polling; exchange (RDMA→TCP fallback); vkSignalSemaphore
          (signal_tl) — API host, imediata.
wait    : ds4_gpu_tp_big_gate_wait() = no-op. O PRÓXIMO submit (o batch
          do combine) anexa pWaitSemaphoreValues = último signal_tl do
          grupo e sinaliza acima. A ordem da fila cobre os batches
          seguintes.
falha   : o service thread sinaliza MESMO na falha (um wait nunca
          sinalizado bloquearia a fila até o watchdog); o engine aborta
          via ds4_gpu_tp_failed() antes do próximo encode (AUDIT 3.1).
```

**Plano de valores do timeline** (vk_setup.c, `ds4_vk_gate_kick` /
`ds4_vk_gate_planned_signal` / `gate_take_wait`), por grupo de gates
(kicks entre dois submits), com base = sinal do 1º batch A do grupo:
- batch A_k sinaliza `base + (k-1)` (o k-ésimo arrival)
- exchange k sinaliza `base + k + 1`
- batch B (1º submit após o grupo) espera `base + n + 1`, sinaliza `+1`

**Peças-chave:**
- `vk_setup.c`: `g_tl_mutex` (coordena o valor do timeline entre submits
  do engine e sinais do service thread), `g_gate_group_base/pending`,
  `ds4_vk_gate_kick()`, `ds4_vk_gate_planned_signal()`,
  `ds4_vk_gate_reset()`, `ds4_vk_timeline_host_wait_timeout(value, ns)`,
  `ds4_vk_timeline_signal_host()` = **`vkSignalSemaphore`** (API host —
  o submit vazio da versão antiga entrava na fila ATRÁS do batch que
  espera o valor — race real, ver commit 9e56ab9). O `ds4_vk_submit_cb`
  anexa o gate_wait no submit.
- `ds4_vulkan.c`: `ds4_vk_tp_gate_enqueue()` (helper do kick),
  `ds4_vk_tp_service_thread()` (wait timeline + exchange + signal),
  `ds4_gpu_tp_gate_encode/batch_gate_encode/big_gate_kick*` (kicks),
  `ds4_gpu_tp_big_gate_wait()` (no-op).
- `ds4_tp.c`: recvs TCP fazem `tp_flush_range()` (_mm_clflush do range
  recebido) — o recv fica no L1 do service thread e o GPU/outros cores
  liam stale até ~200 ms depois (commit 9e56ab9).

**Timeouts atuais (invariantes):**
| Parâmetro | Valor | Onde |
|---|---|---|
| arrival (vkWaitSemaphores) | **60 s** | ds4_vulkan.c `arr_timeout` |
| exchange = gate + status | **43 + 15 = 58 s** | ds4_tp.c `DS4_TP_GATE_TIMEOUT_SEC` |
| header | 15 s | ds4_tp.c `DS4_TP_HEADER_TIMEOUT` |
| watchdog amdgpu | 60 s | sysfs |

---

## 4. Histórico das runs 16-27 (sintoma → causa → fix)

| Run | Binário/commit | Sintoma | Causa raiz | Fix |
|---|---|---|---|---|
| 16 | 271f5f94 (4f003ec) | fault GPUVM 0x00000000 nos 2 nós; arrival 0x0 63.8 s | translate desvia ponteiros do slab p/ o range declarado do arquivo (não mapeado, pread) | B1: identity p/ ponteiros em spans (75f25d7) |
| 17 | 05d28dd3 (13f31eb) | B6 abortou encode limpo no 1º gate (2 nós) | **g_tp_slab_span dangle** (ponteiro p/ array reallocado: 134→709 spans) | span por VALOR (13f31eb) |
| 18 | e8f6cf51 (2e1da99) | camadas 0-2 ok; camada 3: arrival nunca publicado; batch 64 s; end_done 5 s antes do release | (a) release store CPU→GPU invisível (clflush antes do store sair do store buffer → store preso no L1 da CPU); (b) clockARB() NÃO-monotônico (bound em ciclos disparava aleatório) | release = `__atomic_exchange_n` (locked, visível no L2); bound por PROBES (2e1da99) |
| 19 | 8855335b (b02b039) | camada 1 (5 s RDMA→TCP fallback): spin nunca via o release; exit code stale | atomics do spin em **workgroup scope** num buffer não-coherent → batiam no L1 do GPU (stale) e o write-back clobberava o release | `coherent` nos buffers TP (b02b039) |
| 20 | 5cdf0d25 (3d4df8b) | layer-1 ainda não via o release (5 s); progress parava ~0.5 s | atomicAdd(progress) na MESMA linha de cache do release (contenda com o xchg locked) | progress/dbg em tensor separado (ctl2); volatile+coherent; bound 12e9 (3d4df8b) |
| 21 | 5cdf0d25 | batch da camada 0 pendurou 63 s MESMO com release visto (progress=0) | incoerência flag fundamental — 3º modo de falha | **decisão: matar flag/spin; stream-ordered timeline (9e56ab9)** |
| 22 | 7a6327b3 (9e56ab9) | **stream-ordered FUNCIONA**: camadas 0-9 verdes ~25-30 ms/camada; camada 10: 28 s de compile → estourou arrival 30 s | 1º uso de kernels novos (camada comprimida) compila no primeiro dispatch | arrival 30→45 s (2e19f2c) |
| 23 | f1e4bfc9 (2e19f2c) | camada 10 líder 47 s; worker camada 16 43 s (compile) | compile 1º uso, variando com DVFS | arrival 45→55 s (67d6746) |
| 24 | 1b2baaee (67d6746) | camada 10 líder 58.7 s — MESMO com cache quente | **NÃO era compile** — TS histograma: kernels em 24 ms | warm-up de 63 pipelines no init (e0ae8b0) |
| 25 | 9298c898 (e0ae8b0) | camada 10 líder 57.6 s; warm-up 0.0 s (cache) | **first-touch das páginas do modelo** (CPU-side; kernels 24 ms) | arrival 55→60 s; gate timeout 20→43 s (1c1d18d) |
| 26 | 3d57fab (1c1d18d) | **camadas 10-15 VERDES** (líder passou a camada 10!); falha na camada 16: exchange do líder 15 s vs first-touch do worker ~42 s | first-touch do worker (camada 16, ratio-128) | coberto pelos timeouts novos (run 27) |
| 27 | 3d57fab (1c1d18d) | camada 10 líder 57.5 s (coberto); **device lost no submit da camada 11**; worker congelou camada 16 (40.9 s) | **NÃO RESOLVIDO** — ver §5.7 | — |

**Binários e commits (o worker precisa do ÚLTIMO md5):**
| Commit | md5 do ds4 | Mudança |
|---|---|---|
| 75f25d7 | (B1-B10) | translate identity, DIAG, slots, addr-0 |
| 13f31eb | 05d28dd3 | slab span por valor |
| 2e1da99 | e8f6cf51 | release locked, bound probes |
| b02b039 | 8855335b | coherent |
| 3d4df8b | 5cdf0d25 | linha separada, volatile, bound 12e9 |
| 9e56ab9 | 7a6327b3 | **stream-ordered timeline** |
| 2e19f2c | f1e4bfc9 | arrival 45 s |
| 67d6746 | 1b2baaee | arrival 55 s |
| e0ae8b0 | 9298c898 | pipeline warm-up |
| 1c1d18d | **3d57fab** | arrival 60 s, gate 43 s |
| c4e9978 | 3d57fab | docs/logs run 27 |

---

## 5. Bugs/pendências ABERTOS (o que falta para a run completa)

### 5.1 [BLOQUEIA] First-touch stalls de ~40-58 s (CPU-side) — §5.6
Camadas cujas páginas do modelo ainda não foram acessadas levam 28-58 s
no encode/submit (o GPU fica ocioso; kernels medidos em ms). Acontece a
cada run em camadas novas (líder camada 10, worker camada 16; a camada
10 do líder repetiu na run 27 mesmo após a run 26 — as páginas TTM
podem ser evictadas entre runs). **Candidatos de fix:**
(a) pré-tocar/`mlock` as páginas do arena no load (as páginas TTM são
    do driver — mlock do mapping?);
(b) warm-up por camada durante o load (um dispatch por camada antes do
    prefill);
(c) aumentar o arrival timeout além de 60 s (colide com o watchdog —
    não recomendado).
MEDIR primeiro: o stall é no ENCODE (CPU) ou no submit/wait (GPU idle)?

### 5.2 [BLOQUEIA] Device lost no submit da camada 11 (run 27)
Sequência: camada 10 stall 57.5 s (arrival coberto) → end_done il=10
ok → **submit da camada 11 → VK_ERROR_DEVICE_LOST** ("gpu layer 11
attention compressor prefill failed"). Hipóteses:
(a) o CS da camada 10 (57.5 s) encostou no watchdog de 60 s — o reset
    atrasado cancelou o CS seguinte (margem 2.5 s);
(b) o GPU entrou em runtime-PM sleep durante o stall e o wake falhou
    (o mesmo artefato do teste local — "CS cancelled, hard recovery");
(c) o first-touch + o watchdog interagiram.
A run 26 (com DS4_VK_TIME_SUBMIT=1) NÃO teve device lost na camada 11 —
suspeita de correlação com o tempo ocioso do GPU. Próximo passo:
rodar com `DS4_VK_TIME_SUBMIT=1` de novo (parece manter o GPU acordado)
e/ou verificar `dmesg` (precisa sudo) no momento do fault.

### 5.3 [MÉDIO] RDMA round falha no gate 1 de TODA run (5 s fallback TCP)
`timeout waiting for bulk RDMA round (10/11 recvs, send=1)` no layer 1
de todas as runs 18-27. O TCP fallback funciona (ok=1, +5 s). Item
pendente do audit: `ethtool -S enp1s0f0np0 | grep -i pfc` nos 2 nós
para decidir UC vs TCP-only. O run 15 teve o mesmo padrão.

### 5.4 [MÉDIO] Warm-up do pipeline cache não elimina os stalls
O warm-up (e0ae8b0) pré-cria os 63 pipelines no init (0.0-0.3 s com
cache). Os stalls NÃO são compile — são first-touch de páginas (§5.1).
O warm-up é inócuo mas inofensivo; pode ser mantido.

### 5.5 [BAIXO] test_vk_tp (2 processos numa GPU) flaky por construção
Com spins reais (ou timeline waits), os 2 processos numa GPU se
serializam (o batch de um espera o exchange do outro que espera o GPU).
O teste só "passava" quando os bugs de coerência deixavam os spins
sair cedo. Não é um bug do par (1 GPU por processo). O teste foi
atualizado com kernels pós-gate (combine-side) — os row gates passam
~50-70% — usar só como smoke test, não como gate.

### 5.6 [INFO] O teste local 43-camadas (test_tp_arrival_slots) dá
device lost aleatório por runtime-PM sleep da GPU em gaps idle — artefato
da máquina, não do código (o par não tem gaps).

### 5.7 [INFO] test_vk_clock: clockARB() não-monotônico confirmado
(delta 2^64−545301 em 25 s) — por isso o bound por ciclos morreu.

---

## 6. Testes e validação local (estado)

| Teste | Estado |
|---|---|
| tests/test_vulkan_parity | **1793/1793** ✓ (sempre) |
| tests/test_tp_arrival_slots (6×64) | ✓ 8/8 com gates stream-ordered (exchange callback = evidência do arrival) |
| idem com DS4_TEST_SLOW_EXCHANGE_MS=5000 (release atrasado) | ✓ (valida o wait do timeline) |
| idem DS4_TEST_N_LAYER=43 DS4_TEST_N_EMBD=4096 | ✓ na maioria (PM-sleep ocasional) |
| tests/test_vk_tp | flaky (shared-GPU, §5.5) |
| tests/test_vk_clock | ✓ (mede clockARB) |
| layer_pack 97/97, mgpu 101/101, gpu_args | ✓ |

Build (sem nvcc): `make vulkan` ou manual:
```bash
VCFLAGS="-O3 -ffast-math -g -march=native -Wall -Wextra -std=c99 -D_GNU_SOURCE -fno-finite-math-only -DDS4_VULKAN_BUILD -I. -Ivulkan"
cc $VCFLAGS -c -o ds4_vulkan.o ds4_vulkan.c   # etc.
cc $VCFLAGS -o ds4 ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o \
   ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o \
   ds4_vulkan.o vk_setup.o vk_mem.o vk_pipeline.o ds4_vk_stubs.o -lm -pthread -lvulkan
vulkan/shaders/gen_spv.sh   # se mexer em .comp
```

---

## 7. Logs (pasta log/, antigos em log/old/)

- `log/leader.log` = run 27 (líder); `log/worker.log` = run 27 (worker)
- `log/worker1.log`=run 23, `worker2.log`=run 24, `worker3.log`=run 25
- `log/old/` = runs 16-22 (leader.log, leader18.log, leader_16.log,
  worker*.log)
- Formato do trace útil: `tp gate trace ... rank=N layer=L gate=G
  arrival_wait=Xms` / `exchange=Yms ok=Z signal_tl=V`; `tp layer trace
  ... il=L end_done ok=Z tp_failed=F`; `submit dbg gate_wait=W
  signal=S current=C` (em DS4_TP_GATE_TRACE).

---

## 8. Próximos passos sugeridos (ordem)

1. **Diagnosticar o device lost da camada 11 (run 27)** — rodar o par de
   novo com `DS4_VK_TIME_SUBMIT=1` (run 26 não teve o fault — possível
   correlação com o estado do GPU) e capturar `dmesg` se possível.
   Alternativa: reduzir o stall de first-touch (§5.1a/b) e ver se o
   fault some.
2. **Eliminar os first-touch stalls** — pré-tocar as páginas do arena no
   load (ou warm-up por camada). Com os stalls fora, os timeouts de
   60/58 s nunca disparam e o prefill atravessa as 43 camadas em
   segundos.
3. **Run completa (43 camadas + 8 tokens de decode)** — validar o decode
   com gates stream-ordered (row gates por camada; 2 submits extras por
   gate — medir o overhead vs os 114 ms/token).
4. **Medir scaling** — decode ≥ 1.5× single-node (8.78 t/s) e prefill
   ≥ 1.8×, gate overhead < 2% (plan §6.5). Documentar em plan.md §7.24.
5. **Pendências antigas:** ethtool PFC (UC vs TCP-only, §5.3); sysctls
   do worker; prefill 1024 tokens + decode 100+.
6. **Referência vLLM** (clone shallow em /tmp/vllm-ref): só para design
   de dispatcher/combine/overlap (fase 6.4) — NÃO portável (stack
   Python/CUDA/NCCL).

---

## 9. Arquivos-chave e linhas

- `vulkan/vk_setup.c`: gates stream-ordered (mutex, kick, planned signal,
  take_wait, submit com gate_wait, waits/signals do timeline)
- `ds4_vulkan.c`: service thread (wait timeline + exchange + signal),
  kicks (`ds4_vk_tp_gate_enqueue`), warm-up de pipelines no init,
  `arr_timeout = 60.0`
- `ds4_tp.c`: exchanges (TCP recv + `tp_flush_range`), timeouts
  (`DS4_TP_GATE_TIMEOUT_SEC 43`, header 15)
- `ds4.c`: engine — kicks/waits em `metal_graph_encode_layer_attention_batch`
  (linhas ~29860/29917, `_ex` com DS4_TP_GATE_ATTN) e FFN (~30521, 41561);
  layer-major loop (~34970-35060); checks `ds4_gpu_tp_failed()` pós-camada
- Shaders: `vulkan/shaders/vk_tp_spin.comp` e `vk_tp_arrival.comp`
  (coherent volatile; **NÃO usados mais** — spin/arrival mortos, mantidos
  por referência); `vk_clock.comp` (microbench do clockARB)
- Testes: `tests/test_tp_arrival_slots.c` (stream-ordered semantics),
  `tests/test_vk_clock.c`, `tests/test_vk_tp.c`
