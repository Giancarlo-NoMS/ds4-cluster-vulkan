# AUDITORIA — Fase 6: stall determinístico da camada 4 do líder (2026-08-16, HEAD e239ea8)

Auditoria da sessão de 2026-08-15/16 (binário `ce970eb3`, md5 do ds4
`ce970eb33d8b7b75f6d98d252148b853`, commits `23e39a0` e `e239ea8`).
Sucede `AUDIT-2026-08-15-fase6-stream-ordered.md` (o fix do wait do gate).
Foco: as 2 runs do par com o binário novo — **ambas abortaram limpas na
camada 4 do líder com um stall de ~61-62 s do GPU**, agora determinístico
(2/2), com o shader engine a ~3% de busy (idle). O worker processou a
mesma camada em 22 ms. O mecanismo do stall NÃO foi fechado — este
documento reúne todos os dados, o que foi descartado com medição, e os
testes para amanhã.

---

## 1. Resumo executivo

1. **O fix do wait do gate (audit anterior §2) FUNCIONA no par**: em
   todas as camadas verdes o `end_done` é impresso DEPOIS do exchange
   (camada 1: exchange 5000.9 ms → end_done 1 ms depois; antes o
   end_done vinha 1-23 ms após o kick, muito antes do exchange). O
   aborte é limpo e imediato nos DOIS nós, na camada do problema (4),
   sem garbage, sem device lost, sem os 6 submits sobre partials podres
   da run 27.
2. **O stall do líder (camada 4, batch A pré-gate)**: 62.6 s (run 1) e
   61.6 s (run 2). O `gpu_busy_percent` do card1 ficou em **3% (idle)
   durante TODO o stall** — o shader engine não executou nada; o CS
   ficou pendurado no driver por ~61 s (o arrival sinalizou na run 1;
   na run 2 o service thread abortou aos 60 s). Os kernels do batch
   medem ~24 ms.
3. **Fato novo não explicado**: o `gpu_busy_percent` ficou **99% por
   ~61 s DURANTE a cópia do arena** (1786850310-1786850371) — período
   em que o ds4 não submete NADA ao GPU (a cópia é `pread()` CPU-side;
   o touch são 176 ms no fim). 61 s ≈ o watchdog do amdgpu (60 s) e o
   stall da camada 4 (61.6 s) — a correlação é forte demais para
   ignorar. SEM DMESG (sem sudo) o mecanismo não foi confirmado.
4. **O worker (8700G/780M, 48 GB, headless?) não tem o problema**:
   camada 4 em 22.3 ms de arrival. Mesmos kernels, mesmos shapes —
   dados diferentes (worker processa os experts 153-255; o líder os
   0-153).
5. **O teste local com gap idle de 65 s passa** (`DS4_TEST_GAP_S=65`,
   adicionado ao `test_tp_arrival_slots`): o idle do GPU por si só não
   reproduz.
6. **O solo (sem TP) passou completo**: prefill 9.18 t/s, gen 10.31 t/s
   — com o touch em sub-CSs de 2 GiB (o BO de 75 GiB do tensor gigante
   agora toca em 226.8 ms; antes 60.15 s num CS único + device lost do
   watchdog).

---

## 2. O que foi implementado nesta sessão (commits 23e39a0 + e239ea8)

| Item | Mudança | Evidência |
|---|---|---|
| Fix crítico §2 (audit anterior) | `ds4_vk_submit_cb`: `si.waitSemaphoreCount=1` + `si.pWaitSemaphores=&g_vk.timeline` + **`si.pWaitDstStageMask`** (obrigatório quando waitSemaphoreCount>0 — VUID; o RADV segfaultava sem ele) | teste com dente falha sem o fix (`combine_saw=1.0`), passa com (`1234.0`) |
| Teste com dente §2.3 | `test_tp_arrival_slots.c`: o callback do exchange grava um valor pós-exchange em `in[]` (sleep antes quando `DS4_TEST_SLOW_EXCHANGE_MS`); o combine-side `add_tensor(observed,in,zero)` lê; compara | rápido + slow + 43×4096: ALL OK |
| Arena page touch (audit anterior §4) | `vk_touch.comp` (1 leitura 4 B/página 4 KiB, soma de subgrupo, dummy store); por chunk no load com log | 132 chunks do par em ~176 ms |
| **Touch em sub-CSs de 2 GiB** (e239ea8) | o CS único de 75 GiB levava 60.15 s (custo de instalação SUPERLINEAR por CS: 400 MiB→1.2 ms, 4 GiB→11.5 ms, 75 GiB→60.15 s) e sentava no watchdog (reset cancelou o submit seguinte). `TOUCH_SUB_MAX = 2 GiB` por CS | solo: 75 GiB em 226.8 ms; run solo completa green |
| Timestamps no submit dbg | `DS4_TP_GATE_TRACE` agora imprime `t=` monotônico em cada submit | usado na análise §3 |
| Hardening §5.2/5.3/5.4/5.5/5.7 do audit anterior | header timeout = arrival+10 s (era 15 s fixo); grupo pendente consumido no submit sem trabalho; `timeline_value` sob mutex no host_wait; contrato do planned_signal documentado; `sfence` no `tp_flush_range` | — |
| mlock dos spans TTM | **TENTADO E REVERTIDO**: o mlock do VA do `vkMapMemory` não trava páginas TTM (Mlocked ficou em 64 kB — o RADV não mapeia páginas do processo) | medido com o touchbench |
| `DS4_TEST_GAP_S` | sleep configurável no meio do `test_tp_arrival_slots` (repro do gap idle) | gap de 65 s: ALL OK, busy 3% constante |

**md5s do binário `ds4` (para o worker — o usuário sincroniza manualmente):**
- `2955e2a6ccb09e1ca25d4cee525523a8` (commit 23e39a0)
- `ce970eb33d8b7b75f6d98d252148b853` (commit e239ea8 — o atual; o worker rodou e239ea8)

---

## 3. Dados das 2 runs do par (binário novo)

### 3.1 Run 1 (~23:52-23:57, commit 23e39a0, logs: `log/leader.log` antigo era run 27; esta run está em /tmp — NÃO preservada)

- Líder: camadas 0-3 verdes (arrival 17-30 ms, exchanges 0.2-0.6 ms + 5 s do RDMA-fail da camada 1). Camada 4: `arrival_wait=62654.1ms` (estourou o timeout de 60 s) → aborte limpo. `submit dbg gate_wait=418 signal=419 current=416` — o combine esperando o exchange (fix ativo).
- Worker (`log/worker.log` 23:54): camadas 0-3 verdes (arrival 17-27 ms), camada 4 em 22.2 ms, esperou o líder 62.7 s (o líder morreu → EOF) → aborte limpo.
- O touch da run 1: 132 chunks em ~150 ms (todos ok).

### 3.2 Run 2 (00:02-00:08, commit e239ea8, logs preservados)

- `log/leader.log` (00:08) e `log/worker.log` (00:19) e `log/monitor-layer4-stall.log`.
- Líder: camadas 0-3 verdes; camada 4: `arrival_wait=61533.6ms` (timeout) → aborte limpo; o processo morreu ("prompt processing failed").
- Worker: camadas 0-3 verdes; camada 4 em 22.3 ms; esperou o líder **70.0 s exatos** (header timeout = arrival 60 + 10) → aborte limpo.
- `submit cost: vkQueueSubmit=0.000-0.104 ms` (sem compile no submit); o último wait: `wait=61626.578 ms`.

### 3.3 Linha do tempo da camada 4 do líder (run 2, timestamps do submit dbg)

```
t=49120.158  end_done il=3 (combine da camada 3 completou; exchange 0.8 ms)
t=49120.159  8 submits sem gate_wait (410-417) + kick (418, arrival) + combine (gate_wait=420, signal=421)
             — TODOS no mesmo instante: o encode da camada 4 foi rápido (sem compile)
t=49181.783  arrival 418 sinalizado? NÃO — o service thread abortou aos 60 s (61533.6 ms)
             — o GPU levou ~61.6 s para executar os CSs 410-418 (kernels medem ~24 ms)
             — gpu_busy_percent = 3% durante TODO o período (shader engine idle)
```

O worker submeteu EXATAMENTE a mesma sequência (408-417, kick 416,
combine 420) e o arrival veio em 22.3 ms.

### 3.4 Monitor de GPU (run 2)

- 1786850284: monitor começa (busy 4%).
- **1786850310-1786850371: busy 99% CONTÍNUO (~61 s)** — período = fim da
  cópia do arena (a cópia de 51.56 GiB levou ~99 s: 1786850284-1786850383)
  + touch (176 ms) + preparing (0.000 s) + waiting/connected (~0.3 s).
  O ds4 NÃO submete nada ao GPU nesse período (a cópia é pread CPU-side;
  o touch são 176 ms no fim). SEM EXPLICAÇÃO pelo código do ds4.
- 1786850375: busy cai para 3%.
- 1786850384.16: camada 0 (arrival 28.4 ms) — o prefill começa.
- 1786850389.2: camada 4 submetida; **busy 3% (idle) durante o stall**;
  1786850450: arrival timeout → aborte.
- Swap: 3.48 MB constante (zram; nada evictado). RSS: não medido (o
  monitor pegou PID errado — `$!` não é herdado no subshell).

### 3.5 Correlações (todas ~61 s)

| Evento | Duração |
|---|---|
| busy 99% durante a cópia | ~61 s |
| stall da camada 4 (arrival) | 61.6 s (run 2) / 62.6 s (run 1) |
| watchdog amdgpu (`lockup_timeout`) | 60 s |
| touch do BO de 75 GiB em CS único (solo, run anterior) | 60.15 s |

---

## 4. O que foi DESCARTADO com medição (nesta sessão)

1. **Compile de pipelines** — o encode da camada 4 foi rápido (8 submits +
   kick + combine no MESMO instante 49120.159); os submits medem
   0.000-0.104 ms; o warm-up de 63 pipelines roda 0.0 s com cache; o
   service thread pegou o request imediatamente após o end_done da
   camada 3 (t0 = t1 − arrival_wait = 49120.159).
2. **Instalação de páginas no touch** — 132 chunks do shard (51.56 GiB)
   em ~176 ms (14 ns/página); o wait do touch NÃO pode dar short-circuit
   (current ≤ host < host+1 sempre — verificado no código).
3. **Evicção kswapd** — swap constante (3.48 MB); páginas TTM
   driver-allocated não são anônimas do processo (o mlock do VA não as
   trava: Mlocked ficou 64 kB — testado e revertido).
4. **Runtime-PM do GPU** — `power/control=on` no card1 (autosuspend
   desabilitado).
5. **Gap idle por si só** — `DS4_TEST_GAP_S=65` no teste local: ALL OK,
   busy 3% constante.
6. **Acesso do MoE fora do shard** — `ds4_vk_routed_moe_impl` rebaseia
   para o range owned (`tp_first`/`tp_owned` via `ds4_vk_tp_expert_range`)
   e os shaders pulam os experts do peer; sem acesso fora do arena.
7. **Custo do prefill solo** — o solo (80.76 GiB, BO de 75 GiB) passou
   rápido (prefill 9.18 t/s) com o touch em sub-CSs: o prefill toca os
   tensores incrementalmente (~2 GiB por CS = custo linear).

---

## 5. Hipóteses ABERTAS (para amanhã, em ordem de teste)

### H1: o GPU do líder passa por um RESET (watchdog) durante o load
O busy 99% de 61 s + o stall de 61.6 s + o watchdog de 60 s. Um reset
deixaria o ring em recovery; os CSs seguintes ficam presos (GPU idle)
até o arrival timeout. O worker não tem o problema (headless?).
**Teste**: (a) `dmesg` com sudo após uma run de reprodução (procurar
"amdgpu: GPU reset", "ring gfx timeout", "soft recovery"); (b) rodar o
par com o display desligado (o líder é a única máquina com Xorg —
`sudo systemctl stop lightdm` ou matar o Xorg — a sessão pi morreria? O
pi roda no terminal — o Xorg pode ser parado sem matar o pi se o pi
estiver num TTY; VERIFICAR antes); (c) amostrar o pcpu do Xorg (PID 824)
durante o run.

### H2: o Xorg/desktop usa o GPU a 99% durante a cópia (contenda real)
O busy 99% durante a cópia pode ser o Xorg (o xfce4-terminal renderizando
o log? o compositor?). O stall da camada 4 seria a consequência (o ring
de compute competindo?). **Teste**: amostrar `ps -p 824 -o pcpu` durante
o run; desligar o compositor (`xfwm4 --replace` sem compositing? o
xfwm4 composita por padrão — `xfconf-query -c xfwm4 -p /general/use_compositing -s false`).

### H3: as páginas da camada 4 do líder NÃO estão instaladas quando o
prefill as toca (re-fault em rajada com custo superlinear NO CS REAL)
O CS do batch A da camada 4 instalaria ~61 s de páginas (o custo
superlinear por CS do §2 — a camada 4 toca MUITOS tensores num CS).
Contradiz o touch ter passado por todos os chunks — A MENOS que algo
desinstale as PTEs entre o touch e o prefill (o que? o preparing lê o
modelo pelo FILE mmap...). **Teste**: re-tocar o arena IMEDIATAMENTE
ANTES do prefill (mover o touch do load para o primeiro uso — ou
adicionar um segundo touch após o hello); ou rodar com o touch
DESLIGADO para A/B (se stallar igual, o touch não é o mecanismo).

### H4: o "algo" roda no GPU durante a cópia e o stall é a MESMA coisa
Os ~61 s do busy-durante-cópia e do stall podem ser o MESMO fenômeno
(um job do driver/desktop que segura o ring). **Teste**: H1/H2.

### H5: problema específico dos experts 0-153 do líder (dados)
O líder processa os experts 0-153; o worker os 153-255. Os dados são
diferentes. Um kernel com comportamento dependente dos dados (ex: o
compressor/softmax com valores especiais) — improvável (loops fixos).
**Teste**: rodar o par com `--tp-expert-percent 50` (inverte parte do
padrão de dados — o líder passaria a processar 0-128).

---

## 6. Próximos passos (ordem sugerida)

1. **dmesg (sudo)**: rodar o par de novo (ou o solo) e capturar o dmesg
   no momento do stall — confirmar/refutar o reset (H1). SEM ISSO, as
   hipóteses H1/H2/H4 ficam abertas.
2. **Amostrar o Xorg** (PID 824) durante o run — `ps -p 824 -o pcpu,etime`
   a cada segundo (o script monitor pode ser estendido).
3. **A/B do touch**: `DS4_VK_NO_ARENA_TOUCH=1` no líder — se o stall
   mudar de camada/desaparecer, o touch é parte do mecanismo (H3).
4. **A/B do display**: se possível, parar o Xorg (o pi roda num TTY?) —
   o teste mais limpo para H1/H2.
5. **Re-touch pós-hello** (H3): adicionar um segundo touch do arena logo
   antes do primeiro CS do prefill (custo ~176 ms) — barato de testar.
6. **`--tp-expert-percent 50`** (H5): descarta o viés dos dados.
7. Depois da causa raiz: run completa (43 camadas + 8 tokens decode) →
   medir scaling (decode ≥1.5×, prefill ≥1.8×, gate overhead <2%) →
   documentar no plan.md §7.24.

## 7. Estado do repo/binários (fim da sessão)

- HEAD: `e239ea8` (docs pendentes desta sessão NÃO commitados ainda:
  este audit, o handoff atualizado, os logs, o `DS4_TEST_GAP_S` no teste,
  o binário de teste relinkado).
- Binário `ds4` local: md5 `ce970eb33d8b7b75f6d98d252148b853` (e239ea8).
  O worker rodou e239ea8 (confirmado pelo usuário).
- Suíte local green ao fim da sessão: parity 1793/1793 (antes do
  DS4_TEST_GAP_S — re-rodar), arrival-slots (rápido/slow/43×4096/gap65),
  layer_pack 97/97, mgpu 101/101, gpu_args, vk_clock.
- Logs preservados: `log/leader.log` (run 2, 00:08), `log/worker.log`
  (run 2, 00:19), `log/monitor-layer4-stall.log` (run 2), `log/worker5.log`
  (run 27-side worker, 23:54). O log da run 1 do líder (23:52) NÃO foi
  preservado (estava em /tmp, sobrescrito pela run 2).
- O run da run 2: o processo morreu sozinho; memória drenada (88 GiB
  livres). `vm.compact_unevictable_allowed=0` ✓.

## 8. Comandos úteis

```bash
# líder (run padrão, com trace + time_submit)
cd /home/terminator/ds4 && rm -f /tmp/leader.log && DS4_TP_GATE_TRACE=1 DS4_VK_TIME_SUBMIT=1 \
nohup ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
--transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 60 \
-m ds4flash.gguf -p "Hello there" -n 8 --seed 42 -c 512 > /tmp/leader.log 2>&1 &

# monitor (corrigir: passar o PID por argumento explícito)
nohup /tmp/monitor-pair.sh /tmp/monitor.log <PID_DO_DS4> > /dev/null 2>&1 &

# teste local com gap idle
DS4_TEST_GAP_S=65 ./tests/test_tp_arrival_slots
```
