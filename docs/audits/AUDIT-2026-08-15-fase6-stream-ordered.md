# AUDITORIA DE CÓDIGO — Fase 6 TP-EP, gates stream-ordered (2026-08-15, HEAD 9cc5ac1)

Auditoria do estado atual do código (commit `9cc5ac1`, código `1c1d18d`,
binário `ds4` md5 `3d57fab`) após a migração dos gates para o design
stream-ordered com timeline semaphore (commit `9e56ab9`). Sucede
`AUDIT-2026-08-15-fase6-code-audit.md` (auditoria do run-16, HEAD
5e28194) e `AUDIT-2026-08-15-fase6-pair-status.md`. Fontes: leitura
completa de `vulkan/vk_setup.c`, `vulkan/vk_mem.c`, `ds4_tp.c` (seções de
gate/exchange), `ds4_vulkan.c` (service thread, kicks, warm-up),
`ds4.c` (chokepoints TP, loops layer-major), `tests/test_tp_arrival_slots.c`;
análise forense dos logs `log/leader.log` e `log/worker.log` (run 27)
com reconstrução da aritmética dos valores do timeline.

---

## 1. Resumo executivo

1. **BUG CRÍTICO — o wait do gate nunca é anexado ao submit (§2).**
   `ds4_vk_submit_cb()` (vk_setup.c:795-816) preenche
   `VkTimelineSemaphoreSubmitInfo::waitSemaphoreValueCount`/
   `pWaitSemaphoreValues` no pNext, mas **nunca preenche
   `VkSubmitInfo::waitSemaphoreCount`/`pWaitSemaphores`**. Sem o
   semáforo declarado no submit, os valores do pNext não correspondem a
   nada e são ignorados pelo driver. **O design "stream-ordered" nunca
   ordena nada: o batch do combine executa imediatamente, sobre
   partials que ainda não chegaram.** O bug existe desde o commit
   `9e56ab9` (confirmado por `git log -p` — zero ocorrências de
   `waitSemaphoreCount` em toda a história do arquivo) e os logs da run
   27 provam o sintoma: em TODAS as camadas o `end_done` é impresso
   1-23 ms após o kick, enquanto os exchanges levam 0,2-5 s (ex.: líder
   camada 1 `end_done` 44855.369 vs exchange 44860.371, 5 s depois;
   worker camada 10 `end_done` 44852.942 vs falha do exchange
   44872.778, 20 s depois).
2. **Consequência estrutural:** o combine roda sobre dados do slab
   stale/garbage em TODA camada em que o exchange é mais lento que a
   execução do GPU. A cascata de garbage da run 5 (faults nas camadas
   18/14) continua estruturalmente possível. No decode (gates row de
   16 KB), o mesmo bug produziria **garbage silencioso por token** (sem
   fault) — nunca chegamos ao decode, então não foi observado.
3. **A detecção de falha do engine é tardia por causa disso.** O
   comentário em ds4.c:35050 ("end_commands waited for this layer's
   execution, so a gate failure is visible NOW") está errado:
   end_commands espera só o combine (que não espera o exchange). Na run
   27 o worker codificou as camadas 11-15 (~0,5 s) enquanto o service
   thread ainda estava preso no header read de 15 s da camada 10 — os 5
   kicks foram enfileirados com `failed_flag` ainda 0, e só a camada 16
   abortou (clean, via `ds4_gpu_tp_failed()`). O aborte salvou a run de
   produzir garbage, mas 6 camadas combinaram parcialidades podres.
4. **O bloqueio remanescente é o first-touch de páginas do modelo
   (§4):** o CS do GPU leva 40-58 s na primeira camada cujas páginas do
   arena ainda não foram acessadas pelo GPU naquele run (líder camada
   10: 57,5 s na run 27; worker camada 16: 40,9 s), com kernels medidos
   em 24 ms. Não é compilação (o warm-up de 63 pipelines roda em 0,0 s
   com cache). O stall de 57,5 s ficou a 2,5 s do watchdog amdgpu de
   60 s e o reset derrubou o submit seguinte (device lost da camada 11
   do líder).
5. **Com o fix do §2 e o do §4, a run 27 teria abortado limpo na camada
   10 nos dois nós** (o worker no header timeout de 15 s, o líder no seu
   próprio deadline de exchange) — sem device lost, sem 6 camadas de
   garbage no worker.
6. O resto do design está correto e bem defendido (§6): valor plano do
   timeline, `vkSignalSemaphore` host-side, signal-sempre-na-falha,
   deadline-bounded I/O, status sync simétrico, arming do recv window,
   `tp_flush_range`, translate identity (B1), alias spans (B7), gates de
   memória, hello com expert_percent/ctx_size.

---

## 2. BUG CRÍTICO — o wait do gate não é anexado ao submit (vk_setup.c)

### 2.1 O código

`vulkan/vk_setup.c:795-816` (`ds4_vk_submit_cb`):

```c
VkTimelineSemaphoreSubmitInfo tsi = {0};
tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
if (gate_wait) {
    tsi.waitSemaphoreValueCount = 1;          /* linha 806 */
    tsi.pWaitSemaphoreValues = &gate_wait;
}
tsi.signalSemaphoreValueCount = 1;
tsi.pSignalSemaphoreValues = &signal_value;

VkSubmitInfo si = {0};
si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
si.pNext = &tsi;
si.commandBufferCount = 1;
si.pCommandBuffers = &g_vk.cb;
si.signalSemaphoreCount = 1;
si.pSignalSemaphores = &g_vk.timeline;
/* AUSENTE: si.waitSemaphoreCount = 1;
 *          si.pWaitSemaphores = &g_vk.timeline;  */
```

Por especificação, `VkTimelineSemaphoreSubmitInfo::pWaitSemaphoreValues`
descreve os valores dos semáforos listados em `VkSubmitInfo::
pWaitSemaphores` (1:1). Com `waitSemaphoreCount == 0`, os valores do
pNext não têm semáforo correspondente e o wait não existe. O submit do
combine entra na fila sem dependência nenhuma sobre o sinal do exchange.

Confirmações:
- `grep waitSemaphoreCount vulkan/vk_setup.c` → zero resultados (só
  `waitSemaphoreValueCount` na linha 806).
- `git log -p --follow vulkan/vk_setup.c | grep -c waitSemaphoreCount`
  → **0** — o bug nasceu com o design stream-ordered (`9e56ab9`) e nunca
  foi corrigido.
- `ds4_vk_submit_cb_ref` (mesmo arquivo, ~linha 860) não tem waits —
  correto para o uso dele (referência de capture).

### 2.2 Prova pelos logs da run 27 (reconstrução da aritmética do timeline)

Plano de valores por grupo (base = sinal do batch A do 1º kick):
- batch A_k sinaliza `base + (k-1)` (arrival)
- exchange k sinaliza `base + k + 1` (service thread)
- batch B (combine) esperaria `base + n + 1` e sinaliza `+1`

Líder, camada 1 (log/leader.log:283-287):
- kick: batch A sinaliza 254 (grupo base 254, pending 1)
- combine: `submit dbg gate_wait=256 signal=257 current=254`
- arrival trace 44855.369 (arrival_wait=22,8 ms)
- **`tp layer trace t=44855.369 il=1 end_done ok=1 tp_failed=0`**
- exchange só completa em **44860.371** (`exchange=5001.8ms ok=1
  signal_tl=256` — RDMA round falhou no gate 1 como sempre e o TCP
  fallback levou 5 s).

`end_commands` espera o valor 257 (sinal do combine). Para retornar em
44855.369, o contador real do semáforo precisava estar ≥257 — o que
exige 256 sinalizado — que só aconteceu 5 s depois. Impossível a menos
que o combine tenha executado SEM o wait (e sinalizado 257) — que é
exatamente o que o código faz. As camadas 2-9 do líder foram todas
processadas pelo service thread em 2 ms (44860.371→44860.373) porque o
engine já tinha corrido à frente durante os 5 s do exchange da camada 1
— a assinatura empírica do wait ausente.

Worker, camada 10 (log/worker.log:619-624 + tail):
- kick: batch A sinaliza 338; combine `gate_wait=340 signal=341
  current=338`
- **`tp layer trace t=44852.942 il=10 end_done ok=1 tp_failed=0`**
- o service thread só pega o request da camada 10 em 44857.778
  (arrival_wait=0.0ms — o GPU, ocioso atrás da fila, já tinha
  completado) e o header read estoura em 15 s: `exchange=15000.1ms ok=0
  failed_flag=1 signal_tl=340` em **44872.778**.

O engine "esperou" o combine 1 ms após o kick — 20 s antes do exchange
falhar. Com o wait anexado, o `end_commands` da camada 10 do worker
teria bloqueado até 44872.778, o check `ds4_gpu_tp_failed()` teria
abortado limpo NA camada 10 (não na 16), e as camadas 11-15 nunca
teriam sido codificadas sobre partials podres.

### 2.3 Por que o teste não pega

`tests/test_tp_arrival_slots.c` assevera por camada apenas
`g_big_calls == 1 && g_big_last_seq == want_seq` após `end_commands`.
O callback do exchange dispara quando o service thread processa o
request (o wait do ARRIVAL é real — `ds4_vk_timeline_host_wait_timeout`
funciona) — independente de o combine ter ou não esperado o sinal.
Com `DS4_TEST_SLOW_EXCHANGE_MS=5000` nada observa o atraso do sinal:
o teste passa vacuamente. O comentário do teste ("end_commands (which
waits for the combine side to have run)") descreve a intenção, não o
comportamento.

**Teste de regressão necessário:** o callback do exchange grava um
valor conhecido em `in[]` ANTES de retornar (com sleep antes da gravação
quando `DS4_TEST_SLOW_EXCHANGE_MS` está setado); um kernel do combine
lê `in[]` e o teste compara com o valor pós-exchange. Com o wait
ausente o combine lê o valor pré-exchange e o teste FALHA; com o fix,
passa.

### 2.4 Fix (uma linha de intenção, duas de código)

```c
if (gate_wait) {
    tsi.waitSemaphoreValueCount = 1;
    tsi.pWaitSemaphoreValues = &gate_wait;
    si.waitSemaphoreCount = 1;          /* ← falta */
    si.pWaitSemaphores = &g_vk.timeline; /* ← falta */
}
```

Risco de deadlock: nenhum novo — o service thread sinaliza SEMPRE
(inclusive na falha, ds4_vulkan.c:633) e todos os I/O do exchange são
deadline-bounded; o pior caso é o wait de `end_commands` segurar o
engine por (arrival + exchange) — que é a semântica pretendida do
design. O que o fix destrava: (a) combine nunca roda sobre partials
stale; (b) `end_done` passa a ser sincronizado com o exchange, então o
check `ds4_gpu_tp_failed()` do layer-major volta a ser "NOW" como o
comentário de ds4.c:35050 promete; (c) o teste acima passa a ter dente.

---

## 3. Reinterpretação da run 27 à luz do bug

Sequência real (com o wait ausente):

1. **Ambos os nós, camadas 0-9:** exchanges TCP rápidos (0,2-0,4 ms);
   RDMA caiu no gate 1 (round timeout 5 s → fallback TCP, §5.9) como em
   toda run. Combines rodam imediatamente — os dados chegaram a tempo
   por sorte (fallback rápido), então o output das camadas 0-9 era
   correto.
2. **Líder, camada 10:** batch A leva 57,5 s (first-touch, §4). O
   service thread espera o arrival (coberto pelos 60 s). O combine do
   líder roda em seguida SEM esperar o exchange (que nunca completaria —
   o worker já tinha desistido). O engine submete a camada 11 → o
   watchdog/reset do CS de 57,5 s cancela o CS seguinte ("This context
   is innocent") → `VK_ERROR_DEVICE_LOST` no submit da camada 11.
3. **Worker, camada 10:** chega rápido no gate, escreve o header e fica
   15 s esperando o header do líder (que ainda estava no first-touch) →
   falha limpa (failed_flag=1). **Mas o engine já tinha passado pelo
   end_commands da camada 10** (o wait não existia) e codificou as
   camadas 11-15 com `failed_flag` ainda 0 — todos os combines dessas
   camadas rodaram sobre dados que nunca foram trocados (garbage, sem
   fault porque o slab é memória válida).
4. **Worker, camada 16:** o batch A pega o primeiro first-touch do
   worker (40,9 s). O `end_done` da camada 16 (44913.703) finalmente
   vê `tp_failed=1` → aborte limpo.

Ou seja: a run 27 NÃO validou a ordenação dos gates — validou apenas
que o fallback TCP rápido + o aborte por flag salvam a sessão. Com o
fix do §2, o worker teria abortado na camada 10 e o líder também
(seu exchange teria falhado no deadline de 58 s) — sem device lost.

---

## 4. BLOQUEIO — first-touch de páginas do modelo (40-58 s no GPU)

### 4.1 Fatos medidos

| Run | Nó | Camada | Stall | Evidência |
|---|---|---|---|---|
| 24 | líder | 10 | 58,7 s | TS histograma: kernels em 24 ms → não é compute |
| 25 | líder | 10 | 57,6 s | idem |
| 26 | líder | 10-15 | **verdes** | worker stall na 16 (~42 s) |
| 26/27 | worker | 16 | 40,9-42 s | arrival_wait |
| 27 | líder | 10 | 57,5 s | arrival_wait=57475.6ms; device lost na camada 11 |

- O stall é do lado do GPU: o service thread espera o ARRIVAL (sinal do
  batch A) por 57,5 s; os kernels do batch medem ~24 ms; o restante é o
  CS "rodando" sem executar shader.
- Não é compilação: o warm-up de 63 pipelines no init roda em 0,0 s com
  o cache persistido (run 27: `pipeline warm-up: 63 pipelines in 0.0 s`).
- Não é determinístico por camada (o líder passou a 10 na run 26 e
  travou nela de novo na 27) — varia com estado de memória/contenda.

### 4.2 Hipótese mais consistente (a confirmar com dmesg/trace)

O arena é driver-allocated (TTM, `vkAllocateMemory`
DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT) e a cópia do GGUF via `pread`
toca todas as páginas pela CPU no load — mas **a primeira passagem do
GPU sobre um range novo do BO paga a instalação/alocação das páginas
GTT (GPUVM faults em rajada)**, custo que escala com o tamanho do range
recém-alcançado e com a contenda do alocador. Corrobora:
- o fault GPUVM do device lost da run 27 (`0x8003c7990000`,
  PERMISSION_FAULTS: 3, RW: 0 — leitura sem PTE válido) é o mesmo
  mecanismo de falta de página;
- o custo reaparece a cada run (BOs novos por processo) e varia com o
  estado da máquina (run 26 vs 27);
- a camada do stall difere entre nós porque o chunking do arena segue os
  spans owned de cada rank (60/40).

### 4.3 Fix recomendado (antes de qualquer re-run)

**GPU-side page touch no load:** após a cópia do arena em
`ds4_vk_model_arena_ensure_impl` (vk_mem.c), disparar por chunk um
kernel trivial que lê 1 palavra por página (ou por 4 KiB) do range — o
custo de first-touch sai da janela de arrival e vai para o load, onde
não há timeout. Custo estimado: mesmo stall de 40-58 s por chunk novo,
uma única vez, antes do prefill (e em paralelo com o resto do load).
Alternativas complementares: `RADV_DEBUG` / amdgpu debugfs para medir o
custo real do fault; pré-tocar também o KV (já é tocado no alloc).
MEDIR PRIMEIRO (para fechar a questão): `dmesg` durante o stall e
`trace-cmd`/perf no handler `amdgpu_gmc` — confirma ou refuta §4.2 em
uma run.

---

## 5. Bugs secundários e riscos

### 5.1 [ALTO] arrival timeout (60 s) == watchdog (60 s) — margem zero
`arr_timeout = 60.0` (ds4_vulkan.c:560) cobre um CS de 57,5 s mas o
watchdog do amdgpu (`lockup_timeout=60000`) dispara no MESMO teto: o
reset derruba o submit SEGUINTE (o device lost da camada 11 do líder).
Com o first-touch resolvido (§4) o arrival nunca deveria passar de
~1 s e o 60 s vira folga pura; até lá, um arrival > ~50 s é um aborte
adiado. Recomendação: manter 60 s, mas resolver o §4 — ou, se o §4
demorar, reduzir para 50 s e aceitar abortes limpos em stalls longos.

### 5.2 [ALTO] header timeout (15 s) < arrival stall (60 s) — assimetria de timeouts
O worker da run 27 desistiu do header da camada 10 aos 15 s enquanto o
líder ainda estava a 42 s do arrival. O fallback é limpo (failed_flag),
mas a assimetria garante que QUALQUER first-touch unilateral de um nó
derruba a run do par — mesmo que o outro nó estivesse pronto para
esperar. Com §4 resolvido a assimetria desaparece; como hardening,
`DS4_TP_HEADER_TIMEOUT` deveria escalar com `DS4_VK_TP_ARRIVAL_TIMEOUT`
(ex.: header = arrival + margem) para que um nó saudável nunca bata o
deadline antes de o par lento ter chance de chegar ou falhar sozinho.

### 5.3 [MÉDIO] grupo de gate pendente vaza quando o combine não tem trabalho
`ds4_vk_submit_cb` (vk_setup.c:772-778): com `cb_has_work == false` o
submit é pulado e `gate_take_wait()` NÃO é chamado — o grupo fica
pendente e o PRÓXIMO submit com trabalho anexa o gate_wait de uma
camada anterior. Hoje é inofensivo porque o service thread sinaliza
sempre (o wait eventualmente satisfaz), mas é ordenação errada e um
futuro "wait nunca sinalizado" vira wedge do queue. Fix: consumir o
grupo no caminho sem trabalho (e sinalizar/esperar conforme o valor).

### 5.4 [MÉDIO] `g_vk.timeline_value` — data race entre engine e service thread
`ds4_vk_timeline_host_wait` (vk_setup.c:889) atualiza
`g_vk.timeline_value = current` SEM o `g_tl_mutex`, enquanto
`ds4_vk_submit_cb`/`ds4_vk_gate_kick`/`ds4_vk_timeline_signal_host`
leem/escrevem sob o mutex. Benigno em x86 na prática (u64 alinhado),
mas é UB em C11 e um convite a erros sutis de valor do timeline (a
classe exata de bug que custou 3 runs). Fix: proteger as escritas do
host_wait com o mutex.

### 5.5 [BAIXO] `ds4_vk_gate_planned_signal()` lê estado do grupo sem mutex
(vk_setup.c:747). Hoje só o engine chama (entre o kick e o enqueue, sem
submit no meio) — correto por construção, frágil por contrato. Um
comentário + assert bastam; ou mover para dentro do kick.

### 5.6 [BAIXO] warm-up cobre só as variantes default de spec-consts
`ds4_vk_pipeline_get(..., NULL)` compila a variante sem specialização;
o modelo usa variantes com spec-const (matvec LOAD_MODE, topk NTH/MT,
moe_sum6_ab). A primeira variante especializada ainda compila no
primeiro uso (dentro da janela de arrival na primeira run fria; o
driver cache salva as runs seguintes). Aceitável hoje; anotar no
warm-up as variantes reais quando o par estiver estável.

### 5.7 [BAIXO] `tp_flush_range` sem fence final
(ds4_tp.c:368-377). `_mm_clflush` é ordenado mas não é fence; um
`_mm_sfence()` (ou `__builtin_ia32_mfence`) após o loop fecha o contrato
"write-back visível antes do sinal". Funciona hoje; é x86-only por
construção (o backend Vulkan é x86 APU).

### 5.8 [BAIXO] `ds4_gpu_tp_big_gate_wait()` devolve 1 sempre
(ds4_vulkan.c:882). O contrato "wait" fica vazio por design
(stream-ordered), mas o valor de retorno fixo esconde falhas do
exchange; o engine depende dos checks `ds4_gpu_tp_failed()`. Manter,
mas documentar no header do contrato.

### 5.9 [PENDENTE] RDMA falha no gate 1 de TODA run (5 s de fallback TCP)
`timeout waiting for bulk RDMA round` — a QP UC do link direto derruba
chunks sem PFC. O fallback TCP funciona e desliga o RDMA da sessão.
Decisão pendente do audit anterior: `ethtool -S enp1s0f0np0 | grep pfc`
nos dois nós → UC com PFC ligado, ou assumir TCP-only e simplificar o
caminho RDMA (hoje ele só paga 5 s de timeout por run sem entregar
nada). Não é bloqueio (o TCP carrega tudo em 0,2-0,4 ms), mas é o item
que decide o destino do §6.3 do plan.

### 5.10 [INFO] stubs opcionais atingidos no caminho do par
`ds4_gpu_attention_output_q8_batch_f16_tensor()`,
`ds4_gpu_matmul_q8_0_f16_out_tensor()`,
`ds4_gpu_set_streaming_expert_cache_budget()` — logam uma vez e o
engine cai no fallback correto (rodada inteira green até a camada 10).
Os stubs da fase 6.4 (`routed_moe_one/batch_owned_tensor`,
`matmul_q8_0_kslice*`, `attention_output_low_q8_rows_exact`) continuam
em `vulkan/ds4_vk_stubs.c` (99 funções) e NÃO são tocados pelo caminho
atual do par (o prefill TP usa MoE completo + all-reduce no gate).
Nota de desvio do plan §1.2: `vulkan/ds4_vk_router.cpp` nunca foi
criado — a fronteira de roteamento vive inline em `ds4_vulkan.c`
(`ds4_vk_tp_expert_range` etc.). Sem impacto funcional hoje.

---

## 6. O que está certo (soluções validadas nesta auditoria)

1. **Arquitetura stream-ordered em si** — correta e é a resposta certa
   aos 3 modos de falha de coerência CPU↔GPU do design flag/spin. Com o
   fix do §2 ela volta a valer por inteiro.
2. **`vkSignalSemaphore` host-side** (vk_setup.c:906-925) — evita o race
   real do submit vazio que entrava na fila ATRÁS do batch que esperava
   o valor (documentado no commit 9e56ab9).
3. **Signal-sempre-na-falha** (ds4_vulkan.c:633) — um wait nunca
   sinalizado bloquearia o queue até o watchdog; sinalizar na falha +
   o check `ds4_gpu_tp_failed()` do engine é o par correto.
4. **Chokepoints de falha no engine** — ds4.c:30617/30649 (encode
   layer), 35050-35063 (layer-major), 60014/61893/62382/62612/66223
   (decode/sessões). O worker da run 27 abortou limpo na camada 16 por
   causa deles.
5. **Transporte deadline-bounded** (ds4_tp.c) — `tp_io_wait`/read/write
   com deadline, status sync de 2 fases com ack, round timeout de 5 s
   que preserva ~30 s para o fallback TCP, exchange ancorado no início
   (35 s) < spin bound — o conjunto fecha o "falha limpo, nunca
   corrompe" do §7.20-§7.21 do plan.
6. **Recv-window arming e drain** (§7.22, ds4_tp.c:1319-1360) —
   pre-post dos round recvs antes do drain, UC FIFO alinhado (window →
   round recvs → dummy sends → round sends); o gate-1 skew está
   documentado e coberto.
7. **`tp_flush_range` no recv TCP** — resolve a staleness L1 da CPU no
   caminho fallback; o RDMA (DMA no L2) não precisa.
8. **Fix B1 (translate identity para spans)** — implementado e correto
   em vk_mem.c:571-600 (scan linear, sem recursão); B7 (alias span) em
   vk_mem.c:763-790; o teste B10 força a geometria do run-16 com
   MAP_FIXED e assevera — a classe do fault 0x00000000 está morta.
9. **Gates de memória** — MemAvailable (arena bytes, não file size —
   correto para o shard do worker), compact_unevictable_allowed,
   pread+ DONTNEED (pico arena+chunk), driver-allocated spans (sem o
   page-walk de 170 ms/submit do userptr). Verificado no código e
   consistente com os logs do par (worker 37,39 GiB com mem gate ok).
10. **Warm-up de pipelines + cache persistido** — elimina o compile
    (28-59 s) da janela de arrival; 0,0 s com cache quente nas duas
    máquinas.
11. **Hello** — expert_percent dos dois lados, ctx_size divergente
    aborta (AUDIT 3.8), model_id/quant/gates — o par não inicia com
    configuração divergente.
12. **Aritmética do plano de valores** (vk_setup.c:696-766) — correta
    para n kicks por grupo (attention + FFN), consistente com os
    signals observados nos logs (ex.: base 338 → planned 340 → combine
    wait 340/signal 341).

---

## 7. Ordem de implementação recomendada

1. **§2 fix** (2 linhas em `ds4_vk_submit_cb`) + **§2.3 teste com dente**
   (valor pós-exchange observado pelo combine) — o teste deve FALHAR
   antes do fix e PASSAR depois.
2. **§4 fix** (GPU touch das páginas do arena no load) + instrumentação
   para medir o custo por chunk (log no load, não no arrival).
3. Rebuild → novo md5 → sincronizar com o worker (SEM SSH — avisar o
   md5) → re-rodar o par com `DS4_TP_GATE_TRACE=1` (líder e worker com
   `-c 512` idênticos; worker com `DS4_VK_DUMP_SPANS=1`).
   Expectativa com 1+2: prefill 43 camadas sem stall na janela de
   arrival, exchanges TCP 0,2-0,4 ms, `end_done` sincronizado com o
   exchange, decode row gates ordenados.
4. **§5.2** (header timeout escala com arrival) e **§5.3** (consumir o
   grupo no caminho sem trabalho) — hardening barato.
5. **§5.9** (ethtool PFC → decidir UC vs TCP-only) — desbloqueia o §6.3
   do plan ou simplifica o transport.
6. **§5.4/§5.5** (mutex hygiene) quando o par estiver estável.
7. Depois da run completa: medir scaling (decode ≥1,5×, prefill ≥1,8×,
   gate overhead <2%) e documentar no plan §7.24.

---

## 8. Pendências que permanecem

- First-touch: confirmar o mecanismo (§4.2) com dmesg/trace durante o
  stall — a medição decide se o GPU touch resolve 100% ou se há um
  segundo mecanismo.
- Sysctls do worker (`vm.compact_unevictable_allowed=0` confirmado no
  nó 1? — o gate de memória protege, mas confirmar).
- `ethtool -S ... | grep pfc` nos dois nós (§5.9).
- Warm-up das variantes spec-const (§5.6) se um run frio voltar a
  estourar arrival.
- Worker sem SSH: o md5 do binário precisa ser conferido manualmente
  antes de cada run do par.
- Stubs da fase 6.4 (owned MoE, kslice, low_q8) — só quando o scaling
  do caminho atual (MoE completo + all-reduce) estiver medido e o plan
  §6.4 voltar a valer a pena.
