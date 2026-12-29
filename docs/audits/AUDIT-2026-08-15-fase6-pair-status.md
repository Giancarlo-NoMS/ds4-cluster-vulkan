# STATUS — Fase 6 TP-EP 2 nós: parada atual, causa raiz e evidências (2026-08-15 18:10)

Documento de apoio para a próxima auditoria. Contém o estado exato do
repositório, dos binários e dos logs, o histórico das runs, a análise da
run mais recente e a causa raiz identificada (com as linhas de código e
as evidências). Todos os logs referenciados estão em `log/`.

---

## 1. Resumo executivo

O objetivo (Fase 6 do plan.md) é completar prefill + decode no par
líder+worker sem a cascata de GPUVM fault. O mecanismo de gates passou
por 9 commits de correção (runs 8-16). **A run 16 (binário `271f5f94`,
commit `4f003ec`) revelou a causa raiz provável de TODAS as falhas
recentes**: o `ds4_vk_model_translate()` interpreta ponteiros do slab de
gates (mmap anon) como se fossem ponteiros do arquivo GGUF — porque o
range do arquivo (80.76 GiB) NÃO está mapeado (o modelo é copiado com
`pread()`) e o kernel colocou o slab DENTRO do range declarado. O
translate desvia o endereço para o arena, e o `span_covering()` falha ou
acha o chunk errado:

- **Run 16**: ponteiro traduzido caiu num gap → `ds4_vk_addr_of()` = 0
  → arrival shader escreve no endereço 0 → **GPUVM fault em
  `0x00000000` nos DOIS nós** (novo sintoma).
- **Runs 14-15** (mesmo código, slab em endereço diferente — ASLR):
  ponteiro traduzido caiu DENTRO de um chunk do arena → arrivals escritos
  NO ARENA num endereço fixo → o "shared word" observado (slot 5 = último
  arrival, spins saem nos arrivals, seq 3 nunca casa).
- **Testes locais passam** porque não registram o modelo
  (`g_n_model_regions == 0` → translate é identity).

O fix proposto (seção 7) é pequeno e na raiz: o translate deve devolver
`p` sem traduzir se `p` já estiver dentro de um span registrado.

---

## 2. Configuração do par

| | líder | worker |
|---|---|---|
| CPU/GPU | 8600G / Radeon 760M (RADV PHOENIX) | 8700G / Radeon 780M (RADV PHOENIX) |
| RAM | 96 GB (91 GB visível) | 48 GB |
| IP | 10.10.10.1 | — |
| Rede | 25 GbE RoCEv2 **UC** (rocep1s0f0, gid index 4) | idem |

Comando do líder (máquina principal, `/home/terminator/ds4`):
```
rm -f /tmp/leader.log && DS4_VK_DUMP_SPANS=1 DS4_TP_GATE_TRACE=1 \
  nohup ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 60 \
  -m ds4flash.gguf -p "Hello there" -n 8 --seed 42 -c 512 > /tmp/leader.log 2>&1 &
```
Comando do worker: idem, `--role worker --coordinator 10.10.10.1 50052`,
SEM `-p`, log em `~/worker.log`.

Modelo: `ds4flash.gguf` → DeepSeek-V4-Flash IQ2XXS, ~80.76 GiB, 43
camadas, embd 4096 (180224 B = 11 tokens × 4096 × 4 B por gate).

Segurança (regras do AGENT.md): `free -g` livre ≥ 86-88 GiB antes de
rodar; `vm.compact_unevictable_allowed=0`;
`amdgpu.lockup_timeout=60000`. Cuidado: `pkill -f "ds4 --cuda --role
coordinator"` casa com o próprio bash — usar `kill $(pgrep ...)`.

---

## 3. Estado do repositório e binários

```
HEAD: 4f003ec phase6: big-gate arrivals must publish per-slot (run 13
      root cause) + pair-only arrival diagnostic + multi-layer arrival test
      (pai: 1cdbd92 ...)
```

Binários (md5):
- `271f5f94e4d0db79bc8090f802c81df8` — **ATUAL** (commit 4f003ec; inclui
  o diagnóstico `TP ARRIVAL DIAG`). Foi o binário da run 16 nos dois nós.
- `c5f4fbe8656c608075730f92a47e3aca` — runs 14-15 (commit 1cdbd92 +
  fix per-slot do arrival ainda não commitado).

Build sem CUDA (nvcc não existe nesta máquina):
`make vulkan` (ou rebuild manual de `ds4_vulkan.o` com
`CFLAGS="-O3 -ffast-math -g -march=native -Wall -Wextra -std=c99
-D_GNU_SOURCE -fno-finite-math-only -DDS4_VULKAN_BUILD -I. -Ivulkan"`
e link com `$(VULKAN_CORE_OBJS)` + `-lm -pthread -lvulkan`).

Arquivos novos/modificados no HEAD:
- `ds4_vulkan.c` — arrival per-slot (slab flag por slot `layer*2+1`) +
  diagnóstico `TP ARRIVAL DIAG` (NOTA: o stuck-dump tem um bug — ver §8).
- `tests/test_tp_arrival_slots.c` + alvo no Makefile — teste local
  multi-camada do arrival (antes só existia teste para a layer 0).
- `tests/test_vk_tp`, `tests/test_tp_rdma_bulk` — binários de teste
  rebuildados.

---

## 4. Logs disponíveis

Todos em `/home/terminator/ds4/log/` (sem número = run atual):

| arquivo | run | conteúdo |
|---|---|---|
| `leader.log` (499 KB) | 16 | líder, binário 271f5f94 — **fault GPUVM 0x00000000** |
| `worker.log` (475 KB) | 16 | worker, binário 271f5f94 — **fault GPUVM 0x00000000** |
| `worker_1.log` .. `worker_8.log` | 1-8 | runs antigas (pequenos) |
| `worker_9.log` (396 KB) | 9-15 | o worker da run 13 (single-word) e da run 15 |
| `/tmp/leader.log` | 16 | cópia do líder atual |

Nota: o `worker_9.log` (16:33) foi a run analisada anteriormente (a
"run 13/15" com `arr=0x80000010 want=0x80000003`); o `worker.log` novo
(17:58) é da run 16. Runs 14-15 = binário c5f4fbe8; run 16 = 271f5f94.

---

## 5. Histórico das runs (resumo)

| run | binário | sintoma | conclusão |
|---|---|---|---|
| 1-7 | antigo | cascata GPUVM (gaps de shard do peer) | auditoria → commits 37dca51→87c63bb |
| 8 | 87c63bb | líder abort limpo; worker com binário antigo | binários dessincronizados |
| 9-12 | 99d02f2→840ac18 | arrival L1-stale; spin bound em probes (~20 ms) | clflush por iteração; bound em ciclos; atomicExchange+fence |
| 13 | 1cdbd92 | `arr=0x80000005 want=0x80000003` — arrival word ÚNICO compartilhado por todos os big gates | fix per-slot (não commitado → binário c5f4fbe8) |
| 14-15 | c5f4fbe8 | seq 3 nunca casa; slot 5 = ÚLTIMO arrival (líder `0x80000005`=seq5, worker `0x80000010`=seq16); todos os spins saem nos arrivals; stall no spin bound (camada 5 líder / 16 worker); fault `0x8002847b8000` / `0x8003ca07f000` | arrival per-slot falha SÓ no par (local OK) → suspeita de aliasing |
| 16 | 271f5f94 | **fault GPUVM em `0x00000000` nos DOIS nós**; seq-1 arrival nunca chega (`arr=0x0` por 63.8 s); il=0 end_done ok=1; fault logo após a camada 0 | **causa raiz: translate desvia ponteiros do slab** (§6) |

Sequência temporal da run 16 (líder, t≈26233-26300 s de uptime):
```
tp gate trace ... layer=0 seq=1 arrival_wait=63788.2ms   (nunca casou)
tp layer trace ... il=0 end_done ok=1 tp_failed=0
radv: GPUVM fault detected at address 0x00000000.  (RW:1, TCP client)
ds4: vkQueueSubmit failed: device lost
prompt processing failed: tp: worker prefill sync failed (session 1, status 1)
```

---

## 6. Causa raiz identificada (run 16) — alta confiança

### 6.1 O modelo NÃO é mapeado; o arena é copiado com pread()

`ds4_vk_model_arena_ensure_impl()` (`vulkan/vk_mem.c:329`): o arena do
modelo é alocado em CHUNKS via `ds4_vk_span_alloc()` (memória
driver/TTM) e o conteúdo do arquivo é copiado com `pread()`. O comentário
no código: *"the file pages never get PTEs"*. O range do arquivo
`[file_base, file_base + file_size)` (80.76 GiB) é apenas um range
**declarado** — as páginas NÃO estão mapeadas.

### 6.2 O translate desvia QUALQUER ponteiro dentro do range do arquivo

`ds4_vk_model_translate()` (`vulkan/vk_mem.c:558`):
```c
if (up >= lo && up < lo + r->size) {          // range do ARQUIVO
    delta = up - lo;
    ... return chunks[c].host + (delta - file_off);  // endereço NO ARENA
}
return p;
```
É chamado por `ds4_vk_addr_of()` (`vk_mem.c:860`) e `span_covering()`
(`vk_mem.c:842`) — ou seja, para TODOS os endereços de device usados nos
kernels, incluindo o slab de gates.

### 6.3 O slab caiu dentro do range declarado do arquivo

O slab de gates (`ds4_gpu_tp_slab_alloc`, `ds4_vulkan.c:632`) é um mmap
anon de ~14 MiB. Como o range do arquivo não está reservado, o kernel
pode (e na run 16 colocou) o slab em VA DENTRO de `[file_base,
file_base+80.76 GiB)`. Resultado:

- `ds4_vk_span_find(slab->ptr)` → translate(slab->ptr) → ponteiro do
  ARENA → `g_tp_slab_span` = span de um CHUNK do arena (ou NULL).
- O arrival publish (`ds4_gpu_tp_big_gate_kick`, `ds4_vulkan.c:873`):
  `ds4_vk_addr_of(slab_host + flags_off + slot*4)` → o ponteiro é
  traduzido de novo → **run 16: caiu num gap entre chunks → span_covering
  = NULL → addr = 0 → o arrival shader escreve no endereço 0 → GPUVM
  fault em 0x00000000** (exatamente o observado nos dois nós).
- **Runs 14-15**: o ponteiro traduzido caiu DENTRO de um chunk → os
  arrivals foram escritos NO ARENA, num endereço que independe do slot →
  o "shared word" (slot 5 = último arrival, tudo consistente com o
  observado).

### 6.4 Por que o teste local passa

`tests/test_tp_arrival_slots` não registra o modelo
(`g_n_model_regions == 0`) → `translate` = identity → slab resolvido
corretamente → 43/43 slots OK com o layout real (43/4096).

### 6.5 Por que varia entre runs

ASLR: o endereço do mmap anon do slab muda a cada execução; a posição
relativa do slab vs o range declarado do arquivo varia → sintomas
diferentes (writes no arena vs addr=0 vs funcionar).

---

## 7. Fix proposto (NÃO implementado ainda)

Em `vulkan/vk_mem.c`:

1. `ds4_vk_model_translate()`: no início, verificar se `p` já está
   dentro de um span registrado (busca linear sobre `g_spans`, SEM
   chamar translate — para evitar recursão) e, se sim, retornar `p`
   (identity). Ponteiros do arquivo nunca estão em spans (o arquivo não
   é mapeado); slab/ctl/tensors sempre estão.
2. `span_covering()` deve continuar usando translate (agora seguro) e a
   busca binária existente.

Impacto esperado: `addr_of(slab + off)` volta a resolver o slab
corretamente; os arrivals per-slot funcionam como no teste local; o
sintoma das runs 14-15 (shared word) e 16 (fault em 0) desaparecem.

Alternativa complementar (defensiva): em `ds4_gpu_tp_init`
(`ds4_vulkan.c:668`), validar `g_tp_slab_span` (não NULL e cobrindo
`slab->ptr + gpu_flags_off + slots*4`) e abortar com mensagem clara.

---

## 8. Pendências e bugs conhecidos

1. **Fix do translate** (§7) — o próximo passo obrigatório.
2. **Bug no diagnóstico** `TP ARRIVAL DIAG` (`ds4_vulkan.c:514-560`): o
   stuck-dump (`s_stuck_dumped`, 15 s) está num `else if` FORA do while —
   `now - t0` é avaliado uma única vez no início (≈0) e nunca dispara. O
   dump inicial (`first_v != 0 && first_v != want`) também não dispara
   quando o arrival é 0 (run 16). Mover o stuck-dump para dentro do while.
3. O commit `4f003ec` contém esse DIAG com o bug — o próximo commit deve
   corrigi-lo (ou removê-lo) junto com o fix do translate.
4. **Pendências antigas** (da auditoria anterior): warm-up do pipeline
   cache do worker (gate-1 skew de 10+ s); sysctls do worker;
   `ethtool -S ... | grep pfc` para decidir UC vs TCP-only; atribuição do
   kernel do fault (3.7 da auditoria) só se surgir fault fora da cascata.
5. Invariantes atuais: header timeout 15 s; exchange deadline 35 s;
   `DS4_TP_RDMA_ROUND_TIMEOUT` 5 s; spin bound 132e9 ciclos (~55 s);
   QP `max_recv_wr` 1024; CQ 2048; slab 14 MiB (43 layers, embd 4096):
   `flags_off=2.819.440`, `batch_in_off=8.455.880`, `slab_bytes≈14,09 MB`.

---

## 9. Referências de código (linhas exatas no HEAD 4f003ec)

- `vulkan/vk_mem.c:558` — `ds4_vk_model_translate()` (o bug).
- `vulkan/vk_mem.c:329-450` — `ds4_vk_model_arena_ensure_impl()` (arena
  via pread; o range do arquivo não é mapeado).
- `vulkan/vk_mem.c:842` — `span_covering()` (chama translate).
- `vulkan/vk_mem.c:860-867` — `ds4_vk_addr_of()` (translate + lookup).
- `vulkan/vk_mem.c:627` — `ds4_vk_span_alloc()` (chunks driver/TTM).
- `ds4_vulkan.c:632-662` — `ds4_gpu_tp_slab_alloc()` (mmap anon 2 MiB
  alinhado + import userptr).
- `ds4_vulkan.c:668-680` — `ds4_gpu_tp_init()` (`g_tp_slab_span =
  ds4_vk_span_find(slab->ptr)`; `g_tp_gpu_flags = slab->ptr +
  gpu_flags_off`).
- `ds4_vulkan.c:846-882` — `ds4_gpu_tp_big_gate_kick()` (arrival
  per-slot: `g_tp_slab_span->host + g_tp_gpu_flags_off + (layer*2+1)*4`).
- `ds4_vulkan.c:494-540` — service thread: wait per-slot
  (`flags[layer*2+gate]`, `want = TAG|seq`) + DIAG.
- `ds4_vulkan.c:761-776` — `ds4_vk_tp_publish_arrival()` (dispatch 1
  lane do `vk_tp_arrival.comp`).
- `vulkan/shaders/vk_tp_arrival.comp` — atomicExchange + memoryBarrier.
- `tests/test_tp_arrival_slots.c` — repro local multi-camada (passa).

---

## 10. Próximos passos (ordem sugerida)

1. Implementar o fix do translate (§7) + corrigir o DIAG (§8.2).
2. Rebuild (`make vulkan` ou manual) → novo md5; copiar para o worker;
   conferir md5 nos DOIS nós.
3. Rodar o par (comandos da §2) com `DS4_TP_GATE_TRACE=1`; esperar TODAS
   as 43 camadas em ~25-330 ms cada, prefill completo, 8 tokens de
   decode, sem gate travado e sem fault.
4. Se verde: prefill 1024 tokens + decode 100+; remover o trace;
   documentar §7.24 do plan.md.
5. Se ainda falhar: o DIAG corrigido imprime o array de flags + ctl e
   identifica o próximo elo.
