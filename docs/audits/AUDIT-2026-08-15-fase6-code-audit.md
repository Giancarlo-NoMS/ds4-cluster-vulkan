# AUDITORIA DE CÓDIGO — Fase 6 TP-EP (2026-08-15, HEAD 5e28194)

Auditoria da implementação atual do par TP-EP (commit `5e28194`, pai
`4f003ec`), com validação experimental da causa raiz apontada em
`AUDIT-2026-08-15-fase6-pair-status.md` e levantamento de bugs novos.
Logs analisados: `log/leader.log` e `log/worker.log` (run 16, binário
`271f5f94`) + `log/worker_9.log` (runs 13-15) + `worker_1..8.log`.

---

## 1. Resumo executivo

1. **O fix proposto na auditoria anterior (translate identity para
   ponteiros em spans) NÃO está implementado** no HEAD — confirmado em
   `vulkan/vk_mem.c:558`.
2. **O mecanismo do translate é real e foi reproduzido
   experimentalmente** (teste de geometria forçada, §4): quando um
   ponteiro cai dentro do range declarado do arquivo E o delta cai dentro
   de um chunk, `ds4_vk_addr_of()` devolve o endereço do ARENA — os
   arrivals são escritos no arena e a CPU lê 0x0 para sempre. É
   exatamente o sintoma de arrival perdido da run 16.
3. **Mas a teoria da auditoria anterior tem 2 imprecisões** (§3): (a) o
   claim "gap → addr_of = 0" é mecanicamente errado — em gap o translate
   devolve `p` (identity) e o span do slab é encontrado normalmente; (b)
   a geometria alegada ("o kernel colocou o slab dentro do range do
   arquivo") é geometricamente improvável: o mmap do GGUF está vivo
   durante toda a run (munmap só em `model_close`), e o kernel nunca
   coloca um mapping novo dentro de um range reservado. Ou seja: o fix é
   correto como hardening, mas **pode não resolver o par** — o DIAG
   corrigido (B2/B3) precisa imprimir os endereços reais para fechar a
   questão.
4. **O fault GPUVM em 0x00000000 (RW:1) da run 16 não é explicado pela
   teoria da auditoria.** Candidatos: `addr_of()` devolvendo 0 sem
   validação (B6) e a janela de falha `arrival_timeout (90 s) > spin
   bound (55 s)` (B4), que deixa o engine avançar para a camada 1 com
   partials stale antes de o service thread sinalizar falha — exatamente
   a sequência observada (end_done ok=1 → tp_failed=0 → fault no batch da
   camada 1).
5. Bugs novos encontrados: 10 no total (B1-B10), listados em §5 com
   severidade, localização e evidência.

---

## 2. Estado do HEAD

- HEAD = `5e28194` (docs + logs preservados); código = `4f003ec`.
- Fix do translate: **ausente** (`vulkan/vk_mem.c:558-577` ainda desvia
  qualquer ponteiro em `[file_base, file_base+file_size)`).
- DIAG `TP ARRIVAL DIAG` no binário da run 16 (nunca disparou — bugs
  B2/B3).
- Binário `ds4` (17:15) embute os SPIR-V atuais (vk_tp_arrival.spv 16:13,
  vk_tp_spin.spv 15:46). Disassembly confirma os layouts de push-constant
  corretos (arrival: flag@0/value@8; spin: word@0/want@8/pad@12/bound@16/
  progress@24) — **não há desalinhamento de push constants**.

## 3. Validação da causa raiz anterior

### 3.1 O que está correto na auditoria anterior

- O translate desvia ponteiros do slab quando a VA cai no range do
  arquivo (dentro de um chunk) — **reproduzido** (§4).
- Testes locais passam porque `g_n_model_regions == 0` → translate é
  identity — **confirmado** (`tests/test_tp_arrival_slots.c` não registra
  modelo).
- O sintoma runs 14-15 (arrivals em palavra compartilhada) e 16 (arrival
  nunca visto) varia com ASLR — plausível em princípio.

### 3.2 Imprecisão A — "gap → addr_of() = 0"

`ds4_vk_model_translate()` (vk_mem.c:558) retorna `p` (identity) quando o
delta cai num gap entre chunks:

```c
for (uint32_t c = 0; c < r->n_chunks; c++) {
    if (delta < r->chunks[c].file_off) break;
    if (delta < r->chunks[c].file_off + r->chunks[c].size)
        return chunk.host + (delta - chunk.file_off);
}
return p;   /* gap: identity */
```

Com identity, `span_covering(p)` acha o span do slab e o addr é correto.
Só o caso "delta dentro de chunk" desvia (para o arena). **O fault 0x0
da run 16 não pode vir de um ponteiro do slab em gap.**

### 3.3 Imprecisão B — geometria do slab (não verificada)

- O mmap do GGUF (80,76 GiB, PROT_READ) está vivo durante toda a run:
  `model_open` (ds4.c:2452) cria o mapping e só `model_close`
  (ds4.c:2322, chamado apenas no engine close 58577/58578) faz munmap.
  Não há munmap/madvise do modelo em nenhum outro lugar (verificado em
  ds4.c, ds4_tp.c, ds4_vulkan.c, vk_mem.c).
- O kernel nunca sobrepõe um mmap novo a um range reservado. Teste
  empírico nesta máquina (mesma ordem de alocação do engine: mmap 80 GiB
  → chunks → slab anon): slab SEMPRE fora do range do arquivo.
- Endereços dos logs: TTM spans do líder em `0x7f51..0x7f5e..`, do worker
  em `0x7ee8..0x7ef7..`; o mmap do arquivo (alocado antes) fica acima
  disso. O slab (anon, alocado depois) fica abaixo/nos gaps — fora do
  range do arquivo.
- **Conclusão**: a geometria "slab dentro do range do arquivo" não está
  demonstrada e é improvável com o mmap vivo. O fix B1 é necessário
  (defesa + correção para qualquer path que um dia registre o modelo sem
  mmap), mas o par pode continuar falhando. O DIAG corrigido deve
  imprimir `slab ptr`, `flags_off`, `dev addr`, `file_base` e os ranges
  dos chunks para decidir.

### 3.4 O fault 0x0 da run 16 — o que a teoria atual não explica

Timeline (run 16, ambos os nós): arrival `0x0` por 63,8 s → spin do GPU
sai pelo bound (~55 s) com partials stale → `end_done ok=1 tp_failed=0`
→ engine codifica e submete a camada 1 → **write fault em 0x00000000** →
device lost. O batch da camada 0 completou sem fault (o timeline
sinalizou e `end_done ok=1`), então o write em 0 está no batch da camada
1 — e não é explicado pelo translate do slab (que desviaria para o
arena, nunca para 0). Candidatos: (a) `addr_of()` = 0 para algum ponteiro
sem span (gravação sem validação — B6); (b) janela de falha B4 deixando
o engine gravar kernels sobre partials stale. A instrumentação de B6 é o
que vai capturar o endereço exato na próxima run.

## 4. Experimento de reprodução (mecanismo translate)

Teste local (binário em `/tmp/test_translate_geom`, fonte preservado):
`ds4_gpu_tp_slab_alloc` real (43 camadas, embd 4096, flags_off
2.819.440) + registro de região de modelo fake. Caso normal (slab fora
do range): translate identity, addr correto. Caso forçado (região
registrada cobrindo a VA do slab — a geometria alegada pela auditoria):

```
slab host: 0x7fca37000000
FORCED L0 slot 1: translate=0x7fca366af574 span=MODEL-CHUNK dev=0xffff8001058af574
```

O arrival seria escrito **no arena** (endereço válido, sem fault) e a CPU
leria 0x0 no slab para sempre — **o sintoma exato da run 16 reproduzido
mecanicamente**. Confirma que o fix B1 é necessário; não confirma que foi
o que aconteceu no par.

## 5. Bugs encontrados

### B1 — CRÍTICO — `ds4_vk_model_translate` desvia qualquer ponteiro no range declarado (vulkan/vk_mem.c:558)
Mecanismo confirmado (§4). Todo ponteiro em
`[file_base, file_base+file_size)` é reinterpretado como offset do
arquivo; se o delta cai num chunk, vira ponteiro do arena. O arquivo não
está mapeado (arena via pread), então o range é "declarado", não
protegido.
**Fix:** no início de `translate()`, busca linear sobre `g_spans` (sem
chamar translate — evita recursão); se `p` estiver coberto por um span,
retornar `p`. Ponteiros do arquivo nunca estão em spans (o arquivo não é
importado); slab/ctl/tensors sempre estão.

### B2 — ALTO — DIAG "STUCK" nunca dispara (ds4_vulkan.c:543-560)
O dump de stuck está num `else if` FORA do `while` de espera:
`now_ms() - t0 > 15000` é avaliado uma única vez (~0) e nunca dispara.
Mover para dentro do while (checar a cada iteração, com `s_stuck_dumped`).

### B3 — ALTO — DIAG inicial é cego quando arr == 0 (ds4_vulkan.c:520)
`first_v != 0 && first_v != want` — na run 16 o arrival era 0x0 e o DIAG
(que foi criado exatamente para esse caso) não disparou. Remover a
condição `first_v != 0` e acrescentar ao dump: `slab->ptr`, `gpu_flags_off`,
endereço device do slot, `g_model_regions` (file_base/size/n_chunks).

### B4 — ALTO — arrival timeout (90 s) > spin bound (55 s): janela de falha com partials stale (ds4_vulkan.c:471)
Se o arrival nunca chega, o spin do GPU sai pelo bound (~55 s) com
partials stale, `end_commands` devolve ok e `ds4_gpu_tp_failed()` ainda é
0 (o service thread só desiste aos 90 s). O engine então avança para a
próxima camada — a sequência exata da run 16 (end_done ok=1 →
tp_failed=0 → fault na camada 1). O timeout de arrival deve ser **menor**
que o spin bound (ex.: 30 s), ou o exit por bound deve gravar o
FAIL_TAG / o engine deve consultar o estado do service thread antes de
prosseguir.

### B5 — MÉDIO (latente) — slot do gate hardcoded em `layer*2+1` e `gate=1` no request (ds4_vulkan.c:853-861, 874-886, 920-925)
`ds4_gpu_tp_big_gate_kick` não recebe o parâmetro `gate` e publica sempre
no slot FFN (`layer*2+1`) com `req.gate=1`. O gate de ATENÇÃO do prefill
(ds4.c:29860/29912, `tp_row_split_attn` com `n_tokens >= 32` —
`DS4_TP_PREFILL_SPLIT_MIN`) compartilha slot e espaço de seq com o gate
FFN do mesmo layer. Se o spin sair cedo (ex.: o bug que estamos
caçando), o arrival do FFN sobrescreve o da atenção antes de o service
thread consumi-lo — a classe de bug da run 13 reintroduzida. Não disparou
nas runs (11 tokens < 32), mas explode em prompts ≥ 32 tokens. Fix:
passar `gate` no kick e usar slot `layer*2+gate`.

### B6 — ALTO — `ds4_vk_addr_of()` devolve 0 sem validação (vulkan/vk_mem.c:860)
Qualquer ponteiro sem span vira BDA 0 e o kernel grava em 0x00000000 —
o sintoma exato da run 16. Nenhum ponto de gravação TP (arrival, spin)
nem os kernels validam. Fix: validar `addr != 0` nos pontos TP (abortar
com mensagem clara incluindo o ponteiro host e o span esperado) e
instrumentar `ds4_vk_dispatch` para logar (uma vez) quando um push-
constant contém 0.

### B7 — MÉDIO — dedup do `ds4_vk_span_import` retorna sucesso sem registrar (vulkan/vk_mem.c:753)
Se um span existente "cobre" o range do slab, o import retorna 1 sem
registrar span próprio — os writes do GPU iriam para o span cobridor,
silenciosamente. Não foi o gatilho nas runs (geometria), mas é frágil.
Fix: registrar um span alias com o mesmo device address, ou falhar.

### B8 — BAIXO — `DS4_VK_DUMP_SPANS` é one-shot e não cobre slab/ctl (ds4_vulkan.c:1613)
O dump roda só na registration do modelo (antes do slab existir). A
próxima falha precisa dos endereços do slab/ctl — incluir no DIAG (B3).

### B9 — BAIXO — skew de relógio nos traces (ds4_vulkan.c vs ds4.c:35047)
O service thread usa `CLOCK_MONOTONIC` (`ds4_vk_tp_now_ms`) e o engine
usa `now_sec()`. Na run 15 há inversões de ~6 ms (release impresso após
end_done) que atrapalham a análise forense. Padronizar o relógio dos
traces TP.

### B10 — MÉDIO — teste de regressão não cobre o cenário do par (tests/test_tp_arrival_slots.c)
O teste não registra modelo (`g_n_model_regions == 0`), então o translate
é identity e B1 nunca é exercitado. Fix: registrar uma região de modelo
fake (pequena, via memcpy) antes do slab e asseverar que
`addr_of(slab+flags_off+slot*4)` resolve para o span do slab e que
`ds4_vk_model_translate(slab)` é identity.

## 6. Ordem de implementação recomendada

1. **B1** (translate identity para spans) + **B2/B3** (DIAG corrigido:
   dentro do while, sem gate `first_v != 0`, dump de endereços completo).
2. **B6** (validação de addr == 0 nos pontos TP + log no dispatch).
3. **B4** (arrival timeout < spin bound, ou FAIL-tag no bound-exit).
4. **B5** (parâmetro `gate` no kick).
5. **B7, B10** (hardening + cobertura).
6. Rebuild → novo md5 → copiar para o worker → conferir md5 nos dois nós
   → re-rodar o par com `DS4_TP_GATE_TRACE=1 DS4_VK_DUMP_SPANS=1`. Se
   ainda falhar, o DIAG corrigido imprime os endereços reais e decide
   definitivamente a questão da geometria (§3.3) — se o slab estiver fora
   do range do arquivo, o próximo suspeito é o caminho dos endereços 0
   (B6) e a janela B4.

## 7. Pendências que permanecem da auditoria anterior

- Warm-up do pipeline cache do worker (skew de 10+ s no gate 1).
- Sysctls do worker (`vm.compact_unevictable_allowed=0` confirmado no nó 1?).
- `ethtool -S ... | grep pfc` para decidir UC vs TCP-only (o run 15 teve
  timeout de RDMA bulk round → fallback TCP funcionou).
- Atribuição do kernel do fault (item 3.7 da auditoria anterior) se o
  fault reaparecer fora da cascata.
- Invariantes: header 15 s; exchange deadline 35 s;
  `DS4_TP_RDMA_ROUND_TIMEOUT` 5 s; spin bound 132e9 (~55 s);
  `DS4_VK_TP_ARRIVAL_TIMEOUT` 90 s (proposto: ≤ 30 s, B4).
