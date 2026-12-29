# Auditoria #2 — Performance do backend Vulkan — 2026-08-12 (pós-reboot)

> Segunda auditoria, escopo **performance** (a primeira foi corretude: `AUDIT-2026-08-12-vulkan.md`).
> Objetivo: documentar POR QUE a geração Vulkan roda a ~0.3-2 t/s e listar os problemas
> para correção posterior — **nenhuma correção foi aplicada nesta auditoria**.
> Método: análise estática do código (`ds4_vulkan.c`, `vulkan/vk_setup.c`,
> `vulkan/vk_pipeline.c`, `vulkan/vk_mem.c`, shaders `.comp`, caminhos do engine em
> `ds4.c`) + journal do kernel do crash anterior. O modelo NÃO foi rodado.

## Contexto

- **Observado** (handoff de bring-up): geração ~0.3-2 t/s no 96 GB box (8600G/760M,
  8 CUs, DDR5-8000). Roofline estimada para decode ~5-10 t/s (§Roofline abaixo) → gap
  de 5-30×.
- **Corretude está OK**: harness 624/624 verde (rodado agora, pós-reboot, memória
  estável 87 GB livres), fixes B1-B6 do audit #1 commitados (`87b0495`). O problema é
  puramente velocidade.
- **O crash (tela preta)**: journal `-b -1` mostra 5× `amdgpu ring gfx_0.0.0 timeout`
  (19:43:50 → 19:48:32) causados pelo processo **`submit_cost_tes`** — o
  microbenchmark standalone de custo de `vkQueueSubmit` que a sessão anterior estava
  rodando (fora da árvore; não existe mais). Os ring resets repetidos derrubaram o
  display. **Regras para medições futuras em §P11.**
- **Instrumentação de timing já existente no working tree** (não commitada, parte da
  investigação interrompida — mantê-la):
  - `DS4_VK_TIME_SUBMIT=1` (`vk_setup.c`): imprime custo de `vkQueueSubmit` vs wait;
  - `DS4_VK_DEBUG_DG=1` (`ds4_vulkan.c`): loga capture/replay dos decode graphs;
  - `DS4_METAL_DG_GATE=1` (`ds4.c`): loga as condições que gateiam os decode graphs.
  Usar com `-n` pequeno nas próximas medições (nunca em loop apertado — ver §P11).

Classificação: **[P-C]** crítico estrutural · **[P-A]** alto impacto · **[P-M]** médio
· **[P-B]** baixo. "Fix sugerido" é orientação para a próxima sessão, não implementação.

---

## P1 [P-C] — Readback do `selected` do MoE com submit+wait POR CAMADA POR TOKEN

**Arquivo:** `ds4_vulkan.c` (`ds4_vk_routed_moe_impl`, ~linha 3398+).

O fix de corretude #9 do handoff (commit `c45deef`) resolveu o bug do `selected`
stale, mas a solução escolhida custa caro: **o kernel de MoE não sabe descobrir os
endereços dos experts sozinho** — a CPU lê os ids, monta uma tabela de endereços em
scratch host, e o kernel consome a tabela. Para ler os ids corretamente:

```c
/* readback the selected ids (coherent) ... Flush the frame cb first */
if (g_vk.capture_cb) return 0;
if (g_vk.cb_active && g_vk.cb_has_work) {
    if (!ds4_vk_submit_cb(true)) return 0;   /* ← submit + WAIT */
} else if (!ds4_vk_timeline_host_wait(g_vk.timeline_value)) { ... }
... memcpy(sel, selected->ptr, ...);           /* ← readback host */
... monta addrs[n_slots*3] via ds4_vk_addr_of → scratch → ds4_vk_note_host_write();
```

O engine chama `ds4_gpu_routed_moe_one_tensor` **uma vez por camada por token** no
decode (e uma vez por camada no prefill). Consequências por token:

- **43 submit+wait completos por token** (um por camada): a GPU drena tudo o que fez
  até o router finalize, a CPU espera (`vkWaitSemaphores`), lê ids, monta tabela,
  regrava scratch, submete o resto. CPU e GPU fazem ping-pong por camada com
  **zero overlap** — a latência de ~43 round-trips soma ao tempo de GPU, não é
  escondida.
- O submit extra fecha o frame cb no meio da camada → mais um
  `vkAllocateCommandBuffers` no próximo dispatch + mais um submit no island B
  (§P7, §P8).
- Anula grande parte do benefício dos decode graphs: mesmo com replay, o meio da
  camada (que contém o MoE) é sempre re-encodado e re-sincronizado.

**Fix sugerido (depois):** portar as variantes `_id_` do Metal
(`kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32` etc.), em que o kernel lê `selected`
no GPU e calcula `base + id * expert_bytes` em-kernel — elimina o readback, a tabela
host e o submit+wait por camada. Manter o caminho host-side apenas para
streaming/TP/async-load (que já têm protocolo próprio de events). Nota: o pair
kernel já recebe `nb02` (expert bytes) nos push constants — só falta usá-lo.

---

## P2 [P-C] — Barreira de memória COMPLETA antes de CADA dispatch

**Arquivo:** `vulkan/vk_pipeline.c` (`ds4_vk_dispatch` → `ds4_vk_barrier_shader_cb`).

```c
/* Coarse full barrier before every dispatch (plan.md 1.5): correct
 * v1 serialization for UMA (cheap on the 780M); fine-grained barriers
 * are a Phase-5 tuning item. */
mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
vkCmdPipelineBarrier2(cb, &dep);
```

O comentário "cheap on the 780M" **nunca foi medido** — e o alvo real é o 760M
(8 CUs, 2 MB L2). Contagem estimada de dispatches por token (§P4/P5 + estágios
híbridos): ~40-60 por camada × 43 camadas ≈ **1.700-2.600 dispatches/token** ⇒ o
mesmo número de barreiras `ALL_COMMANDS→ALL_COMMANDS`. Cada uma dessas barreiras no
RADV/RDNA3 vira `s_waitcnt`+drain de pipeline e flush/invalidate de caches (L0/L1/L2);
entre dois dispatches o GPU fica sem nenhum work em voo — **todo kernel começa frio,
nenhuma sobreposição de memória entre kernels**, e cada dispatche pequeno paga o
custo de drain sozinho. É o candidato #1 (junto com P1) a explicar o gap de 5-30×.

Agravante local: no MoE, a escrita do address table marca `ds4_vk_note_host_write()`
→ a barreira seguinte vira `HOST_WRITE → ALL_COMMANDS` (mais pesada), 1×/camada.

**Fix sugerido (depois):** política por dependência (barreira só entre dispatches que
compartilham tensores com RAW/WAW), começando pelo ganho fácil: os 8 grupos do
attention output low-rank (§P4) escrevem regiões disjuntas e só leem — **zero
barreiras entre eles**; idem para as passadas do topk. Alternativa intermediária:
barreira por estágio do layer (não por dispatch). A medição do custo real de uma
barreira (microbench in-tree, com waits — ver §P11) deve vir ANTES da escolha.

---

## P3 [P-A] — Sync total por token (`end_commands` espera tudo)

**Arquivo:** `ds4_vulkan.c` (`ds4_gpu_end_commands` → `ds4_vk_submit_cb(true)`).

O encode do token N+1 só começa depois que o token N terminou 100% no GPU. Hoje o
impacto fica mascarado por P1 (que já serializa por camada); quando P1/P2 forem
resolvidos, isto vira o próximo teto. O engine já tem a infra de split-flush
(`flush_commands` sem wait em 2 pontos do decode, `allow_split_flush`) — o backend é
que converte o final de token num ponto de sincronização total (necessário para o
readback de logits, mas poderia ser pipeline: submit sem wait + wait do token N-1
antes do readback dos logits do token N).

**Fix sugerido (depois):** dupla-buffering do readback de logits/argmax com wait
defasado de 1 token (Metal faz overlap similar via shared events).

---

## P4 [P-M] — Attention output low-rank: 1 dispatch por grupo

**Arquivo:** `ds4_vulkan.c` (`ds4_gpu_attention_output_low_q8_tensor`,
`ds4_gpu_attention_output_q8_batch_tensor`).

```c
/* ... Metal's kernel_dsv4_attn_out_low_q8_0_f32 dispatches one q8_0 matvec per
 * group -- mirror both here (a fused single-dispatch kernel is a Phase-5
 * optimization). */
for (uint32_t g = 0; g < n_groups; g++) { ... matvec_q8_0_common(...); }
```

DS4F: `n_groups = DS4_N_OUT_GROUP = 8`, `rank = n_lora_o = 1024` → **8 dispatches por
camada** (decode), cada um com grid de 1024 workgroups — dispatches pequenos, cada um
pagando a barreira do P2. No prefill/batch, o loop é `(token, grupo)` →
`n_tokens×8` dispatches (comentário admite "fused single-dispatch kernel is a
Phase-5 optimization"). Cada `matvec_q8_0_common` ainda faz 2×`ds4_gpu_tensor_view`
(calloc/free) por grupo.

**Fix sugerido (depois):** kernel fundido que processa todos os grupos em um
dispatch (grid z = grupo, mesmo padrão do par gate/up do MoE).

---

## P5 [P-M] — Indexer topk: ~11 dispatches por camada indexer

**Arquivo:** `ds4_vulkan.c` (`ds4_gpu_indexer_topk_tensor`).

Block sort inicial (1-2 passes) + merge `while (len < work_width)` (len dobra de 256
até 129280 → **~9 passes de merge**), cada pass = 1 dispatch com ping-pong scratch;
mais `sort_i32_rows_asc` e os kernels de scores/hadamard-QAT. ≈ **11-13 dispatches
por camada indexer**; DS4F tem ~21 camadas indexer → ~230-270 dispatches/token só
de topk, todos com barreira (P2) e re-leitura dos buffers de candidatos em cada pass.

**Fix sugerido (depois):** avaliar se a fusão do sort asc + mask no merge final
elimina passes; top-k 512 sobre 129280 com radix-select ou bitonic single-pass por
bloco maior; reduzir round-trips de scratch.

---

## P6 [P-M] — Kernels sem o tuning do Phase 5 (vetorização/ocupação)

Nenhum item abaixo foi feito — tudo era "Phase-5 tuning" e nunca aconteceu:

1. **IQ2_XXS pair (`vk_moe_pair_swiglu.comp`)** — os blocos de 66 B são lidos por
   views `u16` escalares (2 B): `qs at +2` via buffer_reference. A estratégia
   "uvec4 row-window" do plano (§3, R3) não foi implementada; loads escalares de 2 B
   não saturam a largura de banda DDR5.
2. **Q2_K down (`vk_moe_sum6.comp`)** — unpack de nibbles escalar, mesma classe.
3. **Q8_0 matvec (`vk_matvec_q8_0.comp`)** — `x` em `vec4` (ok, 16 B alinhado), mas
   `qs` int8 escalar; sem as variantes spec-const A/B (uvec4 vs scalar) que o plano
   prometia medir.
4. **LUT do IQ2_XXS re-staged por workgroup** — `svalues[256]+ssigns[128]` em LDS +
   `barrier()` no início de **todo** workgroup do pair (grid = 256 row_groups ×
   n_tokens × 6 → 1536 workgroups/camada re-carregam a MESMA tabela). Deveria ser
   uniform/constante ou SSBO readonly bindado uma vez.
5. **Wave32 fixo** (`requiredSubgroupSize=32`) no 760M de 8 CUs — ocupação baixa,
   sem persistent threads, sem coopmat (probe diz "coopmat available" mas nada usa).
6. **Prefill sem tiling/GEMM** — `vk_matmul` tiled/coopmat nunca foi escrito; o
   prefill usa os matvecs multi-token (correto, não rápido).

**Fix sugerido (depois):** nessa ordem — (4) é trivial e tira 1536×2 cargas de LDS
por camada; depois (1)/(2) janelas uvec4; depois (3) A/B com spec-const; coopmat só
depois de medir (R1 do plano: RADV coopmat imaturo).

---

## P7 [P-M] — Decode graphs: cobertura parcial + churn de submits

**Arquivos:** `ds4.c` (~21959-22040, ~23355-23390), `ds4_vulkan.c`
(`ds4_gpu_decode_graph_begin/end`), `vulkan/vk_setup.c`.

- As islands cobrem só `TO_QKV` e `FROM_ATTN_TO_FFN`. **O meio da camada** (atenção
  decode, attention output low-rank, hc pós-attn, ffn norm, router, MoE, shared) é
  re-encodado do zero a cada token — o grosso dos ~40-60 dispatches/camada.
- Cada island boundary submete o frame cb **e** o island cb → ~4 `vkQueueSubmit` por
  camada ≈ **~172 submits/token** (+43 waits do P1 + splits + end). RADV ~10-30us
  por submit → 2-5 ms/token só de submit.
- Warm pass no token 1 e capture no token 2 → replay só do token 3 em diante;
  gerações curtas mal aproveitam.
- O replay resubmete o mesmo CB `SIMULTANEOUS_USE` (sem re-record) — correto; o
  custo é o submit em si.

**Fix sugerido (depois):** depois de P1/P2, ampliar a captura (candidato natural: a
camada inteira em 1 CB, com o MoE endereçando experts em-kernel — P1 — e as
escritas host fora do island), o que reduz submits para ~2-3/token; ou pelo menos
reduzir o número de submits em islands adjacentes (agrupar frame+island num submit
com 2 CBs quando não há dependência).

---

## P8 [P-B] — Machinery de submit/wait

**Arquivo:** `vulkan/vk_setup.c`.

- Cada wait = `vkGetSemaphoreCounterValue` + `vkWaitSemaphores` (43+/token por P1) —
  syscalls baratas mas multiplicadas.
- `ds4_vk_pending_drain()` anda a lista de CBs pendentes **a cada wait** e faz
  `vkFreeCommandBuffers` — O(n) por wait; ok hoje.
- `ds4_vk_begin_cb()` aloca CB novo a cada reabertura do frame cb (~45-90/token,
  multiplicado pelos submits de P1/P7) e o free acontece só no drain.
- `ds4_gpu_tensor_view` = `calloc`+aritmética (8+/camada) — trivial.

Nenhum item é dominante sozinho; somam depois que P1-P3 forem resolvidos.

---

## P9 [P-A] — Startup: o modelo é copiado DUAS VEZES (o "CUDA preparing model
tensor mappings" de 27-246 s)

**Arquivos:** `ds4.c` (`accelerator_prepare_model_tensor_spans`, ~2896-2980),
`ds4_vulkan.c` (`ds4_gpu_model_range_replaced`, ~868-886), `vulkan/vk_mem.c`
(`ds4_vk_model_arena_ensure`).

Fluxo real:

1. Registro do modelo → `ds4_vk_model_arena_ensure` copia o GGUF (80.76 GiB) para a
   arena anon via `pread` + `DONTNEED` por chunk (cópia #1, necessária — RADV
   userptr não pina file-backed mmap, §7.2f do plano).
2. O engine então roda `accelerator_prepare_model_tensor_spans`, que para **cada
   tensor** (~1000+) chama `ds4_gpu_model_range_replaced(m->map, off, bytes)` como
   *query* de cache-prep (semântica CUDA: "o backend substituiu esse range?").
   A implementação Vulkan, para todo ponteiro dentro da região registrada, faz:
   ```c
   if (arena_ptr != (const char *)model_map + offset)
       memcpy((void *)arena_ptr, (const char *)model_map + offset, bytes);
   ```
   `translate()` retorna o ponteiro da arena para QUALQUER tensor do modelo ⇒
   **memcpy file→arena de todos os tensores = cópia #2 completa de 80.76 GiB**,
   desta vez através do mmap `MAP_PRIVATE` do engine (page faults + page cache).
   A função retorna 0, então o `if (...) continue;` do engine nunca pula nada.

Isso explica exatamente a observação do plano (§7.2 final): **246 s no primeiro run**
(o `DONTNEED` da cópia #1 descartou o cache; a cópia #2 relê 80 GiB do NVMe) e
**27-29 s nos runs seguintes** (o page cache ficou populado pela cópia #2, que ninguém
descarta). Hazard de memória: a cópia #2 repopula ~80 GiB de page cache sobre o arena
mlockado de 80 GiB — pressão de memória num box de 91 GiB (o kcompactd já está
mitigado pelo sysctl, mas o padrão continua indesejável).

**Fix sugerido (depois):** separar os dois contratos — `model_range_replaced` como
query deve responder 0 **sem copiar** (a cópia só faz sentido no contrato
"host escreveu no range", que no fluxo atual só existe para patch/LoRA); ou expor
uma capability "backend never replaces ranges" para o walk pular o hook. Ganho:
27-246 s por execução + eliminação do pico de page cache.

---

## P10 [P-M] — Prefill

- Mesmo readback P1 por camada (1 chunk para prompts ≤4096, `n_tokens=prompt_len`).
- `vk_attn_prefill.comp`: 1 wave32 por (query, head) — sem tiling/coopmat (§P6.6);
  barreira por dispatch (§P2).
- MoE batch: grid (256 row_groups, n_tokens, 6) razoável; address table host-side
  por call (mesmo design do P1) + `malloc(sel)` por camada.
- O engine flushes por camada no prefill (submit sem wait, 43+ submits) — ok, sem
  waits; só churn de submit (§P8).

---

## P11 [P-B] — Observabilidade e metodologia de medição (pré-requisito das correções)

**O crash desta sessão foi causado por medição, não pelo modelo:** o processo
`submit_cost_tes` (microbench standalone de `vkQueueSubmit`) travou o ring
`gfx_0.0.0` 5 vezes seguidas (journal do boot anterior: 19:43:50, 19:44:55, 19:46:13,
19:47:14, 19:48:32 — "timeout, signaled seq=N, emitted seq=N+2"; cada reset = tela
preta). Um loop de submits sem waits/limites é exatamente a receita para isso.

**Regras para as próximas medições (obrigatórias):**
1. Nunca microbench de submit sem wait: sempre `wait` a cada N submits (N pequeno),
   com número de iterações fixo e `timeout` no processo.
2. Assistir `journalctl -f` por `ring gfx timeout` e `free -g` durante qualquer teste.
3. Nunca rodar o harness/modelo concorrentemente com outra coisa que toque a GPU
   (aviso já existente no handoff — userptr spans + pressão de memória).
4. Preferir medição in-tree (ds4-bench, `DS4_METAL_PROFILE_DECODE_STAGE`, e as envs
   de timing já no working tree) em vez de microbenchs standalone.
5. Manter `vm.compact_unevictable_allowed=0` e `ulimit -l` unlimited (já persistidos).

**Sugestão de instrumentação a adicionar (próxima sessão):** contador de dispatches/
barreiras por token em `ds4_vk_dispatch` (env `DS4_VK_COUNT_DISPATCHES`), timestamps
por estágio (o engine já tem `DS4_METAL_PROFILE_DECODE_STAGE`), e uma medição única
do custo real de `ds4_vk_barrier_shader_cb` (kernel trivial ×2 com/sem barreira) —
isso decide a ordem entre P1 e P2.

---

## Roofline e decomposição do gap (estimativas — validar com medição)

Tráfego DRAM estimado por token (decode, DS4F, pesos por camada):
qkv ~40 MB (q_b 1024×32768, kv menor; Q8_0), attention out ~26 MB (out_a 8×1024×1024
+ out_b 4096×4096, Q8_0), MoE ~42 MB (6 experts × ~7 MB IQ2_XXS/Q2_K), shared ~26 MB,
router ~9 MB, indexer ~8-16 MB (fp4/hadamard) → **~4.5-5.5 GB/token** (43 camadas).
A ~25-45 GB/s efetivos no 760M (8 CUs, L2 2 MB): **~100-210 ms/token ≈ 5-10 t/s**
ideal. Observado 0.3-2 t/s → gap 5-30×, provável decomposição:

| Fonte | Contribuição estimada | Evidência |
|---|---|---|
| P2 barreiras por dispatch | dominante (GPU) | 1.7-2.6k barreiras completas/token |
| P1 round-trips por camada | dominante (latência) | 43 submit+wait/token, zero overlap |
| P4/P5 dispatches pequenos | média | 8+13 dispatches extras/camada + barreiras |
| P6 kernels escalares | média | loads 2 B, sem uvec4 |
| P7 submits (~172/token) | baixa-média | 2-5 ms/token |
| P3 sync por token | baixa hoje, alta depois | mascarada por P1 |

---

## Ordem de correção sugerida (para a próxima sessão)

1. **P1** — MoE com endereçamento em-kernel (variantes `_id_` do Metal): maior ganho
   estrutural; habilita tudo o resto (P7, P3).
2. **P2** — política de barreiras por dependência (começando pelos 8 grupos do
   attention output e passadas do topk, que são livres de dependência entre si).
3. **P9** — eliminar a cópia #2 do startup (27-246 s por run + pico de page cache).
4. **P4 + P5 + P6.4** — fusões e LUT global: reduzem dispatches e custo por
   workgroup.
5. **P6.1/P6.2/P6.3** — janelas uvec4 nos quant formats (medir A/B).
6. **P7** — islands maiores/full-layer capture após P1.
7. **P3** — overlap inter-token (readback defasado de logits).
8. **P11** — instrumentação/medição ANTES de cada passo; revalidar com
   `tests/test_vulkan_parity` (624/624) e o first-token/prompt tests após cada mudança.

## O que NÃO precisa ser re-investigado (verificado OK)

- Push constants ≤ 128 B em todos os dispatches; BDA sem descriptors; timeline
  semaphore pareado com o engine; spans com dedup; arena copiada via pread com
  DONTNEED; validation layers limpas; harness 624/624.
- A lentidão NÃO é falta de decode-graph replay isoladamente (o replay funciona —
  `DS4_VK_DEBUG_DG` mostraria; o problema é o que fica FORA das islands + os
  submits que cada island boundary gera).
- O crash NÃO foi o modelo nem o harness: foi o microbench `submit_cost_tes`
  (§P11). O modelo pode voltar a ser rodado com `-n` pequeno e as regras de P11.
