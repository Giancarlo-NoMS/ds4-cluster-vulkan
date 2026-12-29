# Auditoria #3 — Fases 3 e 4 (integração decode + prefill/batch) — 2026-08-13

> Terceira auditoria do backend Vulkan, escopo **Fases 3 e 4** do plano
> (integração do decode completo + caminho de prefill/batch/servidor),
> solicitada antes do início da Fase 5 (tuning RDNA3).
>
> Método: leitura completa de `ds4_vulkan.c` (5165 linhas),
> `vulkan/vk_setup.c`, `vulkan/vk_mem.c`, `vulkan/vk_pipeline.c`, dos
> shaders das Fases 3/4 (`vk_attn_prefill`, `vk_comp_set_rows`,
> `vk_comp_prefill_pool`, `vk_comp_pool_wide`, `vk_matvec_q8_0_groups`,
> `vk_moe_pair_swiglu`/`vk_moe_sum6` pós-P1, `vk_get_rows_*`,
> `vk_store_raw_kv`), conferência pontual contra o engine (`ds4.c`:
> capture-eligibility dos decode graphs, session-batch paths) e o
> reference Metal/CUDA. **Verificação em execução real** na máquina alvo
> (8700G/760M, 96 GB) com o modelo `ds4flash.gguf` (86.7 GB), além do
> harness completo.
>
> Baseline verificado nesta sessão:
> - `make vulkan` limpo (só warnings cosméticos, listados em §5.8);
> - `tests/test_vulkan_parity` = **1406/1406** rodado **nesta máquina**
>   (760M/RADV PHOENIX) — antes só havia registro de 525/525 aqui;
> - `test_layer_pack` 97/97, `test_engine_mgpu_placement` 101/101,
>   `test_gpu_args_cli` 44/44, `ds4_agent_test` ok,
>   `ds4-eval --self-test-extractors` ok;
> - modelo real (rebuild dos binários): prefill **9.05 t/s**, geração
>   **7.91 t/s** (baseline registrado: ~9.0/~7.9), arena copiada em
>   ~35 s, zero swap, zero erros de driver, arena liberada no exit
>   (88 GB livres depois);
> - `--metal-graph-prompt-test` (64 tokens): **cpu_top=9263 gpu_top=9263**,
>   `logits_max=1.66` (era 23.9 antes do fix B1) — paridade de logits
>   CPU vs GPU confirmada nos binários atuais;
> - **decode graphs medidos em camadas reais** (item pendente do
>   handoff): 166 captures + 249 replays num run de 8 tokens; hits
>   incrementam corretamente (ver §4.1).
>
> Classificação: **[B]** bug de corretude · **[H]** hazard de
> lifetime/sincronização · **[I]** incoerência/cosmético · **[L]**
> limitação ativa · **[G]** gap de teste · **[P]** item de performance
> (Fase 5).

---

## 1. O que está resolvido (verificado no código e na execução real)

### 1.1 Fixes dos audits #1/#2 confirmados nos binários atuais

| Item | Status nesta auditoria |
|---|---|
| B1 (pesos do MoE por token) | **Confirmado.** `vk_moe_pair_swiglu.comp` indexa `weights.v[token*n_expert+slot]`; harness testa batch de 3 tokens com pesos distintos por token; prompt-test agora bate (cpu_top == gpu_top). |
| B2 (cap de 16 tokens do MoE batch) | **Confirmado.** Cap removido; `sel` alocado dinamicamente; teste de 24 tokens no harness. |
| B3 (comp cache f32 no decode-rows) | **Confirmado.** Wrapper usa `DS4_VK_COMP_CACHE_F16` (0 no Linux) e propaga o flag; split kernel lê f32 comp como f16-rounded; harness cobre o caso f32c. |
| B4 (argmax tie-break) | **Confirmado.** Redução `(índice<<5|lane)` via `subgroupMin` nos dois estágios; testes de tie intra-chunk/cross-chunk no harness. |
| B5/B6 (LDS overflow, FP8 bounds) | **Confirmados.** Host recusa n_embd > 4096; quantize com chunk final bounds-checked. |
| P1 (MoE com endereçamento in-kernel) | **Confirmado.** Kernels `_id_` resolvem `base + id*nb02` no shader; readback/address-table/submit+wait por camada eliminados. Sem isso o MoE não poderia estar dentro de um decode-graph island — e os islands capturam em todas as 43 camadas. |
| P2 (parcial) | Escape hatch `ds4_vk_dispatch_nobarrier` existe e é usado em 2 pontos seguros (pair de matvecs com saídas disjuntas; rope rows em slices disjuntos). **A política por dependência ainda não existe** — ver §4.2. |
| P4 (attention output low-rank fundido) | **Confirmado.** `vk_matvec_q8_0_groups.comp` substitui 8 dispatches/8 barreiras por 1 dispatch (grid z = grupo); parity bit-idêntica ao loop por grupo. |
| P9 (cópia dupla do modelo) | **Confirmado na execução:** "CUDA startup model preparation covered 80.76 GiB of tensor spans in **0.000s**" (era 27-246 s). `model_range_replaced` responde 0 sem copiar em regiões pread-importadas. |
| R2 (spans driver-allocated) | **Confirmado.** Arena em chunks de 4 GiB alocados por driver (sem userptr), boundaries em arestas de span (nenhum tensor atravessa chunk); o custo de 170 ms/submit sumiu (7.91 t/s de geração o comprova). |

### 1.2 Questões abertas do handoff da Fase 5 respondidas

1. **Wave32 real nos pipelines (handoff item 1) — RESOLVIDO empiricamente.**
   O print de init ("subgroup 64") reporta o subgroup **do device**, não
   dos pipelines. Evidência de que o RADV honra
   `requiredSubgroupSize=32`: os kernels MoE (`local_size_x=64`) dependem
   de `gl_SubgroupID` ∈ {0,1} para cobrir as 8 linhas por workgroup; com
   wave64 as linhas 4-7 de cada workgroup nunca seriam escritas e o
   harness MoE (1406/1406, inclusive shapes reais 4096×2048×6 slots)
   falharia. Logo os pipelines rodam wave32. O print continua enganoso
   (item I5 abaixo) — trocar para "pipelines wave32" ou reportar o
   subgroup real de um pipeline probe.
2. **Decode graphs em camadas reais (handoff item 3) — MEDIDO nesta
   auditoria.** Ver §4.1.

### 1.3 Itens do plano "Incoerências" (I1) encerrados

- **I1 (comp pool c=0)**: a divergência de logits que motivou o item
  desapareceu com o fix B1 (logits_max 1.66 vs 23.9; cpu_top ==
  gpu_top). O pool do prefill c==0 sem replay é consistente com o CUDA e
  a paridade de logits fecha a questão para DS4F.

---

## 2. Problemas encontrados (abertos)

### 2.1 [H1] — Drain de CBs pendentes continua liberando submits em voo

`vulkan/vk_setup.c`: `ds4_vk_timeline_host_wait(value)` chama
`ds4_vk_pending_drain()`, que faz `vkFreeCommandBuffers` da lista
**inteira** — incluindo CBs submetidos com signal > value, ainda em voo.
O audit #1 já recomendava guardar o signal value por CB e drenar só os
≤ value.

Status hoje: os caminhos DS4F atuais não disparam (o único wait
"defasado" usado pelo decode single-GPU é o `end_commands`, que espera o
valor mais novo; os caminhos `signal/wait_selected_readback` só existem
em streaming/GLM/TP — `ds4.c:24518/41936/43730` são os caminhos
`overlap_selected_shared`/streaming e GLM). **Mas continua sendo UB real
para a Fase 6 (TP/RDMA) e para o streaming**, que são exatamente os
próximos consumidores dessa maquinaria. Correção é pequena (par
{cb, signal} na lista de pendentes) e deveria entrar antes da Fase 6,
não depois.

### 2.2 [H2/H3] — `ds4_vk_span_release` destrói buffer sem esperar o GPU

`ds4_gpu_tensor_free_in_place` → `ds4_vk_span_release` faz
`vkDestroyBuffer`+`vkFreeMemory` imediatamente, sem esperar a timeline.
Os 6 scratches persistentes (`g_topk_scratch`, `g_router_scratch`,
`g_attn_mask_scratch`, `g_rms_fold_scratch`, `g_argmax_scratch`,
`g_flash_scratch`) fazem free+realloc quando crescem.

Análise do fluxo atual: dentro de uma sessão os shapes são fixos (não há
crescimento no meio do encode); entre sessões do servidor, o
`end_commands` do request anterior já drenou a timeline — então hoje o
padrão não é atingido. Mas é **garantia por convenção, não por
mecanismo**: qualquer caminho futuro que cresça scratch no meio de um
encode com flushes pendentes (prefill flusheia por camada sem wait)
vira GPUVM fault ou corrupção silenciosa. Recomendação: crescer para uma
nova alocação e liberar a velha numa lista de "retired" drenada no
próximo `end_commands`/wait (ou nunca liberar — manter o maior tamanho;
os scratches somam ~5 MB no pior caso DS4F, custo desprezível).

### 2.3 [H4] — `ds4_vk_pending_push` ainda pode escrever fora do array

```c
if (g_n_pending_cbs < DS4_VK_MAX_PENDING) { ...; return; }
ds4_vk_timeline_host_wait(g_vk.timeline_value);  /* pode falhar (device lost) */
g_pending_cbs[g_n_pending_cbs++] = cb;           /* == 4096 → OOB */
```

Se o wait falhar (device lost), o drain não roda e o push escreve
`g_pending_cbs[4096]`. Checar o retorno e abortar com erro explícito.

### 2.4 [H5] — Arena: identidade do fd continua validada só por tamanho

`vk_mem.c` (`ds4_vk_model_arena_ensure_impl`): `use_pread` é decidido por
`fstat(fd).st_size >= file_size`. Um `g_model_fd` de outro arquivo com
tamanho ≥ o do modelo (registro anterior de outro modelo no mesmo
processo, harness com fd setado) copiaria os bytes do arquivo errado.
O comentário do plano diz "verified by fstat", mas só `st_size` é
comparado — falta `st_dev`/`st_ino` contra o arquivo do mapeamento (ou
guardar o par (fd, dev, ino) no `set_model_fd`). Hoje o engine seta o fd
uma vez por processo e bate com o map; é defesa de baixo custo.

### 2.5 [H7] — `tensor_write` durante capture ainda não falha (nem barreira garantida no abort)

`ds4_gpu_tensor_write/copy` não checam `g_vk.capture_cb`; a escrita por
host durante um capture só ordena via `ds4_vk_note_host_write()` →
primeira barreira gravada na capture cb. Se o island abortar (retry
eager), o flag já foi limpo e a re-gravação eager perde a barreira
HOST_WRITE→SHADER_READ. Verifiquei os pontos de `tensor_write` no engine
(`ds4.c:15933/16074/20971/26740/27668/27794/31741`): nenhum fica dentro
das fases capture-eligible (TO_QKV / FROM_ATTN_TO_FFN) no fluxo DS4F —
os de router (20971+) são do modo reference, que desqualifica os islands
(`metal_graph_use_reference_*` nas condições `island_a_ok/island_b_ok`),
e os de dspark rodam no setup do grafo. Continua defensivo; o fix
recomendado no audit #1 (`tensor_write` retornar 0 com capture ativo)
segue pendente.

### 2.6 [I3] — `vk_comp_pool` (decode, 8 rows) sem guard de denominador zero

`1.0f / sum_e` com estado nunca armazenado (8 scores -inf) → NaN; o
reference CPU devolve 0. Inalcançável no fluxo real (o emit só ocorre
após 4 tokens armazenados), mas o guard é uma linha e o kernel irmão
`vk_comp_pool_wide` **já tem** o guard (`den != 0.0f ? acc/den : 0.0f`)
— alinhar os dois.

### 2.7 [I2/I5] — Cosméticos pendentes

- **I2**: o header de `vk_rope_tail.comp` ainda diz "neox mode" na linha
  1; o corpo implementa adjacent-pairs (o comentário na linha 79 já
  explica). Trocar a linha 1.
- **I5**: o log de init reporta o subgroup do device (64) enquanto os
  pipelines rodam wave32 (ver §1.2) — confunde qualquer debug futuro.
  Reportar "pipelines wave32 (device default 64)" ou o subgroup real de
  um pipeline.

### 2.8 [L] — `make test` no Linux continua linkando com NVCC

Issue #31 do plano segue aberta: `Makefile:470-480` usa `$(NVCC)` para
`ds4_test`/`ds4_agent_test` em não-Darwin. Nesta máquina o workaround
(compilar com `$(VULKAN_CFLAGS)` e linkar com `cc -lvulkan`) continua
necessário. O fix é trocar as regras para `$(DS4_LINK)`/`$(DS4_LINK_LIBS)`
— as variáveis já existem e são usadas pelos binários principais.

### 2.9 [I4/I6] — Teóricos, inalterados

- sort_i32_rows_asc só ordena potências de 2 (DS4F usa 512/128; sem
  validação no wrapper);
- `spec_hash_fn` ignora offset/size dos map entries (todos os usos atuais
  têm 1 entry no offset 0; colisão teórica).

### 2.10 [L] — Limitações documentadas que permanecem (não são bugs)

- 4 stubs f16-fusion com fallback (únicos avisos de stub no run real):
  `attn_q_b_f16_head_rms_rope_tail`, `attention_output_q8_batch_f16`,
  `matmul_q8_0_f16_out`, `matmul_f16_pair_compressor_store`;
- `hc_rms_norm_mix_f16` só 16384×24; `matmul_f16_router_rows_exact` com
  shape 4096×256 hardcoded (DS4F; GLM recusa);
- prefill attention = 1 wave32 por (query, head), sem tiling/coopmat
  (P6.6 — é o item de maior impacto para prefill t/s na Fase 5).

---

## 3. Gaps de teste observados (menores)

| Gap | Detalhe |
|---|---|
| G-A | O harness cobre `attention_decode_rows_*` com comp f32, mas **não** cobre o caminho indexed do decode-rows com `n_comp > 0` e máscara + sort em um batch multi-row (o caminho `attention_indexed_mixed_batch_heads_tensor` é testado single-row). O caminho multi-row indexed só roda com TP (Fase 6). |
| G-B | `vk_comp_pool_wide` é testado isolado; a cadeia completa `compressor_update_tensor` com `ratio=128` (store → pool wide → norm → rope → shift skip) nunca é exercitada pelo harness — o wide path foi validado só no modelo real (bug #29). Um caso sintético com ratio=128 fecharia a regressão sem custo. |
| G-C | `attention_prefill_masked_mixed_heads_tensor` sem causal (o harness só testa o caso causal prefill); o engine usa essa entrada com n_tokens de queries = keys, então o gap é só de contrato. |

---

## 4. Medições novas (dados para a Fase 5)

### 4.1 Decode graphs em camadas reais (item 3 do handoff — feito)

Run de 8 tokens (`-p "Hello there" -n 8 --seed 42 -c 512`,
`DS4_VK_DEBUG_DG=1 DS4_VK_COUNT_DISPATCHES=1`):

- 166 captures + 249 replays; todos os 43 layers capturam os dois
  islands (exceto camadas hash-router no island B, como esperado);
  hits incrementam corretamente (hits=1 → 2 → 3 …);
- dispatches por token (com barreira): token 0/prefill **2027**, token 1
  (warm) 1694, token 2 (capture) 1484, steady-state replay **715**
  dispatches + **715 barreiras** por token (~16.6 por camada).
  O middle da camada (atenção decode, atenção out low-rank, hc
  pós-attn, ffn norm, router, MoE, shared) segue re-encodado a cada
  token — é exatamente o que o audit #2 (P7) previu, agora com número
  medido.

### 4.2 Barreiras: custo estimado vs medição

715 barreiras `ALL_COMMANDS→ALL_COMMANDS` por token a 7.91 t/s
(≈126 ms/token). Estimativa conservadora de 10-30 µs por barreira no
760M → 7-21 ms/token ≈ **6-16% do tempo do token** só em barreiras —
significativo mas não dominante; o teto continua sendo o tráfego de
memória (loads escalares de 2 B nos quant formats, P6.1-6.3). A ordem
de ataque da Fase 5 deve ser: (1) medição real do custo de uma barreira
(microbench in-tree, regras §P11), (2) P6.1/P6.2 janelas uvec4,
(3) política de barreiras por dependência começando pelas passadas do
topk e pelo split/reduce da atenção (RAW óbvio entre os dois — precisa
manter UMA barreira).

### 4.3 Roofline sanity

Bytes/token estimados no audit #2: ~4.5-5.5 GB. A 7.91 t/s → 36-43 GB/s
efetivos. Com DDR5-8000 dual-channel (~128 GB/s teórico, ~90-110 GB/s
medidos no Phase 0), a eficiência está em **~35-45% do roofline** — o
alvo da Fase 5 é ≥ 70-85%. O gap restante bate com a decomposição do
audit #2 (barreiras + loads escalares + 715 dispatches).

---

## 5. O que foi verificado como correto (amostra das Fases 3/4)

- **Decode-graph state machine** (warm→capture→replay, abort, invalidate
  com wait, SIMULTANEOUS_USE, stream order [pre]→[island]→[post]):
  correta no código e agora **validada em camadas reais** (§4.1).
  A capture-eligibility do engine é coerente: island B exclui camadas
  hash-router (`ffn_gate_tid2eid == NULL`) — o `token` do router hash é
  baked em push constants e ficaria congelado no replay; os paths de
  reference/debug que usam `tensor_write` também desqualificam.
- **MoE pair/sum6 in-kernel** (P1): bounds de `exp_id` nos dois kernels,
  skip de slot inválido sem deref; `nb02`/`nb01` passados por push
  constant; teste de shapes reais (4096×2048, 256 experts, 6 slots) +
  batch de 3 tokens com pesos por token.
- **Prefill attention** (`vk_attn_prefill.comp`): raw/mixed/masked,
  f16/f32 comp, ring com wrap, causal/window/comp-visibility em-kernel,
  f16r RNE manual; 12 casos no harness (incl. ubatch com ring wrap e
  f32 comp). Host guards completos (underflow de first_kpos incluso).
- **Compressor prefill** (set_rows com APE f32/f16, pool 8-slot com
  replay, pool wide ratio-128, finish norm+rope+fp8): mirrors fiéis do
  CUDA/Metal; o path per-token (compressor_update) agora cobre
  ratio-128 sem abortar (bug #29 fechado).
- **Attention output low-rank fundido** (`vk_matvec_q8_0_groups`):
  layout group-blocked, redução bit-idêntica ao loop por grupo.
- **B3 decode-rows**: comp f32 propagado ao split kernel e ao indexed
  path; harness cobre.
- **Arena/spans**: driver-allocated, chunked em arestas de span,
  pread+DONTNEED, idempotência por (file_base, size), translate antes do
  delta em `ds4_vk_addr_of`; run real com 88 GB livres após exit.
- **Argmax B4**, **FP8 B6**, **qkv norm rows/fused**, **indexer scores
  batch com spec QUALITY**, **topk block/merge com spec NTH**: todos
  conferidos contra harness/oracle e guards de host.
- Push constants ≤ 128 B em todos os dispatches conferidos (o maior é o
  fused qkv com 116 B).

---

## 6. Recomendações ordenadas para a Fase 5

1. **Começar pelas medições, não pelas mudanças** (regras §P11 do audit
   #2): custo real de uma barreira no 760M, e A/B uvec4 vs scalar nos
   dois quant formats do MoE (o spec-const ainda não existe nos shaders
   MoE — só nos comentários; implementar o A/B é pré-requisito).
2. **P6.1/P6.2** (janelas uvec4 no IQ2_XXS pair e Q2_K down): o maior
   ganho de decode restante (~35-45% do roofline hoje).
3. **Barreiras por dependência** (terminar o P2): começar pelas passadas
   do topk e grupos do attn output; o split→reduce da atenção precisa
   manter uma barreira (RAW).
4. **H1 (pares {cb, signal} na lista de pendentes)** — barato e
   obrigatório antes da Fase 6/streaming.
5. **H2/H3 (scratch grow sem free imediato)** — política "retire, nunca
   free com trabalho pendente".
6. **Prefill**: tiling/coopmat GEMM (P6.6) e os 4 stubs f16-fusion — só
   se prefill t/s for alvo; medir antes (baseline: 6.6-7.8 t/s nos
   frontiers 1024-6144 já registrados).
7. **P3 (overlap inter-token)**: readback de logits com wait defasado de
   1 token — só depois de 2-4, senão o ganho fica mascarado.
8. Limpeza de 1 dia: H4, H5, I2, I3, I5, Makefile #31.
9. Re-rodar depois de cada passo: `test_vulkan_parity` (1406/1406),
   decode baseline (~9.0/7.9 t/s), prompt-test (cpu_top == gpu_top).

**Veredito geral:** as Fases 3 e 4 estão sólidas — paridade 1406/1406
no harness, prompt-test batendo na máquina alvo, decode graphs
funcionando em camadas reais, e nenhum bug de corretude novo encontrado
nos caminhos DS4F single-GPU. Os problemas remanescentes são hazards
latentes herdados (H1/H2/H3/H4/H5/H7), já conhecidos e fora dos caminhos
exercitados hoje, mais os itens de performance que definem a própria
Fase 5. Nada bloqueia o início da Fase 5.
