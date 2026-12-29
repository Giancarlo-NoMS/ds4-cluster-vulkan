# Auditoria geral do backend Vulkan — 2026-08-12

> Verificação solicitada antes de qualquer trabalho novo. Leitura completa de
> `ds4_vulkan.c` (5027 linhas), `vulkan/vk_setup.c`, `vulkan/vk_mem.c`,
> `vulkan/vk_pipeline.c`, `vulkan/ds4_vk_stubs.c`, os 51 shaders `.comp`,
> `gen_spv.sh`/`gen_vk_stubs.py`, regras do Makefile, e conferência pontual
> contra o contrato `ds4_gpu.h`, o reference Metal (`ds4_metal.m` /
> `metal/moe.metal`) e o CPU reference em `ds4.c`.
>
> **Baseline verificado:** `make vulkan` limpo; `tests/test_vulkan_parity` =
> 605/605 (0 falhas); com `DS4_VK_VALIDATION=1` = **zero** erros/avisos de
> validation layer; tree limpa (`git status` vazio; último commit `ecb521f`
> já contém os fixes de RoPE/MoE pendentes do handoff); box com
> `vm.compact_unevictable_allowed=0` e `ulimit -l` unlimited.
>
> Classificação: **[B]** bug de corretude confirmado · **[H]** hazard de
> lifetime/sincronização (UB latente) · **[I]** incoerência/semântica
> pendente · **[L]** limitação funcional ativa · **[G]** gap de cobertura de
> teste.

---

## Bugs confirmados (corretude)

### B1 — MoE batch: route weights NÃO são por-token (bug real, ativo no prefill)
**Arquivos:** `vulkan/shaders/vk_moe_pair_swiglu.comp`, `ds4_vulkan.c`
(`ds4_vk_routed_moe_impl`).

O fix `ecb521f` tornou a tabela de endereços por-(token,slot) para os
**experts**, mas o kernel continua lendo os **pesos de rota** só por slot:

```glsl
pc.dst_mid.v[out_base + first_row + row] =
    silu * uv * pc.weights.v[slot];          // ← usa slot, ignora token
```

O reference Metal indexa por token (`metal/moe.metal:711/753/891/1195`):
`selected_off = token * n_expert_used + slot; mid = ... * weights[selected_off]`.
O engine entrega o tensor `weights` como `[n_tokens][n_expert_used]`
(confirmado pelo loop TP em `ds4.c:30365` e pelo `vk_router_weights.comp`,
que escreve em `token*n_expert_used + i`). Logo, com `n_tokens > 1` **todos
os tokens usam os pesos do token 0** no mid (e portanto no down/out).

Agravante: o check de tamanho em `ds4_vk_routed_moe_impl` valida só
`n_expert*4` bytes para `selected`/`weights` (deveria ser
`n_expert*n_tokens*4`).

Por que não foi pego: o teste de batch do harness usa `bw[t*N_USE+s] = wgt[s]`
— **os mesmos pesos para todos os tokens** (tests/test_vulkan_parity.c:2678)
— então o oracle reproduz o bug (ver G1). Este é, muito provavelmente, um dos
**contribuidores da divergência do prompt-test** (logits_max ~23.9): qualquer
prompt com ≥ 2 tokens tem o MoE do token 1+ com peso errado.

### B2 — MoE batch: cap rígido de 16 tokens derruba o prefill inteiro
**Arquivo:** `ds4_vulkan.c` (`ds4_vk_routed_moe_impl`).

```c
int32_t sel[6 * 16];
if (n_tokens > 16) return 0;
```

O engine não chunka MoE no prefill (`ds4_effective_prefill_chunk` →
`cap = prompt_len` para prompts ≤ 4096 sem TP). Qualquer prompt com mais de
16 tokens após tokenização → `routed_moe_batch_tensor` retorna 0 → prefill
aborta. Ainda não foi atingido porque os prompts testados eram curtos
("What is the capital of France?" ≈ 8-9 tokens), mas é um teto funcional
duro. O buffer deveria ser alocado dinamicamente ou o engine precisaria
chunkar.

### B3 — Decode-rows (server): comp cache lido como f16, mas no Linux é f32
**Arquivo:** `ds4_vulkan.c` (`ds4_gpu_attention_decode_rows_rope_tensor`).

O wrapper do caminho batch do servidor hardcoda `comp_kv_f16 = 1` e declara
`comp_kv_t.bytes = n_comp * head_dim * 2`, passando a rota indexed para
`attention_indexed_mixed_batch_heads_tensor` (que também hardcoda f16).
Porém `DS4_GPU_ATTN_COMP_CACHE_F16 == 0` no Linux (`ds4.c:14949-14956`): o
cache comp persistente é **F32** — o kernel lê a metade inicial de cada
linha interpretada como halfs → atenção errada (sem OOB, valores errados).
O caminho single-token está correto (o engine passa 0 lá). O caminho
decode-rows ainda não foi exercitado com o modelo real (rota `ds4-server`
micro-batch, Phase 4) — por isso sobreviveu. Fix: usar
`comp_kv_f16 = DS4_GPU_ATTN_COMP_CACHE_F16` (0) e bytes = 4B/elem, ou ler
o formato de `rows[i]`.

### B4 — Argmax: tie-break pode devolver índice não-mínimo (dois estágios)
**Arquivo:** `vulkan/shaders/vk_argmax.comp`.

- **Stage 0** (por chunk): escolhe a **lane mais baixa** que detém o máximo
  (`subgroupBallotFindLSB`) e depois re-deriva o primeiro elemento-máximo
  *daquela lane*. Se a lane 0 tem o máximo no seu 2º elemento (índice 64) e
  a lane 1 no 1º (índice 1), o output é 64 em vez de 1 — o menor índice
  pode estar numa lane maior.
- **Stage 1** (entre chunks): as chunks são distribuídas `c = lane, lane+32,
  ...`; escolher a menor **lane** não equivale a escolher a menor **chunk**
  (ex.: máximo nas chunks 5 e 36 → lane 5 e lane 4 → ballot escolhe a 4,
  cuja primeira ocorrência é a chunk 36, mas o menor índice global está na
  chunk 5).

O teste do harness cobre empate "fácil" (índices 3 e 77777: chunk 0/lane 3
vs chunk 75/lane 11 — a menor lane coincide com o menor índice) e um
single-chunk com máximo único. Empates exatos em logits reais são raros,
mas o contrato é "menor índice" e o caminho está errado. Fix: reduzir
`(valor, índice)` por `subgroupMin` de índice entre os detentores do máximo.

### B5 — `vk_hc_split_weighted_sum_norm`: shared overflow para n_embd > 4096
**Arquivo:** `vulkan/shaders/vk_hc_split_weighted_sum_norm.comp`.

`shared vec4 row_shmem[1024];` com `for (i = tid; i < n4; i += 256) row_shmem[i] = v;`
e `n4 = n_embd/4` — o host (`ds4_vk_hc_split_weighted_sum_common`) **não
valida n_embd ≤ 4096**. DS4F (4096) cabe exatamente; qualquer modelo maior
(ou uso indevido da API) escreve fora do LDS. Adicionar a validação.

### B6 — `vk_kv_fp8_quantize`: chunk de 64 sem bounds-check (espelho do Metal)
**Arquivo:** `vulkan/shaders/vk_kv_fp8_quantize.comp`.

O loop `for (off = 0; off < n_nope; off += 64)` lê/escreve
`pc.x.v[base + off + tid]` sem checar `off + tid < n_nope`. Seguro para o
DS4F (448 = 7×64 e 384 = 6×64), mas qualquer `n_nope` não-múltiplo de 64
(contrato permite; o kernel irmão `vk_kv_fp8_store` é bounds-checked) causa
OOB. Espelha o Metal de propósito — documentar a pré-condição no host ou
guardar como no store.

---

## Hazards de lifetime / sincronização (UB latente)

### H1 — `ds4_vk_pending_drain` libera CBs submetidos DEPOIS do valor esperado
**Arquivo:** `vulkan/vk_setup.c`.

`ds4_vk_timeline_host_wait(value)` drena a lista **inteira** de CBs
pendentes, mas só os submits com signal ≤ value têm conclusão garantida.
Cenário concreto (caminho GLM streaming, `ds4.c:41946`):
`signal_selected_readback_ready` (submit V) → engine grava mais dispatches →
`flush_commands` (submit V+1) → `wait_selected_readback_ready(V)` → o drain
libera o CB do submit V+1 **em voo** (UB; RADV pode dropar o trabalho).
Nos caminhos DS4F atuais o `commit_and_wait` submete-e-espera o valor mais
novo antes de drenar, então não é atingido — mas o desenho é frágil. Fix:
guardar o signal value junto de cada CB pendente e drenar só os ≤ value.

### H2 — `ds4_vk_span_release` / crescimento de scratch sem esperar o GPU
**Arquivos:** `vulkan/vk_mem.c`, `ds4_vulkan.c`.

`ds4_vk_span_release` faz `vkDestroyBuffer` + `vkFreeMemory` e o caller
(`ds4_gpu_tensor_free_in_place`) faz `munmap` **sem esperar** a timeline.
Quando um scratch cresce (`g_topk_scratch`, `g_router_scratch`,
`g_flash_scratch`, `g_argmax_scratch`, `g_moe_addr_scratch`,
`g_attn_mask_scratch`), o free ocorre com o frame cb **gravado e não
submetido** contendo dispatches que referenciam o buffer destruído; o
`munmap` devolve as páginas ao kernel (o VA pode ser reutilizado por outro
mmap). Quando o cb é submetido, os comandos antigos leem páginas
desmapeadas/reutilizadas → GPUVM fault ou corrupção silenciosa. Hoje o
crescimento raramente acontece após o primeiro uso (formas fixas por
sessão), mas é UB real. Fix: crescer via nova alocação e liberar a velha
só depois de `end_commands`/wait (ou nunca — manter o maior tamanho).

### H3 — `tensor_free` de tensores do engine com flushes pendentes
Mesma classe do H2: o engine faz `flush_commands` por layer no prefill
(submit **sem wait**); se o engine liberar tensores do grafo com esses CBs
ainda em voo (caminhos de erro, teardown de sessão, `metal_graph_free`),
`ds4_gpu_tensor_free` → `ds4_vk_span_release` destrói buffers pendentes.
O teardown normal passa por `end_commands` (wait), mas caminhos de erro
não têm essa garantia.

### H4 — `ds4_vk_pending_push` overflow: OOB se o wait falhar
**Arquivo:** `vulkan/vk_setup.c`.

```c
ds4_vk_timeline_host_wait(g_vk.timeline_value);   /* pode falhar (device lost) */
g_pending_cbs[g_n_pending_cbs++] = cb;            /* g_n_pending_cbs == 4096 → OOB */
```
Se o wait retornar 0, o drain não roda e o push escreve 1 elemento além do
array. Extremamente improvável (device lost), mas é um write fora de banda;
checar o retorno e dropar com erro explícito.

### H5 — Arena do modelo: identidade do fd validada só por tamanho; assume offset 0
**Arquivo:** `vulkan/vk_mem.c` (`ds4_vk_model_arena_ensure`).

- `use_pread = fstat(fd).st_size >= file_size` — se `g_model_fd` apontar
  para **outro** arquivo com tamanho ≥ o modelo (registro anterior de um
  modelo diferente, harness, `set_model_fd_for_map`), o `pread` copia os
  bytes do arquivo errado para a arena. Comparar `st_dev`/`st_ino` com o
  arquivo do mapeamento (ou validar via `ds4_gpu_set_model_fd` pairing).
- O copy assume que `file_base` corresponde ao offset 0 do arquivo.
  `set_model_map_range`/`_spans` recebem ranges que podem começar em
  offsets > 0; nesse caso a arena conteria o início do arquivo no lugar
  do range (hoje o engine registra o map completo, então não é atingido —
  mas o contrato permite).

### H6 — Arena: falha tardia deixa spans apontando para memória liberada
**Arquivo:** `vulkan/vk_mem.c`.

- Após `ds4_vk_model_import` ter sucesso, um `realloc` do registro de
  regiões que falhe retorna 0 com a arena importada e sem registro → o
  caller (que também recebe 0) pode chamar `munmap`/liberar, deixando
  spans que apontam para a arena desmapeada (fault na próxima resolução de
  endereço e no `spans_release` do shutdown).
- Import parcial: se `ds4_vk_model_import` falha no chunk N, o caller faz
  `munmap(arena)` mas os chunks 0..N-1 continuam registrados → dangling
  spans. Liberar os spans recém-importados antes do munmap.

### H7 — Host-write durante capture: barreira perdida em abort
**Arquivos:** `vulkan/vk_pipeline.c`, `ds4_vulkan.c`.

`ds4_gpu_tensor_write/copy` durante um decode-graph capture não falham e o
`ds4_vk_note_host_write` é consumido pela primeira barreira gravada **na
capture cb**. Se a island for abortada (retry eager), o dirty-flag já foi
limpo e a barreira HOST_WRITE→SHADER_READ se perde — a re-gravação eager
não ordena a escrita. Os caminhos capture-eligible não escrevem por host
hoje (e readback/write mid-island falham loud em outros pontos), então é
defensivo; `tensor_write` deveria retornar 0 com capture ativa, como o
`fill_f32` já faz.

---

## Incoerências / semântica pendente

### I1 — Comp pool do prefill no primeiro chunk (decisão pendente do handoff)
**Arquivos:** `vulkan/shaders/vk_comp_prefill_pool.comp`, `ds4.c:12452-12504`.

Confirmado o mecanismo: o CPU reference (`compressor_pool_decode_state`)
sempre faz softmax sobre as 8 linhas do state (rows 0-3 = metade inicial,
rows 4-7 = metade final), enquanto o pool do prefill Vulkan/CUDA, para
`c==0` sem replay, usa só os 4 candidatos diretos do bloco 0. Observações
adicionais desta auditoria:
- O state do CPU inicia com `DS4_NEG_INF` (`ds4.c:12351`) e o pool do CPU
  guarda `max_score <= -inf/2 → 0`; com rows 0-3 = -inf elas **não**
  contribuiriam (exp(-inf)=0) → o pool do CPU no primeiro chunk deveria
  ser matematicamente igual ao do GPU. O diff medido (cpu 0.3438 = 2× gpu
  0.1719, e cpu[0] == gpu[1]) **não é explicado** só pela presença das
  rows extras — sugere que a divergência vem de outra fonte (ver B1: pesos
  do MoE por token, que afeta o prompt-test a jusante, ou do conteúdo do
  state no caminho exato do prompt-test).
- O pool do GPU seeda as rows 0-3 do state com o **último grupo do chunk**
  (`cutoff-ratio`) antes do pool, mas o pool `c==0` sem replay não as
  consome — só o `ratio4_replay` (chunk seguinte) as usa. Semântica
  interna consistente com o CUDA, mas vale re-validar o prompt-test depois
  do fix de B1 antes de decidir quem está "errado" aqui.

### I2 — Rope tail: comentário do header diz "neox mode", código é adjacent-pairs
**Arquivo:** `vulkan/shaders/vk_rope_tail.comp` (cabeçalho vs. corpo). O
corpo (fix `ecb521f`) está correto para DS4F; o comentário desatualizado
induz a erro.

### I3 — `vk_comp_pool` (decode) sem guard de denominador zero
**Arquivo:** `vulkan/shaders/vk_comp_pool.comp`.

`1.0f/sum_e` com `sum_e == 0` (todas as 8 scores -inf — estado nunca
armazenado) → inf/NaN; o CPU reference devolve 0 nesse caso
(`max_score <= DS4_NEG_INF*0.5 → out=0`). Só alcançável por mau uso da
API, mas o guard é barato e fecha a lacuna.

### I4 — `sort_i32_rows_asc` só ordena a maior potência de 2 ≤ top_k
**Arquivo:** `vulkan/shaders/vk_sort_i32_rows_asc.comp`.

`for (k = 2; k <= top_k; k <<= 1)` — para top_k não-potência-de-2 (ex.
384), os elementos além de 256 nunca são comparados. Espelha o Metal e o
DS4F usa top_k=512/128 (potências), mas o wrapper não valida. Documentar
ou rejeitar não-potências.

### I5 — Log de init reporta subgroup do device, não dos pipelines
**Arquivo:** `vulkan/vk_setup.c`. O print "subgroup 64" (760M) enquanto
todos os pipelines são criados com `requiredSubgroupSize=32`. Cosmético,
mas confunde debugging.

### I6 — `spec_hash_fn` ignora os offsets dos map entries
**Arquivo:** `vulkan/vk_pipeline.c`. Dois specs com os mesmos dados e
constantIDs em offsets diferentes colidem. Uso atual (1 entry, offset 0)
é seguro; teórico.

### I7 — `memcmp` na chave do decode-graph com padding possível
**Arquivo:** `ds4_vulkan.c` (`ds4_vk_decode_graph_find`). Se
`ds4_decode_graph_key` tiver padding não inicializado, chaves logicamente
iguais podem não casar (e a `find` devolve um slot novo). O engine
zero-inicializa; defensivo: comparar campos ou usar hash dos campos.

---

## Limitações funcionais ativas (caps com fail loud — documentar no README)

| # | Onde | Limite | Impacto |
|---|---|---|---|
| L1 | `attention_decode_heads_tensor` | `n_comp > 2048` ou `n_raw+n_comp > 2048` → retorna 0 | contextos longos (> 8k ctx no DS4F) falham a atenção decode |
| L2 | `routed_moe_impl` | `n_tokens > 16` → retorna 0 (ver B2) | prefill de prompts > 16 tokens falha |
| L3 | `ds4_gpu_dsv4_fp8_kv_quantize_tensor` | `n_nope` precisa ser múltiplo de 64 (ver B6) | DS4F ok |
| L4 | `ds4_gpu_hc_rms_norm_mix_f16_tensor` | só `n == 16384 && out_dim == 24` | DS4F ok; GLM recusa |
| L5 | `ds4_gpu_indexer_score_one_tensor` | só `head_dim == 128 && n_head % 4 == 0` | DS4F ok |

---

## Gaps de cobertura do harness (por que os bugs sobreviveram)

| Gap | Bug | Detalhe |
|---|---|---|
| G1 | **B1** | batch MoE usa os mesmos `wgt[s]` para todos os tokens → oracle reproduz o bug |
| G2 | **B4** | empates do argmax só no caso em que menor lane == menor índice; multi-chunk com tie "cruzado" e tie intra-chunk em lanes diferentes não testados |
| G3 | **B3** | decode-rows (`attention_decode_rows_*`) não exercitado com comp cache f32 (testes usam sintético f16) |
| G4 | **B5** | `hc_split_weighted_sum_norm` testado só com n_embd ≤ 4096 |
| G5 | B2/L2 | nenhum teste de MoE batch com n_tokens > 16 |

---

## O que foi verificado como correto (amostra)

- Pipeline/feature chain consistente com os SPIR-V gerados (Int64 via
  `PhysicalStorageBufferAddresses`, Float16/Storage16 habilitados);
  validation layer limpa.
- BDA + push constants ≤ 128 B em todos os dispatches (contados).
- Timeline semaphore: `signal_selected_readback_ready` /
  `commit_and_wait` pareiam 1:1 com os valores do engine; short-circuit
  contra o contador real do semáforo (fix do difficulty #5 mantido).
- Decode-graph capture/replay: stream order preservada
  ([pre] → island → [post]), SIMULTANEOUS_USE, kill/abort nunca liberam CB
  submetido, invalidate espera a timeline antes de liberar.
- Model arena: cópia via `pread` + DONTNEED por chunk de 256 MiB, mlock,
  recusa de import grande com sysctl=1, dedup de spans, translate antes do
  delta em `ds4_vk_addr_of`.
- Shaders auditados em detalhe (matvec q8_0/f16/f32, MoE pair/sum6 —
  exceto B1 —, flash-attn split/reduce, attn prefill, FP8 kv, compressor,
  router, topk, indexer, HC, utilities): geometria, reduções por subgroup,
  f16r RNE manual e masking batem com o Metal/CPU reference; as
  barreiras dos kernels fundidos (qkv_norm_rope_store, hc_split_*) são
  workgroup-uniformes (o `if (!kv_task) return` é uniforme porque `task`
  é `gl_WorkGroupID.y`).
- `make vulkan` limpo e 605/605 com e sem validation layers.

## Recomendações imediatas (ordem)

1. **Fix B1** (pesos do MoE por token) + check de tamanho de
   `selected/weights` — provável contribuidor da divergência do
   prompt-test; re-rodar `--metal-graph-prompt-test` depois.
2. **Fix B2** (cap de 16 tokens do MoE batch) antes de qualquer prompt
   realista.
3. **Fix B3** (f32 comp cache no decode-rows) antes de exercitar o server.
4. Tratar H2/H3 (watermark de pending CBs + nunca destruir spans com
   trabalho pendente) como parte do hardening do Phase 5.
5. Re-abrir I1 (comp pool c=0) só depois de B1, comparando contra o CPU
   reference com o mesmo seed — a decisão "quem está certo" depende de
   uma medição limpa.
