# Profiler Qwen3.8-Flash-Next Vulkan — diagnóstico cirúrgico para 8700G + DDR5-8000

> **Contexto:** suporte Vulkan ao Qwen3.8-Flash-Next (`qwen4exp`, UD-Q2_K_XL) está funcional em uma única 780M, mas geração `decode` ronda **2–2,5 t/s** na 8700G + 96 GB DDR5-8000. Roofline UMA esperado é **~8–12×** acima (ver §5). Este documento descreve o inventário de telemetria existente, por que o microbench de DeepSeek **não serve** para Qwen, e o profiler cirúrgico implementado exclusivamente no caminho Qwen (DeepSeek permanece intacto).

Estado: 2026-09-02 12:00 — `DS4_QWEN_PROFILE` + `DS4_VK_TS` + `DS4_VK_COUNT_DISPATCHES` ativos, instrumentação batch/decode, microbench Qwen executado e primeira leva `dp4/rows4` validada em GFX1103. O smoke E2E no modelo real (73,45 GiB) terminou com `exit 0`; após Q5/Q6 F32 rows4 e router top-10 paralelo + `ssm_out` Q6×Q8 default, o decode limpo chegou a `10,65–10,68 t/s` (perfil 93,4 ms GPU, 2254/1882 por token) no smoke 8 tok; no prompt ENSO auditado (`ctx=32768`, `n=48`, `DS4_DESKTOP_FRIENDLY=0`) mediu `prefill 10,71 t/s, generation 10,16 t/s` (segunda onda). Detalhes e hashes estão em `plan_qwen.md` §140–§142. Escopo cobre um nó; TP-EP fica para depois de P0–P6 Vulkan (ver §142.7).

> **⚠️ Auditoria 02/09/2026 pós-plano (correção antes de testes GPU):** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-pos-plan.md` encontrou que o fechamento P0–P6 estava otimista. Ver `plan_qwen.md` §141 para a matriz corrigida. **Divergências que afetam este documento:** (1) MoE fundido só em batch/prefill, não em decode (41% do token) — `§141.2`; (2) IQ2 rows4 sem `dotPacked` real — `§141.8`; (3) GDN sem multi-output (4 dispatches ainda) — `§141.5`; (4) prefill QSA ainda serial por token; (5) head tiled no-op em decode (N=1). **Flags quarentenadas:** `MOE_ROWLISTS`, `OUTPUT_TILED`, `OUTPUT_ARGMAX` (ver §141.6) — não recomendar. `PREFILL_AUTOTUNE` não mede perf, só estima memória; será promovido a `auto_chunk` default após A/B. Baseline controlada ainda pendente (P0).

> **⚠️ Auditoria 02/09/2026 segunda onda (antes de novos testes GPU — revalidação 8700G):** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-8700g-segunda-onda.md` mediu a baseline limpa ENSO acima, corrigiu o plano Vulkan GFX1103 e fixou nova projeção: **15–18 tok/s** com shaders/grafo melhores, **20 tok/s** exige bytes ativos menores (sidecar), **25 tok/s** coincide com roofline DDR5-8000 (4,36 GB/token → 39,6 ms só de leitura) e requer >1 token/passagem (MTP). Principais lacunas: MoE fundido não está no decode (94 IQ2/48 IQ4 selected ainda), shader IQ2 fundido sem `OpSDot`, GDN prefill em 4.608 dispatches/token-loop, QSA 1.536× serial em N=128, rowlist ≠ grouped GEMM Strix Halo. Backlog P0–P8 reordenado em `plan_qwen.md` §142.6 e `docs/QWEN_PROFILER_SUMMARY.md`. Esta documentação foi atualizada **antes** de qualquer novo dispatch Vulkan com a GPU, para preservar o rastreamento em caso de `DEVICE_LOST`/GPUVM fault.

> **Nota de execução:** a arena tocou os dois chunks do modelo em Btrfs sem
> bloqueio de GTT. No perfil steady-state, GDN foi 54,0% (138,8 ms/token),
> MoE 23,3% (59,8 ms), QSA 16,1% (41,4 ms), HC 4,6% e logits Q4_K 1,7%
> (4,5 ms). Os próximos ganhos de banda/reuso são GDN tiled, ROWLIST
> expert-major e logits tiled; WMMA/cooperative matrix está reservado ao
> prefill com `N>=16/32`, não ao decode `N=1`.

> Após os A/B Q5/Q6 F32 rows4 e router paralelo, o binário padrão (sem flag
> extra) atingiu `9,30–9,50 tok/s` de geração limpa em `Hello -n 8` (`9,30` no
> rebuild mais recente), mantendo a mesma sequência textual. Os escapes
> `DS4_QWEN_VULKAN_Q5_ROWS4=0` e
> `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0` permitem reproduzir os fallbacks; o router
> paralelo pode ser desligado com `DS4_QWEN_VULKAN_ROUTER_PARALLEL=0`.

> Revalidação do binário final: `test_qwen_vk_microbench` terminou sem
> `DEVICE_LOST` (`READ 108,6 GB/s`, `COPY 96,8 GB/s`, Q6 F32 rows4
> `0,112/0,256 ms`, output Q4_K `4,540 ms`), e os gates do router passaram
> `71/0` e `72/0` checks. Log/hash do microbench:
> `/tmp/qwen-microbench-router-final-20260901.log`
> (`75f49e9d8a98d0e051630cfea90b681a3afb9fa716c079928d36a336839c03d1`).

> Rebuild final do harness (`/tmp/qwen-microbench-final-rebuild-20260901.log`,
> SHA-256 `c558e9833ae14a5de88ca95fda9f6686d98452f6d12e1982e335994a0fafdda8`)
> repetiu READ `108,2 GB/s`, COPY `96,2 GB/s`, Q6 F32 rows4 `0,116/0,255 ms`,
> Q6×Q8_K `0,065 ms`, Q4 output `4,534 ms`, IQ2 `0,234 ms` e IQ4 `0,384 ms`,
> sem `DEVICE_LOST`.

> O experimento `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=1` levou o smoke a
> `10,55 t/s`, mas a validação ampliada encontrou divergência de stdout em um
> dos quatro prompts (`n=16`). Ele permanece opt-in; o default continua em
> `9,30–9,50 t/s`.

> Controle pós-rebuild sem a flag experimental: `prefill 5,58 t/s`, `generation
> 9,58 t/s`, `exit 0`, mesma sequência e nenhuma mensagem de ativação do
> `ssm_out` Q6×Q8. Log `/tmp/qwen-default-final-rebuild-20260901.log`
> (SHA-256 `b10a1e412699572029cd63fa359577613d9c2c230c995f7ca6e362cf8154c93c`).

> **Status 02/09/2026:** a validação manual em uso normal com Q6×Q8_K foi
> considerada saudável, inclusive com prompts longos e respostas longas. O
> caminho agora é default; `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=0` força Q6 F32
> rows4 para A/B.

> **Implementação MoE 02/09/2026:** o caminho padrão ganhou tiles Wave32
> fundidos para gate+up+SwiGLU (IQ2/IQ3) e down+redução ponderada (IQ4). O
> ROWLIST permanece opt-in no GFX1103. A auditoria e o estado da sessão antes
> do primeiro teste estão em `docs/audits/AUDIT-2026-09-02-qwen-moe-fused.md`.

> **Retomada 02/09/2026:** após o reset manual, o build Vulkan e os gates
> Qwen foram revalidados. A segunda leva de elisão promoveu GDN
> conv→coefficients, HC reduce→inject e as ilhas independentes do Shared MoE.
> No smoke real `Hello -n 8`, o default preservou a sequência do controle e
> reduziu `2254/2206` para `2254/1918` (dispatches/barreiras). Os escapes
> independentes terminados em `_NOBARRIER=0` restauram o caminho conservador;
> detalhes e hashes estão em `docs/audits/AUDIT-2026-09-02-qwen-barriers.md`.

---

## 1. Problema observado

- 8700G (Radeon 780M 12 CU, RDNA3 Wave32, DDR5-8000 ≈ 128 GB/s teórico, ~95–110 GB/s efetivo medido em `vk_mb_stream`) + 96 GB deveria entregar:
  - **modelo DeepSeek DS4Flash** já faz ~8–11 t/s na mesma máquina (760M 8 CU faz 8,4 t/s; 780M 12 CU ~1,3–1,5×).
  - Qwen tem ~988 MB só de MoE roteado (10×1,87 MB×48) + ~970 MB de QKV GDN por token + 326 MB HC → **~2,5–4,5 GB/token** dependendo de cache L2. A ~90 GB/s isso é **28–50 ms/token → 20–35 t/s** ideal banda-bound. Observado 400–500 ms/token → gap 10× é estrutural: submits/barreiras, temporários, leitura de pesos por `(token, slot)` e kernels pequenos.
- `plan_qwen.md` §27 e `AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md` mostraram baseline histórico de **520 `ds4_gpu_end_commands()` bloqueantes por token** e **~2 230 barreiras**, 325 ms só de kernels (52% MoE) + 120 ms de host. Após o batch causal/chunk (`prefill_chunk=32`) o custo caiu, mas decode segue no mesmo grafo escalar `eval_token`.
- `ds4-bench` reporta `prefill_tps` e `gen_tps` agregados; não quebra por camada/estágio nem por kernel — impossível eleger otimização cirúrgica (tiled vs ROWLIST vs fusão HC/GDN) sem attribution.

---

## 2. Inventário de telemetria existente (DeepSeek) e reuso

| Mecanismo | Onde | O que mede | Custo | Reuso para Qwen |
|-----------|------|------------|-------|-----------------|
| `DS4_VK_TS=1` | `vulkan/vk_pipeline.c` OT-0.3 | `vkCmdWriteTimestamp2(ALL_COMMANDS)` por dispatch, histograma por pipeline `name+spec` (período, count, avg, total) | pool 2 MiB, ~2 µs/dispatch | **Reaproveitado, estendido com stage tag** |
| `DS4_VK_COUNT_DISPATCHES=1` | `vk_pipeline.c` | `dispatches / barriers` por `ds4_vk_stats_reset/print` período | zero | **Reaproveitado** |
| `DS4_VK_TIME_SUBMIT=1` | `vulkan/vk_setup.c` | `vkQueueSubmit` vs `wait` em ms por submit | log por submit | mantido |
| `DS4_METAL_PROFILE_DECODE_STAGE` | `ds4.c` DeepSeek Metal | `now_sec()` + `metal_graph_layer_stage_profile_boundary` por estágio com CB splits dedicados | só Metal, só DeepSeek | **Não tocado**; inspirou `QWEN_PROFILE_STAGE` |
| `expert_profile` | `ds4.c` | histograma de locality/cache de routed experts | só DeepSeek top-6 | **Não tocado** |
| `ds4-bench` | `ds4_bench.c` | throughput por fronteira (prefill/gen, first vs steady), CSV | genérico (funciona p/ Qwen) | **Mantido**; Qwen precisa `DS4_QWEN_PROFILE` junto |
| `tests/test_vk_microbench` | `tests/test_vk_microbench.c` | M1–M10: submit cost, barrier cost, DRAM roofline, flash-attn split/reduce, attn_output, MoE pair/sum6 (4096→2048, 6 slots, IQ2_XXS/Q2_K), prefill attention 64q×64h×512, Q8 tiled, coopmat | in-tree com geometria **DeepSeek** (64 heads×512 dim, 4096×2048 MoE) | **Inadequado para Qwen** (§3) |
| `tests/test_vk_clock` | idem | monotonicidade `clockARB`, `gl_SubgroupSize` | 780M calibr. | genérico |

> Conclusão: `DS4_VK_TS` + `DS4_VK_COUNT` já são a base correta (provaram OT-0 em 760M: 57 pipes 0 spills, 96 VGPR max, timestamps corrigiram attribution de `hc_pre` de 20 ms p/ <2 ms). Faltava **stage awareness** e **microbench Qwen** com geometria real (2560, 10240↔320, 10×512, IQ2/IQ3/IQ4).

---

## 3. Por que o microbench de DeepSeek não serve para Qwen

| Diferença | DeepSeek microbench | Qwen real |
|-----------|---------------------|-----------|
| `hidden` / `hc_dim` | 4096 / 16384 (×4) | **2560 / 10240 (×4, low 320)** → HC matvecs 10240×320 vs 16384×24, bytes e waves diferentes, subgroup reduce distinto |
| Experts | 256, top-6, `IQ2_XXS/Q2_K`, mid 2048 | **512, top-10, `IQ2_XS/IQ3_XXS × Q8_K` + `IQ4_NL × Q8_0`**, mid 640, shared exp idêntico mas Q5_K/Q6_K | tráfego `M8` 26 MB vs Qwen 0,9 GiB; aliasing de ALU vs DRAM inverte |
| Attention | pure MLA (64 heads×512, comp 512) + indexer pool | **GDN 36 camadas** (Q/K 16×128, V 48×128, conv 4, estado 3 MiB/camada) + **QSA 12 camadas** (24 Q heads, 2 KV heads, 256 dim, rotary 64, budget 2048, compress 4) | `M6/M7` não cobrem `vk_gdn_recurrence_decode/prefill`, `vk_qwen_qsa_select`, `vk_qwen_attention_indexed` |
| Quant | Q8_0, Q2_K, F16 | **Q5_K (embed, shared gate/up), Q4_K/Q6_K (dense), IQ2_XS/IQ3_XXS/IQ4_NL, BF16 (24 tens), F32, Q8_0, Q8_K** | kernels `vk_matvec_q5_k(_tiled)`, `vk_matvec_iq*_selected` não exercitados |
| Cache | raw 512 + comp 512 | **K/V híbrido BF16/F16/F32 + índice raw F32 + GDN state/history** | hit-rate e spills diferentes |
| Prefill | tiling 32-token para Q8/attn já em `M9/M10` | **batch 4–128 tokens, chunk autotune**, HC batch `rms_norm_weight_group_rows` (× n_tokens) | M9/M10 usavam 64q×64h×512, não 2560-wide HC batch |

Sem fixture Qwen, otimizar `M3 barrier cost` ou `M8 MoE pair` achando que resolve Qwen leva a otimizar shader errado. O fix é o novo harness `tests/test_qwen_vk_microbench` (§6) com shapes extraídos de `tests/fixtures/qwen4_exp/reference.json` e `ds4_qwen4exp_default_profile()`.

---

## 4. Design do profiler Qwen (escopo estrito)

### 4.1 Princípios

- **DeepSeek intacto.** Nenhum `#define DS4_METAL_PROFILE_*` tocado. Todo código novo vive atrás de `DS4_QWEN_PROFILE=1` (alias `DS4_QWEN_VULKAN_PROFILE=1`) e só no executor Qwen (`qwen_vulkan_executor_eval_token`/`_batch`, `src/ds4.c` 60200–60500).
- **Uma CB por token/batch hoje.** Não introduzimos `end_commands` extra no hot path normal. Quando `DS4_QWEN_PROFILE=1`, **opcionalmente** mantemos a CB única (host timings medem só dispatch recording) e **GPU time verdadeiro vem dos timestamps tagueados por stage**. Se o usuário quiser isolamento por stage, pode por `DS4_QWEN_PROFILE_SPLIT=1` (que força `end/begin` por stage) — documentado como modo diagnóstico que inflaciona barrier cost.
- **Dois níveis de attribution:**
  1. **Host stage table** (no `ds4.c`): `name → {count, total_ms, dispatches, barriers, avg}` via `clock_gettime(CLOCK_MONOTONIC)` + snapshot de `ds4_vk_stats_get_*()` antes/depois. Impresso ao fim de cada `eval_token`/`eval_batch`.
  2. **GPU stage-tagged TS histogram** (no `vk_pipeline.c`): cada `vkCmdWriteTimestamp2` carrega `stage = top(stage_stack)` (push/pop em cada `qwen_stage_begin/end`). `ds4_vk_ts_print` agrupa por `(stage, pipeline)` e depois totaliza por stage: `stage total = Σ kernels(stage)`. Permite escolher fusão (OT-4) com evidência.

### 4.2 Stage taxonomy

Estágios estáveis (mesmo nome em decode e prefill; prefill ganha sufixo `_batch` quando a geometria muda):

```
token|batch
  embed               {Q5_K gather}
  repeat_hc
  layer[0..47]
    ple               (só layer=ple_layer quando habilitado)
    hc_attn           {rms_norm_weight, q8_reconstruct, matvec_q8_0 10240→320, silu_scale, reconstruct, matvec_q8_0 320→10240, reduce, matmul_f32 inject}
    attn
      gdn_frontend    {qkv, z, alpha/beta, conv, coefficients}  (36 camadas)
      gdn_recurrence  {decode | prefill}
      qsa_proj        {q_a, k/v, indexer_pool, rope}
      qsa_select      {scores, block_select}
      qsa_attention   {indexed attn, gate, output_proj}
    hc_combine_attn
    hc_ffn
    moe_router        {matvec router 2560→512, softmax}
    moe_selected      {quant Q8_K, gather}
    moe_routed        {gate/up IQ2/IQ3 × Q8_K, swiglu, quant Q8_0, down IQ4, reduce weighted}
    moe_shared        {Q5_K/Q6_K gate/up → swiglu → Q8_0 down}
    hc_combine_ffn
  output_hc
  logits              {matvec output 2560→248320 (~ Q4_K/Q5_K)}
  argmax
```

Dispatches por token esperados (sem split, `DS4_VK_COUNT`):

- `hc_attn` + `hc_ffn` + `output_hc` = 3× (7 dispatches cada) ≈ 21/layer → **1008 dispatches** só HC.
- `moe_router` 1/ layer → 48
- `moe_routed` 2 (gate+up) + 1 (down) + 1 (reduce) ≈ 4×48 =192, mas cada gate/up é `selected` (2 kernels) → ~240
- `gdn` ~ 4–6/layer ×36 ≈ 180, `qsa` ~ 6/layer ×12 ≈72, `combine` 2/layer →96
- total ~ **1800–2300 dispatches/token** (bate com auditoria 2230), **barriers ≈ dispatches** (full ALL_COMMANDS) quando sem `nobarrier`.

### 4.3 APIs adicionadas

**`vulkan/vk_pipeline.h`**
```c
void ds4_vk_qwen_stage_push(const char *stage);
void ds4_vk_qwen_stage_pop(void);
const char *ds4_vk_qwen_stage_current(void);
uint64_t ds4_vk_stats_get_dispatches(void);
uint64_t ds4_vk_stats_get_barriers(void);
```

**`vulkan/vk_pipeline.c`**
- pilha `g_qwen_stage_stack[16]` + `depth`, `push` copia ponteiro literal (caller garante lifetime), `pop` assert.
- `ds4_vk_ts_rec` ganha `const char *stage;` `ds4_vk_ts_hist` ganha `stage`.
- `ts_record` lê `stage = g_qwen_stage_stack[depth-1] ?: "unspecified"`.
- `ts_accumulate` chaveia por `(stage,name,spec)`.
- `ts_print` primeiro imprime **stage totals** ordenados por ns, depois detalhe técnico `stage :: kernel`.

**`ds4.c` (guard `DS4_VULKAN_BUILD`)**
```c
static bool ds4_qwen_profile_enabled(void);
static void ds4_qwen_profile_stage_begin(const char *name);
static void ds4_qwen_profile_stage_end(const char *name);
static void ds4_qwen_profile_token_report(uint32_t pos, uint32_t n_tokens, double total_ms);
```
- `enabled` cacheia `getenv("DS4_QWEN_PROFILE") || getenv("DS4_QWEN_VULKAN_PROFILE")`.
- `stage_begin` faz `clock_gettime`, lê `ds4_vk_stats_get_*`, `ds4_vk_qwen_stage_push(name)`.
- `stage_end` faz `ds4_vk_qwen_stage_pop()`, delta wall, delta disp/barrier, acumula em `g_qwen_stage_stats[]` (linear search, 64 slots).
- `token_report` imprime em `stderr`:
  ```
  ds4: qwen profile token pos=123 n=1 total=412.3 ms  disp=2230 barr=2230  (DS4_QWEN_PROFILE=1)
    stage                    count   total    avg  disp  barr  %token
    moe_routed                  48  171.3 ms  3.57 ms  480   480  41.6%
    gdn_frontend                36   58.2 ms  1.62 ms  180   180  14.1%
    ...
  ```
  ordenado por total, com `%token`. Se `DS4_VK_TS=1` também, logo abaixo vem o histograma `stage :: kernel` para cruzar host vs GPU.

Instrumentação: cada `qwen_vulkan_executor_eval_token` e `_batch` chama `ds4_qwen_profile_stage_begin("token")` no topo e `report` antes do `commit_token`; dentro do loop de layers, cada bloco lógico chama `begin/end` em torno da chamada Vulkan já existente. **Sem `end_commands` extra** por padrão — wall time por stage mede só CPU dispatch-issue, mas `disp/barr` e `DS4_VK_TS` dão GPU truth. Modo `DS4_QWEN_PROFILE_SPLIT=1` adiciona `ds4_gpu_end_commands/begin` por stage para quem quiser wall por stage = GPU inclusive (com overhead de 5–10 ms/token documentado).

### 4.4 Roofline integrado

Para cada estágio, bytes teóricos (modelo) por token:
- `hc_attn`: `2× (10240×320)` Q8_0 → 2× (10240*320/32*34)=~ 6,5 MB + F32 norms.
- `moe_routed` (por layer): 10×1,87 MB =18,7 MB → 48 layers = 898 MB.
- Output: vocab 248320×2560 Q4_K → 635 M×0,5 B ≈ 317 MB (uma vez por token).
Total modelo ≈ 2,8–4 GiB/token. A cada report, se `DS4_VK_TS` ativo, calcula `GB/s = bytes / gpu_ns_stage`.

No 780M, `vk_mb_stream` REPORTA `READ 1 GiB: ~ X ms → Y GB/s` e `COPY 1 GiB`. O profiler usa esse número como referência local (impresso em `ds4: vk profile roofline: stream READ 98 GB/s`). Se stage fica <60 GB/s, é ALU / latência (IQ dequant, GDN state); se >85 GB/s, é banda — já saturado, otimização deve reduzir bytes (ROWLIST) e não shader.

---

## 5. Uso prático na 8700G

### 5.1 Build

```sh
make vulkan -j$(nproc)
# shards em /home/terminator/ai_models/Qwen3.8-Flash-Next/*.gguf
```

### 5.2 Decode isolado (1 token, sem prefill longo — isola kernel cost de host de prompt)

```sh
# Audit 2026-09-02: comando simples é o default (executor/QSA auto). Flags legadas só com warning.
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
./ds4 --vulkan -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  --raw "Hello" -n 1 -c 32 2>&1 | tee /tmp/qwen-profile-decode.log
```

Saída esperada (exemplo 780M): `total ~ 350–500 ms/token`, `moe_routed ~ 45–55%`, `output ~ 15 ms`, `DS4_VK_TS` logo abaixo com `vk_matvec_iq2_xs_q8_k_selected` no topo.

### 5.3 Prefill + decode (batch causal)

```sh
# Audit 2026-09-02: PREFILL_CHUNK default agora é auto (estima memória, ver ds4.c). Override explícito ainda válido.
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
./ds4 --vulkan -m ... --raw "Hello world, this is a long prompt..." -n 4 -c 1024 2>&1 | tee /tmp/qwen-profile-prefill.log
# Para forçar chunk: DS4_QWEN_VULKAN_PREFILL_CHUNK=32  (ou 64). auto_chunk é default.
```

Comparar `prefill_chunk=4` vs `32` vs `64`: o profiler mostra `gdn_recurrence` e `moe_routed` caindo ~2× quando tiled ativa (menos releituras), mas `DS4_VK_TS` capacity pode estourar (`pair capacity exhausted`) — aumentar `DS4_VK_TS_REGION_PAIRS` se necessário.

### 5.4 Benchmark varredura (para curva t/s vs ctx)

```sh
DS4_DESKTOP_FRIENDLY=0 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 DS4_QWEN_PROFILE=1 \
./ds4-bench --vulkan -m ... --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 8192 --step-incr 2048 --gen-tokens 32 --csv /tmp/qwen-bench.csv \
  2>&1 | tee /tmp/qwen-bench.log
# csv dá ctx,prefill_tps,gen_tps ; log dá stage breakdown por fronteira
```

### 5.5 Microbench puro (sem modelo, sem variação de prompt)

```sh
./tests/test_qwen_vk_microbench --help
./tests/test_qwen_vk_microbench 2>&1 | tee /tmp/qwen-mb.log
# Requer DS4_VK_TS=0 para não conflitar com query pool do bench;
# mede stream READ/COPY, Q5_K/IQ2/IQ4 matvecs 2560→320/640 com dados sintéticos
```

---

## 6. Microbenchmark dedicado Qwen

### 6.1 O que faltava

A seção `M1–M10` de `test_vk_microbench.c` usa `NHEAD=64 HD=512` e MoE 4096→2048, que não reproduz 2560→320/640 nem IQ2_XS (74 B/256) vs IQ3_XXS (98 B/256) vs IQ4_NL (18 B/32). Decisão: criar binário dedicado `tests/test_qwen_vk_microbench.c` (não alterar `test_vk_microbench.c` em si, para não perturbar DeepSeek). Ele:

- aloca `driver-allocated` spans (mesmo path do backend) de 1 GiB p/ `vk_mb_stream` roofline (READ/COPY) — baseline de máquina;
- depois bencha isolado, replay com `vkSubmit+wait` mediano N=51:
  - `qwen_hc`: `rms_norm_weight 10240×1` + `q8_reconstruct` + `matvec_q8_0 10240→320` + `silu_scale 320` + `matvec_q8_0 320→10240` + `hc_reduce` — mede fusível `hc_rms_norm_mix` vs separado;
  - `matvec_q5_k` 2560×vocab? embed path;
  - `matvec_iq2_xs_q8_k` 2560→640 e `iq4_nl_q8_0` 640→2560 com `selected` e `rowlist`;
  - `gdn_decode` 1 token e `gdn_prefill` 32 tokens (mesmo estado `[48][128][128]`);
  - `qsa_select` 2048 budget e `attention_indexed` 2048 vs 512 bloco.

Cada caso imprime `ms, MB, GB/s` e valida `isFinite`. O log serve para decidir se otimização local (ex.: `Q5_K×Q8_K` fused) muda GB/s antes de rodar modelo.

Integração: `Makefile` target `qwen-vk-microbench`, `make vulkan` o compila quando `DS4_VULKAN_BUILD` ativo.

### 6.2 Critério de aceite cirúrgico

- `%token` do stage >15% e `GB/s` <65 → **ALU/dispatcher bound** → candidato a VOPD/tiled (ex.: MoE IQ2 dequant hoje 45–48 GB/s no 760M, provado OT-3 +10%).
- `%token` alto e `GB/s` 80–95 → **banda-bound** → única saída é reduzir bytes (ROWLIST expert-major, `DS4_QWEN_VULKAN_MOE_ROWLISTS=1`, ou cache).
- `barriers ≈ dispatches` e `vkQueueSubmit + wait` >30 ms/token → **excesso de fronteiras** → coalescer CBs ou promover `dispatch_nobarrier` onde provado disjunto (OT-5.2).
- `DS4_VK_TS` `pair capacity exhausted` → aumentar pool ou reduzir `prefill_chunk` no bench.

---

## 7. Limites e próximos passos cirúrgicos (ordenados por impacto esperado)

1. **Router paralelo Wave32 (entregue)** — `vk_qwen_router_select_parallel.comp`
   carrega as 512 pontuações uma vez em LDS e reduz os máximos por 16 waves
   com `subgroupMax`/`subgroupMin`; o lane 0 só combina 16 candidatos. Os gates
   top-10/512 passaram 71/72 checks sem falhas. No modelo, `20,41→0,35
   ms/token` (~58×) e generation limpa `8,11→9,42 t/s`; o binário promovido
   chegou a `9,50 t/s`. O gate exige Wave32 e
   `DS4_QWEN_VULKAN_ROUTER_PARALLEL=0` restaura o shader serial. WMMA não é
   usado: a forma 512→10 é uma redução de seleção, não um GEMM com reuso de
   pesos que compense o tráfego.
2. **MoE ROWLIST expert-major** — os shaders `vk_qwen_moe_pair_*_rowlist` já
   existem, mas o A/B real no GFX1103 foi negativo: `batch_moe` subiu de
   97,12 para 312,07 ms e o prefill caiu de 4,21 para 2,89 tok/s. Manter
   gateado por `DS4_QWEN_VULKAN_MOE_ROWLISTS=1` até haver tile expert-major
   que reutilize pesos sem serializar slots na Wave32.
3. **Q5 rows4 decode/prefill (entregue)** — `Q5_K×Q8_K` usa quatro rows por
   Wave32, com ativação Q8_K em LDS e dot4. No GDN de prefill caiu de 198,43
   para 24,76 ms; no decode caiu de 99,2 para 12,6 ms. O A/B limpo chegou a
   7,68 tok/s, e `DS4_QWEN_VULKAN_Q5_ROWS4=0` desliga o caminho.
4. **GDN Q6 F32 rows4 (entregue)** — quatro clusters Wave32 compartilham a
   ativação de 256 valores em LDS; o kernel caiu de `1,88` para `1,54 ms` no
   decode e o lote GDN inicial de `204,72` para `172,42 ms`. O caminho é
   automático no GFX1103 e `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0` restaura o
   fallback. O experimento separado `DS4_QWEN_VULKAN_GDN_Q6_Q8=1` reduziu o
   lote final para `100,50 ms`, mas só duas projeções usaram Q8_K; ele continua
   opt-in até uma validação numérica mais ampla.
5. **GDN `ssm_out` Q6×Q8_K (experimento opt-in)** —
   `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=1` usa um buffer Q8_K dedicado para os
   6144 valores recorrentes. No GFX1103, o kernel caiu de `22,8` para `8,0
   ms/token` e o smoke limpo chegou a `10,55 t/s`, mantendo a sequência curta;
   a flag permanece desligada até validar prompts/NLL mais amplos, pois a
   quantização pode mudar o fluxo autoregressivo. WMMA não é usado no decode
   `N=1`.
   A validação ampliada (`Hello`, fox, prompt em português e cálculo; `n=16`,
   `temp=0`, `seed=42`) encontrou stdout diferente no prompt do fox, embora os
   outros três fossem idênticos e todas as execuções terminassem sem erro.
   Por isso a variante falha o gate de promoção e permanece explicitamente
   opt-in (`DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=1`).
6. **Output head tiled/fused** — o output Q4_K rows4 está em ~4,5 ms, mas
   ainda lê ~317 MB por token; testar tile que reutilize ativação e, com
   `temp=0`, fundir `argmax` para não materializar logits.
7. **HC batch tiled** — `batch_hc_*` já existe, mas o reuso em 32 tokens ainda
   precisa ser medido sem timestamps; verificar `DS4_VK_K_TILED` gate
   `n_tok>=32`.
8. **Fusões e barreiras** — fundir `gate+up+SwiGLU`, down/reduction e promover mais `dispatch_nobarrier` somente quando os slices forem disjuntos; revalidar paridade.
9. **WMMA/cooperative matrix** — experimentar apenas no prefill `N>=16/32`, com tile que mantenha pesos/ativação em LDS/registers; não habilitar no decode `N=1` sem demonstrar redução de bytes.

Cada item deve ser validado por: `DS4_QWEN_PROFILE=1 + DS4_VK_TS=1` antes/depois, paridade `Hello → ","` e suíte `1944→1956 checks`.

---

## 8. Apêndice: implementação (diff)

- `vulkan/vk_pipeline.h/.c`: stage stack + `ds4_vk_stats_get_*` + `stage` em TS hist; `ts_print` com stage totals.
- `ds4.c`: `ds4_qwen_profile_*` + instrumentação só em `qwen_vulkan_executor_*`; seleção Q6 F32 rows4, router paralelo e buffer Q8_K opt-in para `ssm_out`, com escapes A/B; DeepSeek `metal_graph_encode*` intocado.
- `vulkan/shaders/vk_matvec_q6_k_rows4.comp`: quatro rows por Wave32,
  ativação F32 de 256 valores compartilhada em LDS; sem materialização global.
- `vulkan/shaders/vk_qwen_router_select_parallel.comp`: 512→10, redução
  hierárquica por subgroup em Wave32 e seleção determinística sem readback.
- `tests/test_qwen_vk_microbench.c` + `Makefile`: harness Qwen sintético.
- Sem mudança de ABI, sem flag permanente; diagnóstico puro via env.

Execução mínima para capturar baseline antes de qualquer otimização:

```sh
# 1 token decode baseline
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TIME_SUBMIT=1 \
  timeout 120 ./ds4 --vulkan -m /path/to/Qwen*.gguf --raw "Hello" -n 1 -c 32 2> baseline.log
grep -E "qwen profile|vk ts histogram|vk stats|roofline|submit cost" baseline.log
```

Manter `baseline.log` versionado em `docs/measurements/` com SHA do binário para comparar pós-otimização.

## Estado final da campanha (02/09/2026)

O profiler agora fecha o ciclo de atribuição: o QSA aparece em
`qsa_proj`, `qsa_indexer`, `qsa_select`, `qsa_attention` e `qsa_out`, e as
projeções independentes têm controle explícito por
`DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER=0`. No binário final, o decode registrou
`2254 dispatches / 1882 barriers`, GPU em torno de 94 ms steady-state e
`10,65 tok/s` no smoke real `Hello`, sem `DEVICE_LOST`/GPUVM.

O A/B Q4 output tiled foi mantido apenas para reprodução: o head completo
ficou em `35,842 ms` no p50 N=8, enquanto os tiles testados ficaram em
`107,994` e `236,138 ms`. Como o executor real calcula logits apenas da
última posição, o batch não fornece o reuso necessário. O argmax fundido
também permanece opt-in: o gate sintético passou, mas a saída autoregressiva
real divergiu da referência. WMMA/cooperative matrix não foi habilitado sem
um prefill batched que demonstre reutilização de pesos.

Assim, o profiler, microbench Qwen, kernels rows4/dot4, fusões MoE, QSA
subdividido e o ledger de barreiras estão concluídos no escopo de um nó. TP-EP
Qwen fica fora do gate local por exigir uma implementação de ownership/exchange
distribuído e um segundo nó para validação.
## Atualização 2026-09-02 — output head Q4_K/argmax

O executor agora tem um caminho opt-in para `output.weight` Q4_K: a
ativação final é quantizada para Q8_K, o shader Wave32 processa 32 linhas por
tile, reduz o vencedor dentro da própria wave e grava o índice greedy sem
materializar logits F32.
`DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1` ativa o A/B novo; a ausência da flag, `=0` e
pedidos explícitos de logits também mantêm a cadeia anterior ou recalculam o
vetor apenas sob demanda após um greedy fundido. A paridade sintética passou,
mas a geração real divergiu (`’t` contra `the` em 8 tokens); o default foi
revertido até a causa ser isolada. O perfil e os estados da sessão ficam
registrados no audit
`docs/audits/AUDIT-2026-09-02-qwen-moe-fused.md`.

## Atualização 2026-09-02 — P1.1 packed-dot IQ2 fused + P2.1 GDN norm-once (antes de GPU)

> **Shaders:** `vk_qwen_moe_fused_gate_up_iq2_xs.comp` (4× `OpSDot`, `DotProductInput4x8BitPacked`, `spirv-dis` verificado), `vk_gdn_recurrence_decode/prefill.comp` (norm Q/K 1×/qk_head via 32 lanes cooperando). `gen_spv.sh` + `make -j2 vulkan` sem erro.
>
> **Gates:** `DS4_VK_QWEN_MOE_BATCH_ONLY=1` 15480/0, `GDN_ONLY` 16/0, `GDN_PREFILL_ONLY` 44/0, sem `DEVICE_LOST` (16,8 C, BTRFS 103).
>
> **Medida A/B decode `Hello --raw -c 32 -n 4` `DS4_DESKTOP_FRIENDLY=0`:** MoE fused **47,30 ms**/624 disp (regressão 38,00→47,30) vs separado **38,00 ms**/768 disp; por isso fused decode quarentenado em `DS4_QWEN_EXPERIMENTAL_MOE_FUSED_*` (default off para N=1; batch permanece default para prefill). GDN norm-once: recurrence 7,21→7,06 ms, GDN 30,88→30,74 ms, geração `11,34→11,78 t/s` (+3,9%). ENSO ` -c 32768 -n 48` `DS4_DESKTOP_FRIENDLY=0`: `prefill 12,02 t/s` `generation 10,08 t/s` (baseline segunda onda 10,71/10,16) com saída PT coerente.
>
> **Decisão:** GDN norm-once promovido (ganho seguro); fused N=1 fica experimental até retunar por shape (meta MoE ≤25 ms→≤22 ms). Próximo: P2.2 LDS 128×32 + álgebra, P0 `enum`+contadores+`selected_path_id` (ver `plan_qwen.md` §142.12).
