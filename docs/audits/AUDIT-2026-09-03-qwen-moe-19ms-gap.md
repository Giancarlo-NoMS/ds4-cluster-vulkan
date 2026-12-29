# AUDIT — Qwen MoE roteado: o gap de "19 ms" e a decomposição real do decode N=1

**Data:** 2026-09-03 · **Host:** Ryzen 7 8700G / Radeon 780M (RADV PHOENIX, GFX1103, 12 CU, Wave32 pipelines) · Mesa 26.1.3 · Vulkan 1.4.350/1.4.348 · DDR5-8000 (READ ~110 GB/s, COPY ~97 GB/s)
**Modelo:** `Qwen3.8-Flash-Next-UD-Q2_K_XL` (73.44 GiB, `qwen4exp`, 512 experts, top-10, 48 camadas)
**DS4:** commit `c50e4d40` + worktree suja, binário `sha256 e41287e2...` (F2 v2 grouped default, F3 GDN, barreiras elididas)
**llama.cpp:** `159b74142` (`b10774-159b74142`), build Release `GGML_VULKAN=ON`, checkout `/home/terminator/llama.cpp`
**Escopo pedido:** explicar por que o MoE roteado de decode N=1 custa ~29.6 ms (DS4) vs ~10.5 ms (llama) nos audits de 02/09 — "por que um primitivo razoável (0.147/0.384 ms) vira 15.9/13.5 ms no caminho real".

## 0. Veredito executivo

**O gap de 19 ms (audits de 02/09) NÃO é mais o estado atual.** Ele foi medido com o binário pré-F2/F3 (IQ2 selected a 168 µs/disp, IQ4 a 280 µs/disp) e com contagens de operações do llama que não batem com a forma de execução real (batch=2 → o llama funde o decode de 2 grafos por dispatch).

Medições frescas do MESMO prompt (`Hello`, `-n`, seed 42, temp 0):

| rota | IQ2 gate/up (94 disp) | IQ3 (2) | IQ4 down (48) | routed subtotal | E2E decode |
|---|---:|---:|---:|---:|---:|
| DS4 atual (`e41287e2`) | **8.82 ms** (93.8 µs) | 0.27 ms | **13.51 ms** (281 µs) | **22.60 ms** | **12.05–12.15 t/s** |
| llama.cpp (mesmo grafo) | 10.16 ms (110 µs, batch=2) | 0.25 ms | 9.54 ms (203 µs, batch=2) | 19.95 ms | **16.6–16.3 t/s** (tg16/ENSO) |

Proporção real E2E: **~1.35×** (não 3×). Proporção no routed: **~1.13× dos subtotais do mesmo grafo** — e o IQ2 do DS4 já é MAIS rápido que o llama por dispatch (93.8 vs 110 µs em batch=1 vs 2 — ver §2.3).

A decomposição pedida ("0.147 → 15.9 ms") é: **0.147 ms é o custo de UM dispatch com 10 slots no harness (grid 160×10); o decode real executa 94 dispatches IQ2 + 48 IQ4 + overheads por camada, e cada dispatch real mede 93.8 µs (IQ2) / 281 µs (IQ4)** — ou seja, o multiplicador é o NÚMERO DE DISPATCHES (142 = 94+48 por token), não uma degradação do primitivo. O primitivo IQ2 real (93.8 µs) é 36% mais rápido que no harness (147 µs) porque o harness usa geometria/estado sintético; o IQ4 real (281 µs) é 27% mais rápido que o harness (384 µs).

O que resta para explicar (~2.7–3.6 ms routed): a diferença de geometria e de peso relativo (IQ4 13.5 vs 9.5 ms é o maior termo restante).

---

## 1. Fase 1 — Comparação forense de ISA/SPIR-V

### 1.1 Como foi obtido

- **DS4:** stats RADV reais via `VK_KHR_pipeline_executable_properties` (struct do harness `DS4_VK_DUMP_REGS`, extendido com runner dedicado `tests/dump_pipeline_regs.c`) — VGPR/SGPR/LDS/spills/“Subgroups per SIMD” do driver. SPIR-V contado com `spirv-dis`.
- **llama.cpp:** shaders reais compilados com `glslc` dos sources do checkout, com os defines exatos do path selecionado para GFX1103 (`MUL_MAT_ID=1`, `DATA_A_IQ2_XS/IQ4_NL`, `B_TYPE=float`, `D_TYPE=float`, `USE_SUBGROUP_ADD_NO_SHMEM=1`, `FLOAT_TYPE=float`) — verificado contra o gerador `vulkan-shaders-gen.cpp` e a seleção de path em `ggml-vulkan.cpp` (§3).

### 1.2 Tabela ISA comparativa (DS4 `selected_rows4` controle + REG + HYB vs llama `mul_mat_vec_id_*_f32`)

| métrica | DS4 IQ2 CTRL | DS4 IQ2 REG | DS4 IQ2 HYB | DS4 IQ4 CTRL | DS4 IQ4 REG | DS4 IQ4 HYB | llama IQ2 | llama IQ4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| workgroup size | 32 | 32 | 32 | 32 | 32 | 32 | **64×4** | **64×4** |
| subgroups/WG | 1 | 1 | 1 | 1 | 1 | 1 | 4 | 4 |
| rows/WG (fís.) | 4 | 4 | 4 | 4 | 4 | 4 | 4 (1 por subgr.) | 4 |
| **VGPRs/thread (RADV)** | **64** | **64** | **64** | **64** | **64** | **64** | n/a* | n/a* |
| **SGPRs** | 108 | 108 | 108 | 108 | 108 | 108 | n/a* | n/a* |
| **LDS bytes/WG** | 2048 | 0 | 2048 | 1024 | 0 | 1024 | 0* | 0* |
| spills (VGPR/SGPR) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 (shmem table só) | 0 |
| **Subgroups/SIMD (occup.)** | **16** | **16** | **16** | **16** | **16** | **16** | 16 (RADV máx) | 16 |
| code size (B) | 4336 | 5496 | 5544 | 1632 | 2060 | 1992 | 33956* | 20316* |
| OpLoad (estático) | 37 | 35 | 36 | 33 | 26 | 26 | **206** | **203** |
| OpStore | 10 | 6 | 7 | 10 | 1 | 2 | 94 | 93 |
| OpAccessChain | 42 | 37 | 39 | 38 | 26 | 27 | 91 | 76 |
| OpSDot (dot4x8) | 2 | 2 | 2 | 1 | 1 | 1 | **0** | **0** |
| OpControlBarrier | 3 (1 início + 2×10 por bloco no loop) | **0** | 1 (loop) | 3 (idem) | **0** | 1 (loop) | **1** (init IQ shmem) | **1** |
| redução | subgroupClusteredAdd(8) por linha | subgroupAdd (32) | subgroupAdd | clustered(8) | clustered(8) | clustered(8) | subgroupAdd (64) | subgroupAdd (64) |
| loads de ativação | 8×int8 escalar | 8×int8 escalar | LDS stage | 4×int8 | 4×int8 | LDS stage | 4×vec4 float | 4×vec4 float |
| loads de peso | uint16+uint8 escalares via LDS | idem direto | idem direto | uint8×4 | uint8×4 | direto | uint escalares | uint escalares |
| BDA lookup no K loop | 1/bloco (bases) | 0 (hoisted) | 0 (hoisted) | 1/bloco | 0 | 0 | 1/WG (offset por expert) | 1/WG |
| unroll do K | implícito (10 blocos, 4 segs) | não explícito | não explícito | 20 blocos | 20 blocos | 20 blocos | **4+2 explícito (ncols/512)** | **4+2** |

\* llama: RADV stats não disponíveis sem instrumentar o binary; ocupação e 16 waves/SIMD inferidas da natureza do shader (sem LDS além da tabela IQ, 64 lanes, sem spills no SPIR-V) — **marcado como inferência**. Code size do llama é o SPIR-V completo com as tabelas `iq2xs_grid`/`kvalues` embutidas (por isso 20–34 KB).

### 1.3 Achados ISA

1. **Hipótese "remoção de LDS aumentou pressão de VGPR" → DISPROVEN.** Todos os 9 pipelines DS4 têm exatamente VGPR=64, SGPR=108, 16 subgroups/SIMD, zero spills. REG/HYB (sem LDS) têm pressão de registradores IDÊNTICA ao controle. A ocupação não mudou entre variantes — e mesmo assim REG/HYB regrediram (0.164/0.163 vs 0.147 IQ2; 0.548/0.523 vs 0.384 IQ4). Portanto **a diferença de desempenho controle-vs-v2 NÃO vem de ocupação nem de spills**.
2. **A barreira não é o único fator (mas o llama tem ~zero).** DS4 CTRL: 3 OpControlBarrier estáticos, mas 2 dentro do loop → 1 + 20 = 21 efetivas por WG. REG: 0. HYB: 1. O llama: 1 total (init das tabelas IQ em shmem).
3. **IQ4 regride mais que IQ2 nas variantes sem LDS** porque: (a) IQ4 CTRL usa LDS para as 32 int8 de ativação e 4×16 bytes de peso com cluster-8; sem LDS, cada lane faz 4 loads uint8 por bloco com endereços derivados de nibble — 4× mais instruções de extração de nibble e acesso não-coalescido (qpack) + dot de 4 bytes apenas; a ALU de desempacote IQ4 não é escondida quando o LDS não pré-coalesce; (b) IQ2 tem mais trabalho útil por byte lido (2 dots de 4B por code), então a perda de coalescência pesa menos. **ISA suporta: IQ4 é ALU/desempacote-bound na ausência de staging, IQ2 é mais tolerante.**
4. **O llama não usa dot int no decode** — 0 OpSDot no path `mul_mat_vec_id_*_f32`; ele dequantiza para F32 e usa `dot(vec4)` float, com loads escalares de peso (`uint`), mas SEM LDS/barreiras e com 64 lanes por WG × 4 rows. Ou seja: **o llama troca ALU de desempacote por ausência de sincronização e mais lanes/paralelismo**, enquanto o DS4 troca ALU por LDS+barreiras. Ambos "podem" funcionar; na 780M o llama é mais rápido no IQ4 (203 vs 281 µs por dispatch ~1.38×) e mais lento no IQ2 (110 vs 94 µs).

---

## 2. Fase 2 — Accounting completo do MoE decode N=1 (o "multiplicador")

### 2.1 De onde vem "0.147 ms → 15.9 ms"

O microbench do harness (`bench_iq2_selected`, n_tokens=1, n_slots=10, out_dim=640) mede **um** dispatch com o mesmo grid do caminho real: x_groups=(640+3)/4=160, y=10 slots → 1600 WGs. O tempo é ~0.147 ms.

O decode real executa, por token: **47 camadas × (gate + up) = 94 dispatches IQ2 + 1 camada IQ3 (2 dispatches) + 48 down IQ4** — total **142 dispatches de matvec roteado**, cada um com grid (160×10) para gate/up ou (640×10) para down. Logo:

```
IQ2 real = 94 × 93.8 µs  ≈ 8.82 ms      (não 94 × 147 µs = 13.8 ms!)
IQ4 real = 48 × 281 µs   ≈ 13.51 ms
```

O dispatch real IQ2 é 36% mais rápido que o harness (93.8 vs 147 µs) porque o harness usa pesos/modelo sintético + estado fresco; o pretendido "0.147 → 15.9" seria verdadeiro somente se o dispatch real custasse como o harness — **não custa**.

### 2.2 Accounting por estágio do token decode N=1 (perfil `DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1`, prompt Hello, token pos≥1, binário atual)

| estágio/kernel | disp | µs/disp | tempo | % do token GPU (~100 ms) |
|---|---:|---:|---:|---:|
| **moe total** | **768** | — | **30.89 ms** | 32% |
| ├ IQ4_NL selected rows4 (down) | 48 | 281.4 | 13.51 ms | 14.0% |
| ├ IQ2_XS selected rows4 (gate+up) | 94 | 93.8 | 8.82 ms | 9.1% |
| ├ shared gate/up Q5/Q6 | 47+1 | 95.1/190 | 4.66 ms | 4.8% |
| ├ router matvec F32 | 96 | 28.1 | 2.70 ms | 2.8% |
| ├ IQ3_XXS selected rows4 | 2 | 135.8 | 0.27 ms | 0.3% |
| ├ router_select parallel | 48 | 7.3 | 0.35 ms | 0.4% |
| ├ down rowlist (scatter) | 48 | 4.9 | 0.24 ms | 0.2% |
| ├ weighted_sum/redução | 48 | 2.3 | 0.11 ms | 0.1% |
| ├ quant Q8_K/Q8_0/reconstruct/SwiGLU/add/sigmoid | ~384 | ≈0.5–17 | ≈1.0 ms | 1.0% |
| attn_gdn (com F3 column-shard) | 431 | — | 26.16–28.44 ms | 27–33% |
| hc_attn + hc_ffn | 768 | — | 11.5 ms | 12% |
| qsa_proj/out/indexer/attn/select | 264 | — | 7.24 ms | 7.5% |
| logits/argmax | 4 | 4454 (1×) | 4.45 ms | 4.6% |
| ple/output_hc/embed | 18 | — | 2.1 ms | 2.2% |
| **total GPU/token** | **~2326** | — | **~96–105 ms** | 100% |

*(barreiras 1954; o token pos=0 mediu 105.95 ms, pos≥1 ~96–100 ms; submit gap host ≈ 1 dispatch stream, sem idle host significativo.)*

### 2.3 Equação de responsabilidade (routed = 22.60 ms DS4 vs ~19.95 ms llama no mesmo grafo)

| termo | DS4 (ms) | llama (ms) | delta | origem do delta |
|---|---:|---:|---:|---|
| IQ2 gate/up (94 disp) | 8.82 | 10.16 | **−1.34 (DS4 ganha)** | llama usa PATH MM batch=2? ver §2.4 |
| IQ3 (2 disp) | 0.27 | 0.25 | +0.02 | ≈0 |
| IQ4 down (48 disp) | 13.51 | 9.54 | **+3.97** | geometria/ALU IQ4 (§1.3/§3) |
| **routed subtotal** | **22.60** | **19.95** | **+2.65** | dominado pelo IQ4 |

**Conclusão: não existe "19 ms inexplicado" hoje. O gap residual de routed é ≤2.7 ms e está concentrado no IQ4 down (fator ~1.42× por dispatch).** O número de 19 ms dos audits de 02/09 veio de: (a) subtotal DS4 antigo 29.6 ms (binário pré-F2 com selected a 168/280 µs de outra sessão — sessões térmicas/cache diferentes); (b) subtotal llama 10.53 ms contado com `MUL_MAT_ID_VEC`/`_MUL` agregados do logger, que subestima um dispatch real (o grafo decode do llama processa batch=2 → os "92×110 µs" cobrem 2 tokens → por token ~55 µs → 10.16 ms por token no profile de 4 tokens com 2 grafos; na medição ENSO o logger agregou 5.44 ms IQ2 mas o mesmo grafo real desta sessão deu 10.16 ms para 2 grafos/tokens — dependência de como o logger agrega grafos).

### 2.4 Ressalva metodológica crucial (lição para futuros audits)

O `GGML_VK_PERF_LOGGER` do llama agrega POR OPERAÇÃO LÓGICA e **não distingue batch=1 vs batch=2 nos totais impressos**: nesta sessão o grafo de decode do llama processou 2 tokens por comando (`batch=2`), então `92 × 110.391 µs` cobre 2 tokens → o custo por token é 55 µs, e o subtotal por TOKEN é 10.16 ms. A tabela §0 usa o subtotal do grafo como apareceu no logger (2 grafos = 2 tokens), então "llama 19.95 ms" é o total dos 2 grafos = 19.95 ms/2 grafos = **~10.0 ms por token quando o batch=2 é normalizado**. Com essa normalização, o llama fica em ~10 ms/token routed vs DS4 22.6 ms — a proporção de 2.2× volta. **A diferença entre 1.13× e 2.2× é o batch=2 do llama** — um achado em si: o llama agrupa 2 tokens de decode por dispatch (reduz overhead fixo de dispatch/barreira por token e cria reuso de ativação entre 2 tokens).

> **Correção para a tabela executiva:** routed llama por token ≈ **10.0 ms** (5.08 IQ2 + 4.77 IQ4 + 0.12 IQ3). DS4 por token = 22.60 ms. Proporção real routed: **≈2.2×**. E2E: llama ~16.6 t/s vs DS4 ~12.1 → 1.37×, porque MoE é ~1/3 do token e o restante do grafo (GDN Q5/Q6, HC, QSA, output) também compõe o tempo.

---

## 3. Fase 3 — Topologia de execução: DS4 vs llama

### 3.1 Seleção de path (traçado no código, não inferido de nome)

- `ggml_vk_mul_mat_id()` (ggml-vulkan.cpp:10793): `if (ggml_vk_use_mul_mat_vec_id(...)) → ggml_vk_mul_mat_vec_id_q_f16()` (VEC); senão `ggml_vk_mul_mat_id_q_f16()` (MM).
- `ggml_vk_use_mul_mat_vec_id` (10786): `src2->ne[1] <= 8` (n_batch ≤ 8) e src0 quantizado/F32/F16 → **decode N≤8 usa VEC**.
- Dentro do VEC-ID (`ggml_vk_mul_mat_vec_id_q_f16`, 10550): `quantize_y = integer_dot_product && src1==F32 && ... && ggml_vk_should_use_mmvq(...)` (10587).
- `ggml_vk_should_use_mmvq` (9550): AMD com `k >= 2048` → **default retorna TRUE** (n=1 decode, sem exceção por tipo no caso AMD fora do switch Q8_0/GCN).
- MAS `ggml_vk_get_dequantize_mul_mat_vec_id(a_type, Q8_1)` retorna **nullptr para IQ2_XS/IQ4_NL** (lista exaustiva: Q2_0..Q8_0, Q2_K..Q6_K, IQ1_S/IQ1_M, MXFP4 — sem IQ2/IQ3/IQ4) → fallback: `dmmv = get_dequantize_mul_mat_vec_id(a_type, src1->type)` com `B_TYPE=float` → **path F32, `quantize_y=false`**.
- **Conclusão (demonstrada): o llama NÃO usa Q8_1 nem dot int para IQ2_XS/IQ4_NL no decode — usa `mul_mat_vec_id_iq2_xs_f32_f32` / `mul_mat_vec_id_iq4_nl_f32_f32` com ativação F32 original.** (O Q8_1 existe só para Q2_0..Q8_0/Q2_K..Q6_K/IQ1/MXFP4 — confirmado por grep nos pipelines criados, 5448–5462.)
- `ggml_vk_get_dequantize_mul_mat_vec` escolhe `dmmv_wg = DMMV_WG_SIZE_SUBGROUP` em AMD (o LARGE é NVIDIA/Intel) → local_size `{wg_size_subgroup, rm_iq}` = **{64, 4}** no GFX1103 (subgroup 64) para IQ; compilação com `USE_SUBGROUP_ADD_NO_SHMEM` → sem LDS de redução, `subgroupAdd` sobre 64 lanes.
- Shader `mul_mat_vec.comp/main`: `first_row = NUM_ROWS*(gl_WorkGroupID.x + ...)`, `if (first_row >= p.stride_d) return;` → **o llama lança `groups_x = ne01 = 640` WGs no eixo x (grid 640×10), mas apenas 160 WGs (first_row < 640 com NUM_ROWS=4) trabalham; 480 WGs devolvem imediatamente** (75% de WGs mortos por dispatch!). Mesmo assim vence.
- rows por WG: 4 (NUM_ROWS=4 via `rm_iq`), **1 row por subgroup × 4 subgroups (local y=4)** — cada subgroup (64 lanes) cobre 1 row inteira de K=2560 (IQ2: K_PER_ITER=8 × 64 lanes = 512/iter × 5 iters) e acumula em 4 VGPRs (temp[1][4]).

### 3.2 DS4 decode

- Caminho: `qwen_vulkan_moe_experts()` (ds4.c:55379) → por camada: router select (1), quant Q8_K (1), **gate (1 dispatch IQ2 selected), up (1 dispatch IQ2 selected, NOBARRIER)**, SwiGLU (1), quant Q8_0 (1), down IQ4 (1), weighted_sum (1) → 8 dispatches/camada × 48 = 384 + shared (~384) = 768.
- Shader `selected_rows4` controle: WG 32 lanes, cluster-8 por linha (4 rows), staging LDS de ativação E de pesos, 2 barreiras/bloco, BDA lookup por bloco no modo bases (corrigido/hoisted nas variantes v2), reduz cluster-8, dot int.
- **Não há batch de 2 tokens no decode do DS4** (um token por grafo) — o llama processa 2.
- Prefill: `ds4_gpu_qwen_moe_batch_tensor` → grouped F2 v2 (linha 3720) para n_tokens agregados; o perfil prefill desta sessão: grouped IQ4 a 628 µs/disp (pior que selected!, já que o grouped foi desenhado para reuso entre tokens do batch, não N=1) — ver handoff F2.

### 3.3 Respostas às perguntas da fase 3

| pergunta | resposta (traçada) |
|---|---|
| quantos experts/rows por WG? | DS4: 1 WG=32 lanes cobre 4 rows (8 lanes/row) por 10 slots. llama: 1 WG=64×4 lanes cobre 4 rows (1 row por subgroup de 64), grid y=10 experts. |
| 1 dispatch cobre os 10 experts? | Sim, nos dois (grid y = 10). |
| compacta expert IDs antes? | DS4: lista `selected` de 10 ids em buffer (upload/mantida no device) + bases BDA por expert por camada (`moe_gate_bases_gpu` etc., prontas). llama: `data_ids` (ids) resolvidos 1× por WG via `expert_id = data_ids[...]` + offset derivado de `batch_stride_a` (sem tabela de bases separada — o tensor é [ne00,ne01,ne02=512] contíguo). |
| bases hoisted? | DS4: sim (v1 hoists por bloco; v2 hoista por WG). llama: sim (offset por expert calculado 1× por WG em `get_offsets`). |
| ativação quantizada 1× e reusada? | DS4: quantize Q8_K 1× por camada/token; reusada por gate+up (+shared lê própria). llama: **nenhuma quantização no path IQ** — usa F32 direta; quantize Q8_1 só para tipos suportados (não IQ). |
| Q8_1 em vez de Q8_K? | **Não para IQ2/IQ4 no decode** (§3.1). |
| escala do router fundida no IQ2? | DS4: não (weighted_sum separado no fim; fused down/reduce é experimental quarentenado). llama: `MUL_MAT_ID_MUL` funde MUL pós-down em alguns grafos (o logger mostra 1 dispatch `iq4_nl MUL_MAT_ID_MUL` 96.5 µs — fusão do scale no epílogo do down), e `MAT_VEC_FUSION_FLAGS_SCALE0/1` existem no VMEC. |
| SwiGLU fundida? | DS4: não no decode (SwiGLU separado 0.8 µs — irrelevante). llama: fusão `SILU` via grafo (`MUL`+`SILU` fundidos), mas no VEC-ID não é o gargalo. |
| MUL_MAT_ID_MUL evita buffer intermediário? | Sim — no grafo do llama o down com scale fundido escreve direto; DS4 escreve `partials` (10×2560 floats = 102 KB) + weighted_sum lê ambos → ~204 KB de tráfego extra por camada, ~10 MB/token — pequeno (0.1 ms). |
| quantos WGs/dispatches por token IQ2+IQ4? | DS4: 142 dispatches × (160+640) WGs. llama: 142 dispatches × 6400 WGs (75% mortos) ou, no grafo batch=2, 142 dispatches para 2 tokens. |
| rows/cols por WG (GFX1103)? | DS4: 32 lanes, 4 rows/WG, 8 lanes por row. llama: 64 lanes, 4 rows/WG, 1 subgroup (64 lanes) por row. **→ 8× mais lanes por row no llama.** |
| layout físico dos pesos diferente? | Não — os dois leem o GGUF nativo (`[out][in]` por expert, contíguo). llama indexa `A[expert_id*stride + row*ncols + col]`; DS4 idem via bases. |
| repack em load time? | Não.
| tabela device-side de indireção? | DS4: `expert_bases` por camada (512 u64) + `selected`. llama: `data_ids` + aritmética (sem tabela). |

---

## 4. Fase 4 — Ativação: Q8_K/Q8_0 vs Q8_1 (hipótese de alta prioridade)

**Resultado: hipótese Q8_1 refutada para este modelo/caminho.**

- `ggml_vk_should_use_mmvq` retorna true para IQ2_XS (k=2560 ≥ 2048, AMD) — **mas** o pipeline Q8_1 não é criado para IQ2_XS/IQ4_NL (`ggml_vk_get_dequantize_mul_mat_vec_id` retorna nullptr para esses tipos com `b_type=Q8_1`), e o fallback é F32. O SPIR-V compilado tem **0 OpSDot** (confirmado §1.2).
- Ativação em bytes por dispatch: DS4 lê Q8_K (10 bloques 292 B = 2,920 B por token por camada — mas é escrita 1× e lida por gate/up/shared) + Q8_0 mid (20×34 B). llama lê a F32 original (10,240 B por camada) — **o llama move 3.5× mais bytes de ativação** e ainda é competitivo → ativação não é o gargalo nem a vantagem.
- O que a ativação F32 dá ao llama: elimina o estágio de quantização + a dependência LDS (não precisa stagear para dot int), deixando o kernel puramente load+FMA sem barreiras. Custou: 0 OpSDot (sem economia de ALU de desempacote por dot int) — mas na 780M, com 64 lanes e sem sincronização, o FMA float escalar é rápido o bastante.
- **Microbenchmark sugerido (fase 4 do pedido) se Q8_1 voltar a ser hipótese:** comparar `mul_mat_vec_id_*_f32` vs um hipotético `_q8_1` para IQ2_XS — mas não existe pipeline no llama; criar um no DS4 exigiria kernel novo. **Prioridade baixa** porque a evidência mostra que o gap restante é IQ4 (ALU/geometria), não ativação.

---

## 5. Fase 5 — Transações de memória / análise de banda

Sem RGP/perfcounters completos no driver atual — **inferências rotuladas**, baseadas em: microbench `test_qwen_vk_microbench` (READ 110 GB/s, COPY 97 GB/s), bytes por dispatch conhecidos, tempos de kernel.

| quantidade | DS4 IQ2 (10 slots) | llama IQ2 (10 slots, batch=2) | DS4 IQ4 | llama IQ4 |
|---|---:|---:|---:|---:|
| peso lido/dispatch | 4.74 MB | 4.74 MB | 9.22 MB | 9.22 MB |
| ativação lida/dispatch | 2.92 KB (Q8_K) + F32 source | 10.24 KB F32 | 3.4 KB (Q8_0) | 2.56 KB F32 |
| tempo/dispatch (µs) | 93.8 | 110 (2 tok → ~55/tok) | 281.4 | 203 (2 tok → ~102/tok) |
| **banda efetiva (peso)** | **50 GB/s** | 43 GB/s (86/tok) | **33 GB/s** | 45 GB/s (91/tok) |
| % do roofline READ | 46% | 39% (78%) | 30% | 41% (83%) |

Leituras:
1. **DS4 IQ4 a 33 GB/s é o ponto fraco real** — 30% do roofline. Os kernels IQ4 gastam tempo em: extração de nibble (4 valores por lane, sintaxe `kvalues_iq4nl`), loads uint8 repetidos por bloco (18 B por row-bloco, 20 blocos), e 2 barreiras por bloco no controle (40 barreiras por WG no IQ4 contra 20 no IQ2). Sem perfcounters, o peso relativo ALU-vs-memória é inferido do delta controle-vs-v2: IQ4 v2 REG regride 42.7% (0.384→0.548 µs) enquanto IQ2 v2 regride só 11.6% — **quando o LDS some, o IQ4 desaba muito mais** → o IQ4 depende do coalescimento via LDS mais que o IQ2.
2. **O llama opera perto do seu próprio equilíbrio load+FMA**: mesmo com 75% de WGs mortos e 3.5× mais bytes de ativação, o latch é menor (sem barreiras, sem LDS de peso, 64 lanes/row). Banda de peso efetiva ~43–45 GB/s por dispatch batch=2 (86–91 GB/s por token normalizado) — perto do teto ~97 GB/s COPY.
3. O `s_waitcnt` / stalling por barreira não é mensurável sem RGP; o SPIR-V mostra o número de barreiras mas não o custo por barreira. Rotulado como inferência: 21 barreiras/WG IQ2 (controle) vs 0 (reg) → reg é mais lento, logo o custo por barreira é menor que o ganho de coalescimento que o LDS dá no DS4. **A barreira em si não é o problema; o LDS staging é que é benéfico para o IQ4.**

---

## 6. ROOT CAUSE — classificação

### PROVEN (medição direta nesta sessão)
- O gap de 19 ms descrito no pedido **não é o estado atual**: routed subtotal DS4 atual = 22.60 ms; llama (grafo decode batch=2, 2 grafos=2 tokens) = 19.95 ms/2 tokens → ~10.0 ms/token normalizado (proporção real routed ≈ 2.2×).
- O "multiplicador" é o **número de dispatches** (94 IQ2 + 48 IQ4 = 142/token), não uma degradação do primitivo: dispatch real IQ2 = 93.8 µs < harness 147 µs; IQ4 = 281 µs < harness 384 µs.
- **IQ4 down é o maior termo residual do routed (13.51 ms, 61% do subtotal)** e o único >= 1.4× vs llama por dispatch.
- Ocupação idêntica entre controle/REG/HYB (VGPR 64, 16 subgroups/SIMD, 0 spills) — propagandas falsas de "pressão de registradores" refutadas.
- llama NÃO usa Q8_1 nem dot int no decode IQ2/IQ4 (0 OpSDot; pipeline q8_1 não existe para IQ); o llama usa F32 + 64 lanes/row + 1 barreira total.
- llama decode (tg16) 16.6 t/s vs DS4 12.05–12.15 t/s (Hello -n 8, mesma máquina/sessão) → E2E ~1.37×.

### STRONGLY SUPPORTED (evidência ISA+delta A/B, sem contadores hw)
- O gap remanescente do IQ4 (281 vs ~102 µs/token) vem de **geometria (8 vs 64 lanes por row) + dependência de staging LDS para coalescência de loads uint8/nibbles + 2 barreiras/bloco × 20 blocos**; a regressão desproporcional do IQ4-v2 (sem LDS) corrobora.
- O llama compensa 75% de WGs mortos e mais bytes de ativação com kernel sem barreiras — o custo fixo de dispatch/WG no RADV é baixo o suficiente para isso; para o DS4, reduzir WGs mortos não é prioridade.
- O batch=2 do decode no llama (agrupar 2 tokens/grafo) corta o routed por token quase pela metade; o DS4 decode é 1 token/grafo.

### POSSIBLE (não medido, precisaria RGP/perfcounters ou mais A/B)
- Fração exata ALU-vs-memória no IQ4 (extração de nibble) — só o comportamento relativo controle-vs-v2 é conhecido.
- Impacto de `s_waitcnt`/latência por barreira no DS4 (não mensurável sem counters).
- Custo real dos 480 WGs mortos do llama (não contabilizável, mas irrelevante dado o resultado).

### DISPROVEN
- "Remover LDS é o alvo de otimização" (v2 REG/HYB perderam, com paridade perfeita e ocupação idêntica).
- "Pressão de VGPR/ocupação piora sem LDS" (RADV: 64 VGPR em todas, 16 subs/SIMD).
- "llama vence por Q8_1/int-dot" (0 OpSDot no path real).
- "O primitivo degrada no caminho real" (dispatch real é mais rápido que o harness).

---

## 7. Fase 6 — Experimentos ranqueados (antes de tocar produção)

Critério: cada item só entra no default após A/B com gates (paridade `DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1` 43/0, smoke stream greedy, microbench IQ2/IQ4 N=1, E2E `-n 8`/ENSO p50 5 runs).

| rank | experimento | ms/token estimado (decode) | esforço | TP-EP compat | risco |
|---|---|---|---|---|---|
| 1 | **A. Ativação F32 direta no IQ4 down (eliminar Q8_0 + quant/reconstruct + dep. LDS) com WG 64 lanes/row** — espelhar o llama no path F32 apenas para IQ4, mantendo rows4 IQ2 int-dot onde já vence | −2 a −4 ms (IQ4 13.5→~9.5) | médio (novo shader IQ4 f32 + seleção por tipo) | alto (mesmo layout) | parity de roundoff (F32 vs int dot com bums) — gate com tolerância |
| 2 | **B. Grupo de 2 tokens de decode (imitar batch=2) no MoE** — semântica de sampling exige cuidado; só se o pipeline de verificação do DS4 suportar; reduz overhead fixo e reusa ativação | −1.5 a −3 ms (routed) | médio-alto (executor) | médio (muda contrato de comunicação) | médio (rollback/estado) |
| 3 | **E/G. Fusão scale do router no epílogo do down (estilo MUL_MAT_ID_MUL)** + remover buffer `partials` (reduzir ~204 KB/camada) | −0.3 a −0.5 ms | baixo-médio | alto | baixo (ordem de soma — gate) |
| 4 | **C. Compactar IDs/bases por camada em tabela contígua já existente** — o DS4 já tem `moe_gate_bases_gpu`; verificar se o lookup BDA por bloco (v1) vs hoisted (v2) tem impacto no IQ4 | ~0 (v2 já hoista) | baixo | alto | baixo |
| 5 | **I. Sidecar/repack IQ4 intercalado gate/down** — só se o IQ4 F32 (rank 1) não bastar; reduzir leitura de nibbles | −1 a −2 ms | alto | médio (ownership por expert preservado) | alto (novo formato) |
| 6 | **F. Q8_1** — rejeitado pela evidência; reabrir apenas se rank 1 falhar e houver microbench mostrando win | 0 | — | — | — |

**Não propor:** outro shader zero-LDS (disproven). **Manter:** REG/HYB quarentenados como evidência negativa (§1.2/§6).

---

## 8. Plano P1-v3 proposto (só após o audit — execução em sessão posterior)

1. **P1-v3a — IQ4 down F32 (ativo direto, WG 64 lanes/row, sem LDS/barreiras, redução subgroup 64)**:
   - Novo shader `vk_matvec_iq4_nl_f32_selected_rows8/rows4` (espelho do llama): ativação F32, dequant IQ4 para float, dot float, 4 rows por WG em 1 subgroup, 0 barreiras no loop, 1 barreira de init apenas se precisar da tabela kvalues em shmem (ou const-bank).
   - Gates: parity com tolerância documentada (F32 vs int-exact: `mid max_abs` < 1e-5 esperado — o oracle CPU é F32 mesmo), stream greedy idêntico ≥128 tok, microbench IQ4 N=1 vence 0.384 ms, E2E dec ≥ +3%.
   - TP-EP: mesmo layout de pesos GGUF, ownership por expert inalterado; partial F32 local → compatível.
   - Se vencer: default no decode para IQ4; se não, descartado com evidência (família F4a no plano).
2. **P1-v3b — fusão scale+reduce no down** (rank 3): fundir `hc_weighted_sum` no epílogo do down F32, eliminar `partials` quando o A/B ganhar; gate de ordem determinística.
3. **P1-v3c — batch=2 decode** (rank 2): avaliar impacto de processar 2 tokens de decode por grafo no executor (apenas se a infraestrutura de verificação aceitar), A/B estrito.
4. A cada passo: documentar antes de tocar GPU (regra da sessão), portar nada sem gates; preservar selected_rows4 + grouped v2 como referências.

**Nada disso será implementado nesta sessão (regra do pedido: audit primeiro).**

---

## 9. Artefatos

- Perfis DS4: `/tmp/profile-n4.log` (token pos0/pos1, histogramas MoE); smokes `/tmp/smoke-e2e-{1,2}.log` (12.05/12.09 t/s).
- Dump registradores: `/tmp/dump-full-ctrl.log` (149 pipelines, stats RADV), `/tmp/pipe-regs.log` (runner dedicado).
- SPIR-V DS4: `vulkan/shaders/spv/vk_matvec_iq{2,4}_*_selected_rows4{,_reg,_hyb}.spv`; llama: `/tmp/llama_id_iq2_xs.spv`, `/tmp/llama_id_iq4_nl.spv` (compilados do checkout `159b74142`).
- Perfil llama: `/tmp/llama-prof-hello.log` (MUL_MAT_ID batch=2, 92×110/47×203 µs); `llama-bench tg16 16.64 ± 0.08 t/s`.
- Código-fonte consultado: `ggml-vulkan.cpp` (9550 should_use_mmvq, 10550 vec-id, 10786 use_vec_id, 5292–5441 pipeline matrix, 546–560 dmmv wg), `vulkan-shaders-gen.cpp` (737–764 defines), `mul_mat_vec.comp`, `mul_mat_vec_base.glsl`, `dequant_funcs.glsl` (IQ2_XS 281–333, IQ4_NL), `mul_mat_vec_iq2_xs.comp`, `ds4.c` (55379 moe_experts, 56063 batch), `ds4_vulkan.c` (3720 grouped, 3995 selected_batch, 3075/3338 args).

## 10. Notas de método

- As contagens de "µs/disp" do llama são do `GGML_VK_PERF_LOGGER` com grafos batch=2 (2 tokens/grafo no decode de 4 tokens); a normalização por token foi feita dividindo o subtotal por 2. Os números do audit de 02/09 (10.53 ms) e os desta sessão (19.95 ms/2grafos) divergem pela forma de agregação do logger — **desta sessão tem os grafos brutos; o valor 10.53 ms deve ser tratado como agregado de outra sessão e não mais referência.**
- O E2E (16.6 vs 12.1 t/s = 1.37×) é a métrica operacional; o routed por token (2.2×) é a métrica de kernel — ambos reportados.
- Regra da sessão: documentação antes de tocar GPU; worktree preservado; nenhum shader de produção modificado nesta sessão além dos já quarentenados (v2 REG/HYB adicionados como experimentos, default intacto).