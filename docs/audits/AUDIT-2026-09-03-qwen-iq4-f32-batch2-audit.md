# HANDOFF — Tarefa 2: IQ4_NL F32 64-lane experimental — RESULTADO: QUARENTENADO com bug não resolvido

> O SHA deste handoff foi atrelado à tarefa original — ver também
> `docs/audits/AUDIT-2026-09-03-qwen-moe-19ms-gap.md` (contexto).

## 1. LLAMA_BATCH2_MEANS — resultado definitivo (Tarefa 1)

Instrumentação direta do llama.cpp (env `LLAMA_DS4_TRACE=1`, checkout `159b74142`):
- `llama_context::decode()` público, `process_ubatch()` (tokens/pos/seq + walk do
  grafo com dims reais de MUL_MAT_ID), contador de dispatches Vulkan,
  `common_sampler_sample()`.

**Teste controlado:** 1 sequência, greedy temp 0, seed 42, `-p Hello -n 8`, sem
speculative/MTP, `-c 4096`.

**LLAMA_BATCH2_MEANS = "o `batch=` do `GGML_VK_PERF_LOGGER` é `dst.ne[2]*dst.ne[3]`
do MUL_MAT_ID — não é 2 tokens autoregressivos; no decode greedy 1-token o
ubatch tem `n_tokens=1`, `ids.ne=[10,1,1,1]`, `X.ne=[2560,1,1,1]` e o path é
`_VEC` (a condição é `ids->ne[1] <= 8`). O "batch=2" do log da sessão anterior
eram grafos com 2 tokens de prompt/prefill agrupados, não decode."**

Correção da referência llama por token (grafos 6–11, decode 1-token):
- IQ2_XS VEC: 94 × ~54.3 µs = ~5.10 ms/token
- IQ3_XXS: 2 × ~65 µs = 0.13 ms
- IQ4_NL (MUL_MAT_ID_MUL/VEC): 48 × ~98.4 µs = ~4.72 ms
- **routed subtotal ≈ 9.95 ms/token; 3956 dispatches Vulkan/grafo.**
- DS4 atual routed = 22.60 ms → gap real ≈ 2.27×; E2E 16.6 vs 12.1 t/s ≈ 1.37×.

## 2. Tarefa 2 — kernel experimental IQ4_NL F32 64-lane

Implementado:
- `vulkan/shaders/vk_matvec_iq4_nl_f32_selected_rows4.comp` (experimental,
  default OFF): 1 subgroup de 64 lanes por row, 4 rows/WG (local 64×4),
  F32 direct (sem Q8_0), sem LDS/barreiras no K loop, base hoisted
  (bases/stride), subgroupAdd(64), sem OpSDot.
- `ds4_vk_pipeline_get_native_subgroup()` (vulkan/vk_pipeline.c): pipeline com
  `requiredSubgroupSize=64` (Wave64). **Probe provou: `gl_SubgroupSize=64`,
  `gl_NumSubgroups=4`, lane IDs corretos.**
- Wrapper `ds4_gpu_matmul_iq4_nl_f32_selected_bases_tensor()` + env
  `DS4_QWEN_EXPERIMENTAL_IQ4_F32_DECODE=1` no decode.
- Microbench `bench_iq4_f32_selected` (forma exata do decode: 640→2560).
- Fix de miscompilação do wrapper: `gy_dispatch` hoisted + helper noinline
  (o compilador -O3 computou o grid do campo dst do args — ver §4).

## 3. Resultado — NÃO PROMOVIDO (quarentena com bug aberto)

| teste | resultado |
|---|---|
| SPIR-V (0 barreiras, 0 OpSDot, 1 subgroupAdd, LocalSize 64×4) | ✅ |
| Probe subgroup real no pipeline 64 | ✅ subgroupSize=64, numSubgroups=4 |
| ISA (RADV): VGPR 64, LDS 0, code 7028 B, 16 subs/SIMD, 0 spills | ✅ (igual ao CTRL) |
| Paridade determinística via dispatch DIRETO (prod_host2/pf6c/pf10-B) | ✅ -66560 vs -66560 (exato, d=1, all-nibbles=1) |
| **Paridade via WRAPPER do ds4.c (pf19/pf21/pf22/pf26)** | ❌ **metade do K (-33280)** |
| Microbench via wrapper | ❌ 0.470 ms (vs CTRL 0.328) — inválido p/ promoção |

**Quadro observado (100% reproduzível):**
- O MESMO shader, o MESMO pipeline, o MESMO PC byte-a-byte (hex diff: só o dst
  e o lixo de `bases`), o MESMO host: **dispatch direto = valor correto;
  dispatch via `ds4_gpu_matmul_iq4_nl_f32_selected_bases_tensor` = exatamente
  metade do K.**
- O grid do wrapper foi verificado correto (16,1,1) via disasm e via print
  interno; o push de 80 B é byte-idêntico ao do dispatch direto (exceção:
  `expert_bases` lixo não usado, `use_bases=0` em ambos).
- Diferenças testadas e ELIMINADAS: ordem de alocação dos tensores (BDA em
  0xc0000/0x140000/0x180000/0x1c0000 — todas metade via wrapper, todas certas
  via direto), cache de pipeline em disco, warm-up, `-O2` no wrapper, helper
  noinline, `static` copy do args, path_set, ordem dos dispatches.
- O valor "metade exata" (exatamente K/2) sugere que apenas metade dos 64
  lanes (ou metade do K por lane) contribui no caminho do wrapper — mas o
  mesmo kernel via dispatch direto soma as 64 lanes corretamente.

**Hipótese restante (NÃO provada):** interação entre o alocador de spans do
backend (`ds4_gpu_tensor_alloc` → BDA do slab) e a coerência/visibilidade do
L2/L1 na 780M quando o buffer é escrito pelo host e lido pelo shader no
primeiro dispatch de um pipeline Wave64 recém-criado. O dispatch direto nos
testes usou `ds4_vk_addr_of(contents(...))` — o MESMO caminho — portanto a
diferença é o CONTEXTO do wrapper (função em ds4_vulkan.c com validações e
static locals), não os endereços.

## 4. Bugs de integração encontrados e corrigidos durante o debug

1. **Miscompilação real do wrapper (-O3 -ffast-math):** o `x_groups` era
   calculado do campo `dst` do args (0x70(%rsp)) em vez de `(out_dim+3)/4` —
   grid ficava ~327680 no eixo X. Corrigido hoisting `gy_dispatch` +
   `__attribute__((noinline))` helper (o grid passou a estar correto no disasm,
   mas o problema de metade persistiu → é ORTOGONAL ao bug de metade).
2. **`per_lane = K/64` com K não múltiplo de 64** (ex.: K=64 → per_lane=1 e o
   fill `qb[j]` com `j < per_lane/2` = 0) — caso degenerado; K real do down é
   640 (per_lane=10) sem problema. Não é a causa do metade (K=128..640 todos
   metade).

## 5. Recomendação

**QUARENTENAR `vk_matvec_iq4_nl_f32_selected_rows4.*` e o wrapper F32 atrás de
`DS4_QWEN_EXPERIMENTAL_IQ4_F32_DECODE=1` (default OFF), com esta evidência.**
NÃO deletar o shader (serve como base para o próximo experimento). O caminho
promovido IQ4 (Q8_0/int-dot/LDS) permanece INTOCADO.

**Próximo experimento sugerido (se/quando retomado):** isolar a coerência com
um dispatch de leitura/escrita mínimo (D2H + H2D) nos endereços do slab antes
do kernel; ou despachar o F32 via um wrapper SIMPLES novo em ds4_vulkan.c sem
as validações/static (função mínima), para separar "contexto da função" de
"interação com o alocador". Evidência completa nos testes pf6c/pf10/pf19-26
(/tmp) e nos dumps de SPIR-V/ISA desta sessão.
