# Plan Prefill — Fusão Hybrid Query+Indexer (`vk_attn_query_and_indexer`)
>
> **STATUS 2026-08-2x: IMPLEMENTADO (P0–P3), paridade verde, A/B real executado.**
> Shaders `vk_matvec_q8_0_dual(.comp/_tiled.comp)` + API
> `ds4_gpu_matmul_q8_0_dual_tensor()` (kill switch `DS4_VK_DISABLE_Q_IQ_DUAL=1`)
> + wiring no grafo de PREFILL de `ds4.c`. Parity harness:
> **2172/2172 checks, 0 falhas** (dual bit-exato vs 2 matmuls separados no
> próprio GPU + tolerância CPU).
>
> **RESULTADO DO A/B NO MODELO REAL (760M, frontier 1024 fresh,
> metodologia MEASUREMENTS §9.5): baseline 12.67 t/s == dual 12.67 t/s.
> Causa raiz (scan do GGUF): neste chat-v2 o `indexer.attn_q_b` é F16 em
> todas as 21 layers ratio-4 (o guard Q8_0×Q8_0 rejeitou e o fallback
> silencioso funcionou como projetado). Física restante se fosse construída
> a variante híbrida Q8×F16: o lado F16 JÁ usa o matvec token-tiled
> (`matmul_f16_tensor`, n_tok>=32) no roofline; sobra só o saving de
> ~43 dispatches (~0.43 ms/chunk de ~81 s = 0.0005%) + x-share sem reuso
> pareado de registradores (~60 us) — ordens de magnitude abaixo do
> critério de merge (>1%). DECISÃO: NÃO construir a variante híbrida.
> O dual Q8×Q8 permanece como infraestrutura paridade-comprovada para
> GGUFs futuros com indexer Q8_0; engajamento é automático e o fallback
> em produção foi validado pelo próprio A/B.
>>
> **Desvio de escopo vs §5.2 (decode NÃO integrado em v1):** no decode o
> bloco indexer só roda sob `layer_n_comp > threshold &&
> layer_n_index_comp > TOP_K` (`ds4.c`, região 23012-23031) — condição
> conhecida só DEPOIS do update do compressor na mesma layer. Fundir no
> ponto do `attn_q_b` exigiria calcular IQ especulativamente em TODA layer
> comprimida: ~5,5 MB de pesos `indexer_attn_q_b` lidos à toa quando o
> indexer não dispara >> os ~10 µs de dispatch economizados. Follow-up
> (v2): predizer a condição 1 token à frente ou reestruturar o grafo.
> Também excluídos por design: `tp_row_split_attn` (q_b parcial × indexer
> full) e o caminho F16 `batch_q_half`.
>

> Resposta ao prompt DeepSeek-V4-Flash/UMA (MLX/ANE): *"Stacks the sparse-attention indexer wq_b with the attention query projection so both outputs share one hybrid dispatch — both consume the exact same input activation (q_residual/qr_norm), dispatching separately wastes memory bandwidth."*
>
> **Status:** Viabilidade confirmada — otimização **inteiramente hardware-agnostic** (não depende de NPU/ANE), aplicável ao backend Vulkan/AMD Linux. Ganhos são banda + dispatch, não UMA-específicos. Documento pendente de aprovação antes de executar.
>
> **Máquinas-alvo:** Vulkan gfx1103 RDNA3 (760M 8 CU / 780M 12 CU), DDR5-8000 UMA. Baseline Phase-5: decode 8.78 t/s, prefill 10.1–13.5 t/s (11.19 @1024, 13.03 @8192, 760M). Roofline medido 96.7 GB/s READ.
>
> **Leitura prévia obrigatória:** `docs/plan.md` §§0–4 (arquitetura BDA, convenções de shader Wave32/subgroup, fases 0–5) + `docs/plan_ot.md` OT-5.3 (token-tiled Q8_0 GEMM).

---

## 1. Contexto e o que o autor MLX fez

DeepSeek-V4-Flash (43 layers, 32 heads ×128, `q_rank=1536`, `q_dim=4096`, `indexer_q_dim=64×128=8192`, ratio-4/128 compressor) projeta, em **todo layer ratio-4**:

```
qr_norm [n_tok × 1536] (f32, saída de rms_norm_weight sobre q_lora)
   ├─► Wq_b       (1536 × 4096  Q8_0) → Q    [n_tok × 4096] → head_rms+YaRN rope → heads
   └─► Wiq_b      (1536 × 8192  Q8_0) → IQ   [n_tok × 8192] → rope_tail+QAT → × Wproj(F16 4096×64) → indexer_weights
```

Ambas as matmuls **lêem o mesmo `qr_norm`**. O backend MLX/ANE fondeou-as num único dispatch híbrido ANE+GPU: carrega `qr_norm` **uma vez**, produz `Q` e `IQ` em paralelo, economiza um round-trip de VRAM durante prefill (onde `n_tok` grande torna o custo de `x` não-trivial).

No nosso stack AMD Linux não usamos ANE, mas o **princípio é idêntico e portável**: um kernel Vulkan que lê `x` uma vez e escreve nos dois `out` elimina `n_tok×1536×4 B` de tráfego por layer + 1 dispatch/layer (≈43 dispatches por chunk).

---

## 2. Diagnóstico atual — estamos separados?

### 2.1 Grafo CPU-referência e grafo GPU (ds4.c)

| Caminho | `ds4.c` — attn_q_b | `ds4.c` — indexer_attn_q_b | Mesmo `x`? |
|---|---|---|---|
| **Decode 1 tok** (`metal_graph_decode_layer`, ~l.22561/23031) | `metal_graph_matmul_dense_quant_abs(metal_graph_q ← layer->attn_q_b, metal_graph_qr_norm)` | `metal_graph_matmul_plain_tensor(metal_graph_indexer_q ← layer->indexer_attn_q_b, metal_graph_qr_norm)` + `rope_tail`+`dsv4_indexer_qat` | **Sim** — ambos `metal_graph_qr_norm` |
| **Prefill batch** (`metal_graph_prefill_layer`, l.28675 + l.29249) | `metal_graph_matmul_q8_0_named_tensor("attn_q_b", tp_q ← layer->attn_q_b, tp_qr_norm)` *ou* fusão F16 `ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor` (quando `batch_q_half` existe) | `metal_graph_matmul_plain_tensor(metal_graph_batch_indexer_q ← layer->indexer_attn_q_b, metal_graph_batch_qr_norm)` | **Sim** — `batch_qr_norm` |
| **Verify/spec** (`metal_graph_verify_*`) | idem prefill, `n_tok = verify_len` (2–8) | idem | **Sim** |

Entre os dois existe hoje: caminho KV (`rope_tail`, `fp8_quantize`, `store_raw_kv`) e, no ratio-4, as projeções do compressor (`matmul_f16` para `attn_compressor_*`). **Não são adjacentes no grafo** — há barreiras `SHADER_READ↔WRITE` entre eles (`ds4_vk_dispatch` injeta `vkCmdPipelineBarrier2` coarse a cada dispatch). O custo não é só banda: é **dispatch overhead + barreira**.

### 2.2 Backend Vulkan hoje

- **Shaders envolvidos:** `vk_matvec_q8_0.comp` (decode, 1 wave/row, `subgroupAdd`) e `vk_matvec_q8_0_tiled.comp` (prefill, OT-5.3, 2 rows×32 tokens por wave, reuso de `w` / `x` — 70% menos tráfego de `w`). Ambos são chamados via `matvec_q8_0_common()` → `ds4_vk_dispatch`.
- **Push constants:** 40 B `{w, w_raw, x, dst, ne00, ne01, n_tok}`. Wave32 forçado (`requiredSubgroupSize=32`, `vk_pipeline.c:87`).
- **Separação confirmada:** `grep ds4_vulkan.c` — `matmul_q8_0_tensor` e `matmul_quant_tensor` são entradas distintas; **não existe** `vk_attn_query_and_indexer` nem qualquer kernel dual-output. `rg` nos shaders: zero hits para `hybrid|stacked|fused.*query`.
- **Conclusão:** **SIM, são dispatches separados em todos os caminhos prefill/decode/verify.** A oportunidade existe.

### 2.3 Quanto custa hoje?

| Token count | `x` por layer | `x` lido 2× por layer | Total 43 layers | vs roofline | Dispatch overhead |
|---|---|---|---|---|---|
| 1 (decode) | 1536×4=6 KB | 12 KB | 0.5 MB | ~5 µs a 96 GB/s | ~10 µs/dispatch ×43 ≈ 0.43 ms/token (~0.4% de 113 ms) |
| 32 (prefill tiled já reusa `w`) | 192 KB | 384 KB | 16.5 MB | 0.17 ms | idem |
| 512 (chunk TP) | 3 MB | 6 MB | 258 MB | 2.7 ms | 0.43 ms |
| 8192 (long prompt) | 48 MB | 96 MB | 4.1 GB (2.0 GB desperdiçado) | ~21 ms | 0.43 ms |

Com OT-5.3, `w` já é tiled (weight traffic /32), então **`x` virou o novo gargalo relativo** no prefill — exatamente o caso onde a fusão paga. Em `verify_layer` (2–8 tokens, spec), o custo absoluto é pequeno mas o **número de dispatches** domina: são 86 matmuls (2×43) onde poderiam ser 43.

> Nota UMA: no MLX o ganho foi descrito como "VRAM round-trip". No nosso UMA DDR5 é **DRAM round-trip** (mesma DRAM, mesma conta). O benefício é menor em decode (x cabe em L2) e maior em prefill longo — mas é real e hardware-agnostic.

---

## 3. Viabilidade — hardware-agnostic?

**Sim, 100% viável em Vulkan/RDNA3 sem NPU.** Razões:

1. **BDA + push constants** já suportam múltiplos ponteiros: limite RADV 256 B, precisamos ~56 B (`w0, w0_raw, w1, w1_raw, x, dst0, dst1, ne00, ne01_0, ne01_1, n_tok`). Cabe folgado — mesmo layout usado em `vk_moe_pair_swiglu` (dual output `gate`+`up` já é fused `fused SwiGLU`).
2. **Wave32 + `subgroupAdd`** — ambas as matmuls usam a mesma geometria (lane/4 = block-group, lane%4 = slice, 8 valores/lane). Reuso é trivial: carregar `x[8]` uma vez, aplicar a dois conjuntos `qs`/`d`.
3. **Bit-exact possível** — mesma ordem de acumulação por linha (blocos na mesma ordem, `f16(d)` idêntico, `subgroupAdd` idêntico). O prefill tiled já provou bit-exactness com 64 acumuladores (2 rows×32 tokens); dual-output mantém a invariante por output.
4. **Sem dependência de ANE/Metal/CoopMat** — é compute puro. CoopMat (16×16) foi rejeitado no OT-5 porque não há tráfego ALU para monetizar; aqui monetizamos banda de `x`.
5. **Fallback trivial** — nova entry `ds4_gpu_matmul_q8_0_dual_tensor()` retorna 0 → chamador usa os dois `matmul_*` separados (mesmo contrato das fusões opcionais `attn_q_b_f16_head_rms_rope_tail`, `matmul_f16_pair`, etc.).

**Limitações a respeitar:**

- `attn_q_b` **pode** estar no caminho fused F16 (`batch_q_half` + `ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor`, `vk_head_rms_norm_rope.comp` + matvec F16). Essa fusão mistura `head_rms+rope` com a matmul. O dual precisa de **duas variantes**: (a) Q8_0+Q8_0 dual puro (caminho default Linux, `DS4_VK_COMP_CACHE_F16=0`, `batch_q_half==NULL`), (b) híbrida Q8_0(Q)+Q8_0(IQ) onde `Q` segue para `head_rms_rope` em kernel separado — neste caso a fusão cobre só as duas matmuls Q8_0, não o rope.
- Pesos são **duas regiões não contíguas** no `model_map`; não dá para "stack" fisicamente sem cópia. O kernel recebe dois `VkDeviceAddress` (como `vk_moe_pair_swiglu` faz com `gate` e `up`).
- Dimensões diferentes (`ne01_0=4096`, `ne01_1=8192`): grid deve cobrir `max(ne01)` ou duas grids lógicas num dispatch.

---

## 4. Design do kernel fundido

### 4.1 Nome e arquivos

- **Novo shader:** `vulkan/shaders/vk_attn_query_and_indexer.comp` + variantes:
  - `vk_attn_query_and_indexer.comp` — decode escalar (n_tok==1, 1 wave/row do maior `ne01`)
  - `vk_attn_query_and_indexer_tiled.comp` — prefill, 2 rows×32 tokens por wave (espelha `vk_matvec_q8_0_tiled.comp`, OT-5.3)
- **SPIR-V:** `gen_spv.sh` + `*.spv.h` (mesmo pipeline `glslangValidator -V --target-env vulkan1.3 -Os`)
- **Hospedeiro:** `ds4_vulkan.c` → novas funções `ds4_gpu_matmul_q8_0_dual_*` (ver §4.3)

> Nome alternativo se preferir 1 arquivo com `constant_id`: `vk_matvec_q8_0_dual.comp`. A proposta usa nome dedicado para clareza no warm-up e no `MEASUREMENTS`.

### 4.2 Geometria

**Decode (n_tok==1):**
```
grid: (ceil(max(4096,8192)/1), 1, 1)  → 8192 workgroups de 32 lanes
cada workgroup = 1 output row de UM dos dois outputs (predicado por row < ne01_0 / row < ne01_1)
  lane/4 = block-group (8 blocos/wave), lane%4 = slice
  loop ib = ix; ib < nb; ib+=8:
    vec4 x0 = pc.x.data[e0/4], x1 = pc.x.data[e0/4+1]   // 128-bit, carrega 1×
    qs0/d0 = w0.blocks[row0*nb+ib]  // se row pertence a dst0
    qs1/d1 = w1.blocks[row1*nb+ib]  // se row pertence a dst1
    sum0 += d0 * dot(qs0, x)   // f32 accum
    sum1 += d1 * dot(qs1, x)
  subgroupAdd(sum0) → dst0[row0] se row0<ne01_0
  subgroupAdd(sum1) → dst1[row1] se row1<ne01_1
```
Duas reduções `subgroupAdd` independentes no mesmo wave (ou sequenciais — custo desprezível vs DRAM). Faz 2 stores/lane-0.

**Prefill tiled (n_tok≥32, espelha OT-5.3):**
```
grid: (ceil(max(ne01)/2), ceil(n_tok/32), 1)  // 2 rows ×32 tokens por wave
acc[128] = 4×32? -> na verdade 2 outputs ×2 rows ×32 tokens = 128 acc, mas
  podemos fazer 2 waves virtuais ou 1 wave com 64+64 acc (128 VGPR → spill).
Escolha: manter 64 acc (2 rows×32) por output, reuso x por bloco:
  for ib in 0..nb step 8:
    load qs0/d0 para row0,row1 (2×) e qs1/d1 para row0',row1' (2×) — 4× registros de peso
    for t in 0..31:
      load x[t][e0] 1× (vec4×2)
      acc0[t]   += d0_row0 * dot(qs0_row0, x[t])
      acc0[32+t] += d0_row1 * dot(...)  // segunda linha de dst0
      acc1[t]   += d1_row0 * …
      acc1[32+t] += …
  subgroupAdd por t (4×32 iterações)
```
*Pressão de VGPR:* 128 acc = 128 VGPR (>96 max do OT-0.2) → spill. Solução: **duas passadas sobre blocos** (primeiro calcula `dst0`, depois `dst1`) **reusando o mesmo `x` em LDS/shared** ou mantendo `x` em VGPR e recarregando pesos. Melhor: **fazer o kernel como `w` streaming com `x` em `shared`**: cada wave carrega seu tile de `x` (32 tokens×48 elementos = 6 KB) para `shared` (LDS) uma vez, então computa ambas as saídas lendo `x` de LDS (bandwidth LDS  ~10× DRAM). Isso evita 128 acc simultâneos — faz `dst0` e `dst1` sequencialmente no mesmo wave, 64 acc por vez.

Variante pragmática **v1**: **não tilar o dual** — reutilizar o `x` por wave mas sem 32-token tiling: grid `(ne01_total, n_tok, 1)` com `ne01_total = 4096+8192=12288` "stacked" (ver 4.4). Cada wave lê `x` de 8 valores, e escreve uma linha de um dos outputs. `x` ainda é lido 1× por wave em vez de 2×, e não aumenta VGPR. Ganho é só banda de `x` (não de `w`). Depois medir: se o ganho for <1%, iterar para a versão tiled-LDS.

### 4.3 Push constants / host API

```c
// ds4_gpu.h — nova API opcional (contrato: retorna 0 → fallback)
int ds4_gpu_matmul_q8_0_dual_tensor(
        ds4_gpu_tensor *out0,          // Q    [n_tok × 4096]
        ds4_gpu_tensor *out1,          // IQ   [n_tok × 8192]
        const void *model_map, uint64_t model_size,
        uint64_t w0_offset, uint64_t w1_offset,
        uint64_t in_dim,               // 1536
        uint64_t out0_dim, uint64_t out1_dim,
        const ds4_gpu_tensor *x,       // qr_norm
        uint64_t n_tok);

int ds4_gpu_matmul_q8_0_dual_tiled_tensor( /* n_tok >= 32, host guard */ ...);

// Interno Vulkan
typedef struct {
    uint64_t w0, w0_raw;
    uint64_t w1, w1_raw;
    uint64_t x, dst0, dst1;
    uint32_t ne00;      // 1536
    uint32_t ne01_0;    // 4096
    uint32_t ne01_1;    // 8192
    uint32_t n_tok;
} ds4_vk_dual_q8_args; // 48 B
```

Host wrapper `matvec_q8_0_dual_common()` valida `model_map`, `weight_offset`, `tensor_bytes`, resolve `VkDeviceAddress` via `ds4_vk_addr_of()`, seleciona pipeline (`vk_attn_query_and_indexer` vs `_tiled` conforme `n_tok >=32 && max(ne01)>=2`) e chama `ds4_vk_dispatch`.

Flag de kill-switch: `DS4_VK_DISABLE_Q_IQ_DUAL=1` (env, lido uma vez, cacheado — padrão do projeto, vide `DS4_VK_DISABLE_*`).

### 4.4 Stacked vs Dual — trade-off

| Abordagem | Prós | Contras |
|---|---|---|
| **Dual (dois ponteiros `w0`/`w1`, um `x`, dois `dst`)** | Sem cópia de pesos; endereçamento já existe; fallback trivial | Grid precisa cobrir `max(ne01)`; predicado por linha |
| **Stacked (copia pesos para buffer contíguo `Wcat = [Wq_b; Wiq_b]`)** | Um `w` , grid `ne01_total=12288` simples, kernel = matvec normal | Cópia O(6 MB) por load + memória extra; invalida BDA zero-copy; não vale |

**Escolha: Dual.** O overhead de predicado (`if (row < ne01)`) é 1 `s_cmp` por workgroup (SGPR), desprezível.

### 4.5 Bit-exactness

- Mesma ordem de blocos (`ib = ix; ib<nb; ib+=8`), mesma ordem `il*8..il*8+7`, mesmo `unpackFloat2x16(d)`, mesmo `subgroupAdd` tree → bit-exato por construção (como `vk_matvec_q8_0_tiled`).
- Testar com `LOAD_MODE` scalar (o projeto já tem `DS4_VK_Q8_LOAD_MODE`); dual herda o mesmo.

---

## 5. Integração no grafo (ds4.c)

### 5.1 Prefill (`metal_graph_prefill_layer`)

Situação atual (pseudo):

```c
// q_path
ok &= matmul_q8_0_named("attn_q_b",    Q,  qr_norm);      // dispatch 1
ok &= head_rms_norm_rope_tail(Q, ...);                    // dispatch 2-3
// kv_path ...
// compressor attn ...
// ---- gap de ~6 dispatches ----
ok &= matmul_plain       ("indexer_q_b", IQ, qr_norm);    // dispatch N
ok &= rope_tail(IQ); ok &= dsv4_indexer_qat(IQ);
ok &= matmul_f16(indexer_weights, attn_norm);
```

Proposto (com guard):

```c
bool dual_ok = false;
if (ok && !q_path_debug && !dual_disabled &&
    layer->attn_q_b->type==Q8_0 && layer->indexer_attn_q_b->type==Q8_0 &&
    n_tokens >= 1) {
    dual_ok = ds4_gpu_matmul_q8_0_dual_tensor(
        metal_graph_batch_q(g), metal_graph_batch_indexer_q(g),
        model->map, model->size,
        layer->attn_q_b->abs_offset, layer->indexer_attn_q_b->abs_offset,
        q_rank, q_dim, indexer_q_dim,
        metal_graph_batch_qr_norm(g), n_tokens) != 0;
}
if (!dual_ok) {
    // fallback existente
    ok &= matmul_q8_0_named("attn_q_b", ...);
    ...
    ok &= matmul_plain("indexer_q_b", ...);
}
if (ok) { /* rope_tail + QAT de IQ permanecem separados (dependem de Q/IQ) */ }
```

*Reordenação:* mover o `indexer_q_b` para imediatamente após `attn_q_b` (antes do `kv_path`) **só quando dual** — elimina a barreira `x` entre os dois. Quando `dual_ok`, o `qr_norm` é consumido por completo no primeiro dispatch; o `Q` já está pronto para `head_rms` enquanto `IQ` segue para `rope/QAT`. O `kv_path` pode interleavar sem custo.

Variante Tiled: `if (n_tokens >=32) dual_tiled else dual_scalar`.

### 5.2 Decode (`metal_graph_decode_layer`)

Mesma fusão, `n_tok==1`. Ganho relativo menor (6 KB de `x`), mas **corta 43 dispatches/token** → ~0.43 ms/token. Em 8.78 t/s (113 ms/token), isso é ~0.4% — pequeno mas gratuito.

### 5.3 Verify / Spec

`metal_graph_verify_suffix_tops` e `metal_graph_verify_decode2_exact` reutilizam o mesmo `attn_q_b`/`indexer_q_b` com `n_tok = verify_len`. O dual se aplica idem (batch pequeno).

### 5.4 Compatibilidade com `batch_q_half` (F16 fused path)

Se `g->batch_q_half` existe e `q_path_debug==false`, hoje `attn_q_b` usa `ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor` (F16). Nesse caso **não fundir** — o caminho F16 já é fused e tem semântica diferente (head rms+rope in-kernel). O dual fica **desabilitado** nessa configuração (host guard `if (g->batch_q_half) dual=false`). No Linux atual `DS4_VK_COMP_CACHE_F16=0`, esse caminho é dead (stub retorna 0), então o dual é o caminho principal — sem conflito prático.

---

## 6. Fallback e flags

| Flag | Efeito |
|---|---|
| `DS4_VK_DISABLE_Q_IQ_DUAL=1` | força fallback separado (debug/A/B) |
| `DS4_VK_DUMP_REGS=1` | inclui novo pipeline no dump OT-0.2 |
| `DS4_VK_TS=1` | timestamps por dispatch (OT-0.3) — deve mostrar 43 dispatches a menos |

Contrato: `ds4_gpu_matmul_q8_0_dual_*` **retorna 0** em qualquer validação falhada → chamador cai no path separado. Vulkan `ds4_vk_stubs.c` gera stub que retorna 0 até o shader estar linkado.

---

## 7. Plano de testes e paridade

Seguir `AGENT.md` "correctness before speed" + `plan.md` §4 pipeline:

1. **Microbench in-tree** (sem modelo, `tests/test_vk_microbench`):
   - Geometrias reais: `in_dim=1536`, `out0=4096`, `out1=8192`, `n_tok ∈ {1,2,8,32,512,1024}`.
   - Comparar dual vs dois matvecs separados: **bit-exato** (`memcmp` de `out0`/`out1`).
   - Medir GB/s e µs/dispatch (via `vkCmdWriteTimestamp`). Critério: dual ≥ separado em GB/s, e `bytes_lidos = w0+w1 + x` (não `w0+w1+2*x`).

2. **Parity harness** (`tests/test_vulkan_parity.c`):
   - Novo teste `test_matmul_q8_0_dual` — 143→144 checks. Mesmos dados aleatórios do `q8_0`.
   - Gate: `1766/1766` (atual) → `1767/1767` com dual, ou `1766/1766` com fallback.

3. **Per-layer activation hash** (modo debug do engine, `metal_graph_debug_dump_tensor`):
   - Rodar `ds4 --verify` com prompt fixo, seed 42, `-c 512`, comparar `Qcur` / `indexer_q` hash entre dual e separado.

4. **Full QA** (`QA_BEFORE_RELEASES.md` rows sem Metal/CUDA): `make test`, `layer_pack 97/97`, `mgpu 101/101`, `gpu_args 44/44`, `ds4_test --server`, micro-batching.

5. **Gate de `free -g`** (plan.md §MACHINE SAFETY): nunca dois runs do modelo back-to-back; aguardar ≥86 GiB free.

---

## 8. Estimativa de ganho e critério de merge

| Cenário | Ganho esperado | Base para estimativa |
|---|---|---|
| **Prefill 8192, 760M** | **+12–20 ms** por prompt (~2–4% prefill, 13.03 → ~13.3–13.5 t/s) | 2 GB de `x` economizados @96 GB/s ≈21 ms teórico, menos L2 hit em `x` (parte já em cache por reuso de wave) → 12–20 ms real |
| **Prefill 1024, 760M** | **+1.5–3 ms** (~1–2%, 11.19 → ~11.3–11.4 t/s) | 258 MB @96 GB/s ≈2.7 ms |
| **Decode 1 tok, 760M** | **+0.3–0.6 ms/token** (~0.3–0.5%, 8.78 → ~8.81–8.83 t/s) | 43 dispatches × ~10 µs + 6 KB×43 @96 GB/s |
| **Verify 4 tok, spec** | **+2–4% no verify_layer** (`verify_layer_ms` em `dspark_stats`) | mesmo raciocínio prefill, batch pequeno |

**Critério de merge:** ganho medido >1% em prefill **ou** >0.3% em decode sem regressão de paridade/timestamp, com `DS4_VK_TS=1` mostrando redução de dispatches. Se ≤1% (dentro do ruído), manter atrás de `DS4_VK_DISABLE_Q_IQ_DUAL` default OFF e documentar como "neutro — não mergeado" (lição OT-5.1/5.2).

> **Honestidade:** o ganho é **marginal** comparado ao OT-5.3 (+66% prefill). É um "few ms" — exatamente o que o prompt promete ("shave off a few more milliseconds from our verify_layer or prefill times"). Não esperar ×2. É um polish de pipeline, não um redesign.

---

## 9. Riscos e mitigação

| # | Risco | Prob. | Mitigação |
|---|---|---|---|
| R1 | VGPR spill no tiled-dual (128 acc) | Média | v1 entrega dual escalar (64 acc por output sequencial, sem tiled); tiled-LDS é v2 se v1 medir ganho |
| R2 | Push constant >128 B (na prática 48 B) | Baixa | manter ≤64 B; se passar de 128 B, quebrar em UBO (não esperado) |
| R3 | `batch_q_half` F16 path conflita | Baixa | guard `if (batch_q_half) fallback`; Linux não usa |
| R4 | Reordenação quebra `DS4_VK_COMP_CACHE_F16` staging | Baixa | dual produz `Q`/`IQ` em `batch_q`/`batch_indexer_q` — mesmos buffers, sem tocar `attn_comp_stage` |
| R5 | Medição com ruído (<1% indistinguível) | Alta | `DS4_VK_TS=1` + 5 runs, seed 42, `free -g` gate, reportar p50/p90 |
| R6 | Paridade bit-exact falha por ordem de FMA | Baixa | mesma ordem de blocos/lanes do `vk_matvec_q8_0`; teste com dados bloco-dependentes (já é o caso) |

---

## 10. Cronograma (estimativa, 1 pessoa)

| Etapa | Trabalho | Tempo |
|---|---|---|
| **P0 — Probe** | Confirmar layout `layer->attn_q_b`/`indexer_attn_q_b` Q8_0, medir `x` bytes com `vk_mb_stream`, fechar §2 | 0.5 dia (já feito neste doc) |
| **P1 — Shader v1 (scalar dual)** | `vk_attn_query_and_indexer.comp` + `gen_spv.sh` + `ds4_vulkan.c: matvec_q8_0_dual` + warm-up (`g_warm_spv`) | 1 dia |
| **P2 — Harness** | `test_vulkan_parity` + microbench dual vs separado, `DS4_VK_DISABLE_Q_IQ_DUAL` | 0.5 dia |
| **P3 — Grafo prefill/decode** | `ds4.c: metal_graph_prefill_layer` + `metal_graph_decode_layer` guards + fallback | 0.5 dia |
| **P4 — Medição A/B** | 5 runs 760M (prefill 1024/8192, decode 8 tok, verify), `DS4_VK_TS=1`, `MEASUREMENTS-*.md` | 1 dia (heavy runs, respeitar `free -g`) |
| **P5 — Tiled v2 (opcional)** | Se P4 ganho <1%, prototipar `vk_attn_query_and_indexer_tiled.comp` com LDS | 1–2 dias |
| **P6 — Decisão de merge** | Documentar em `plan.md` §7.x, flip default ON/OFF | 0.5 dia |

**Total v1: ~3.5 dias.** v2 condicional +1–2 dias.

**Ordem de execução:** P0→P1→P2 (sem modelo, barato) → P3→P4 (com modelo, 1 run por vez) → P5 só se P4 mostrar headroom.

---

## 11. O que NÃO fazer

- **Não copiar pesos para buffer stacked:** quebra zero-copy (`plan.md` Diretiva #1) e custa 6 MB/load.
- **Não fundir `head_rms+rope` no mesmo kernel:** `rope_tail` lê `freq_base/scale`, `YaRN` e `ext_factor` por token/head — misturar no matvec aumenta VGPR e impede reuso com o path F16. Manter `rope_tail` separado (como hoje).
- **Não usar coopmat para este kernel:** ALU é idêntica (FMA f32), ganho é banda de `x` — coopmat não ajuda (ver `plan.md` §5 R1, `plan_ot.md` OT-5.3).
- **Não tocar `vk_matvec_q8_0_tiled` existente:** o tiled genérico permanece para outras projeções (`attn_out`, `shared`); o dual é um kernel à parte.

---

## 12. Apêndice — Evidências coletadas

- `ds4.c:28675` — `metal_graph_matmul_q8_0_named_tensor("attn_q_b", tp_q, qr_norm)`
- `ds4.c:29249` — `metal_graph_matmul_plain_tensor(metal_graph_batch_indexer_q, layer->indexer_attn_q_b, qr_norm)` — mesmo `qr_norm`, dispatch separado.
- `ds4_vulkan.c:1904` — `matvec_q8_0_common` único ponto de dispatch Q8_0; não há dual.
- `vulkan/shaders/vk_matvec_q8_0*.comp` — geometria Wave32 documentada, `subgroupAdd`, `vec4` x loads — base para o dual.
- `vulkan/shaders/gen_spv.sh` — pipeline de build SPIR-V (`glslangValidator -V --target-env vulkan1.3 -Os`).
- `plan.md:80.76 GiB arena, 8.78 t/s decode, 10.1–13.5 t/s prefill, 1766/1766 parity, `minImportedHostPointerAlignment=4096`, `requiredSubgroupSize=32` honrado, 0 spills.`
- `plan_ot.md: OT-5.3 +66% prefill via token-tiled (6.75→11.19 t/s), OT-5.1/5.2 rejeitados (A/B -5% / 3.45× regressão).`
