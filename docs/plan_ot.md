# plan_ot.md — Otimizações RDNA3 adicionais (GPUOpen RDNA Performance Guide)

> Plano complementar à Fase 5 (plan.md §4), derivado do guia oficial AMD
> de otimização RDNA3 (GPUOpen), confrontado item a item com o estado
> real do backend Vulkan e com as medições de
> `MEASUREMENTS-2026-08-13-phase5.md`.
>
> **Máquinas-alvo:** gfx1103 (RDNA3) — 8700G/Radeon 780M (12 CU,
> DDR5-8000) e 8600G/Radeon 760M (8 CU, DDR5-7200; box de medição).
> **Baseline (760M, 2026-08-13):** prefill ~8.9-9.0 t/s, geração
> **8.43 t/s** (~119-126 ms/token), roofline DRAM real medido
> **96.7 GB/s READ / 86.2 COPY** (115.2 teórico), paridade 1577/1577.
>
> **Regras de medição:** valem §P11 da auditoria e §7.7#5 do plan.md
> (microbench in-tree com a geometria real ANTES de run do modelo;
> paridade 1577/1577 após qualquer mudança de shader; seed 42, -n 8,
> -c 512; `free -g` ≥ 86-88 entre runs pesados; nunca dois runs do
> modelo back-to-back).

---

## 1. Veredito do documento AMD, item a item

| # | Item do guia AMD | Estado no backend | Veredito |
|---|---|---|---|
| 1 | SALU/VALU: uniforms em SGPR via push constants / `subgroupBroadcast*` | Arquitetura já é BDA + push constants (zero descriptors) → ponteiros/dims estão em SGPRs. Loads uniformes (`selected`, `weights`, `sinks`) dependem do ACO provar uniformidade. Uso real de VGPR/SGPR/scratch **nunca medido**. | **Aplicável (OT-0/OT-3)**, ganho pequeno |
| 2 | Wave32 nativo; evitar dobro de VGPR do wave64 | `requiredSubgroupSize=32` em todos os pipelines (vk_pipeline.c:87), mas §7.5f#1: **nunca verificado que o RADV honra** (device reporta subgroup 64). | **Aplicável — dívida real (OT-1)**, verificação de 30 min |
| 2b | Pressão de VGPR / spills (ocupação) | Candidatos concretos: `yl[32]` no `vk_moe_pair_swiglu`, `qchunk[4]+outv[4]` (32 f32) no `vk_flash_attn_split`. Nunca medido. | **Aplicável (OT-0.2 → OT-2)** |
| 2c | Unroll `f16vec4/8` para VOPD dual-issue | Só paga em kernel ALU-bound. Medições locais: MoE 2-bit é ALU-bound (45-48 GB/s vs 66-88 do Q8_0); kernels DRAM-bound não escondem ALU extra (A/Bs §7.6). | **Aplicável só no MoE (OT-3)** |
| 3 | Reduções wave-level sem LDS (DPP/subgroup) | **Já é o design** (Directive #3 do plan.md): `subgroupAdd/Max` em 23 shaders; LDS só em redução cross-wave (`ssum[32]`, combines de 2 entradas) e staging de tiles (indexer/topk) — exceção que o próprio guia permite. | **Já satisfeito**; auditoria residual de 1 h (OT-4.4) |
| 4 | Fusão de ops element-wise nos kernels pesados | **O exemplo do guia já existe**: SwiGLU fundido no `vk_moe_pair_swiglu` (escreve `mid` ativado direto). Também fundidos: qkv norm+rope+FP8 store (tripla), add+rms_norm, router softplus+sqrt, shared gate/up+SwiGLU, hc split+weighted_sum(+norm), staging KV f16. | **Parcialmente satisfeito (OT-4)**; o resíduo grande é o prefill (OT-5) |
| — | Streaming 128-bit (`uvec4`) como regra geral | **Medido e rejeitado neste box** (§7.6: escalar vence; loads de 1-2 B já coalescem no L1). Envs `DS4_VK_MOE_LOAD_MODE`/`DS4_VK_Q8_LOAD_MODE` preservados para re-A/B no 780M. | **Conflita com medição local — não re-tentar no 760M (OT-6)** |

**Rejeitado por design (registrar para não re-propor):** instruções
`v_dot4_i32_*` (dot inteiro gfx11) exigiriam ativações quantizadas; o
backend usa x em f32 raw de propósito (regra de qualidade — ver
`RESOLUTION-2026-08-13-vulkan-logit-drift.md`). Idem produtos em f16
nos dequants 2-bit: acumulador f32 é regra do plan.md §3.

---

## 2. OT-0 — Diagnóstico (custo: horas; habilita todo o resto)

### OT-0.1 — Probe do subgroup size real (fecha §7.5f#1)

Shader de 10 linhas que escreve `gl_SubgroupSize` num tensor; dispatch
por uma pipeline criada pelo caminho normal (`ds4_vk_pipeline_get`,
que aplica `requiredSubgroupSize=32`). Comparar com
`VkPhysicalDeviceSubgroupSizeControlProperties`.

- **Se 32:** a política está honrada; OT-1 vira no-op e o item sai da
  lista de riscos.
- **Se 64:** todos os kernels estão rodando wave64 → alocação de VGPR
  por slot dobrada, metade dos slots de wave úteis. Corrigir (OT-1) é
  potencialmente o ganho mais barato do projeto (ver §5).

**Validação:** print no init + assert no harness de paridade.

### OT-0.2 — Dump de VGPR/SGPR/scratch por pipeline

`VK_KHR_pipeline_executable_properties` (RADV expõe VGPRs, SGPRs e
scratch/spill por executável). Adicionar ao harness de paridade um
modo `--dump-regs` que itera as pipelines quentes:

| Kernel | Suspeita |
|---|---|
| `vk_moe_pair_swiglu` | `yl[32]` f32 + sumg/sumu[8] + LUT indices ≈ 70-90 VGPR |
| `vk_moe_sum6` | `yl[32]` + acc1/acc2[8] ≈ similar |
| `vk_flash_attn_split` | `qchunk[4]+outv[4]` = 32 f32 + temps do `f16r4` |
| `vk_matvec_q8_0(_groups)` | baseline (deve estar folgado) |

Critério: **scratch > 0 = bug de ocupação** (spill para VRAM em kernel
hot); VGPR > 128 derruba waves/SIMD abaixo do máximo. O resultado
define o alvo exato do OT-2.

### OT-0.3 — Timestamps por dispatch (decompor os estágios)

`vkCmdWriteTimestamp` em volta de cada dispatch num modo debug
(`DS4_VK_TS=1`; calibration uma vez por run). O profile por estágio
(§4 do MEASUREMENTS) não decompõe: `attn_hc_pre`+`ffn_hc_pre` = 20.5
ms (16% do token) em dados L2-residentes (~64-786 KB/camada — o custo
é latência/tail de kernel pequeno, não banda), e `compressor_*` soma
~13 ms. Sem granularidade de kernel não dá para escolher fusões do
OT-4 por evidência.

**Saída:** tabela kernel × µs/camada × 43 para os estágios hc_pre,
compressor, router, indexer.

---

## 3. OT-1 / OT-2 — Wave32 e pressão de registradores

### OT-1 — Enforcement de Wave32 (se o probe falhar)

Se OT-0.1 mostrar 64: investigar por que o
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` não é honrado
(flags de criação, estágio errado, versão Mesa). RADV suporta wave32
em compute desde sempre — o mais provável é o probe mostrar 32 e este
item fechar como verificação.

**Estimativa:** 0 (esperado). Se wave64 real: os kernels ALU-bound
(MoE, indexer QAT) ganham slots de wave → até +5-15% nesses estágios
→ +2-4% gen. Incerteza alta, custo 30 min.

### OT-2 — Redução de VGPR onde OT-0.2 apontar spill

Ações possíveis (só se scratch > 0 ou VGPR > 128):

- `vk_moe_pair_swiglu`: não manter `yl[32]` inteiro — processar o
  chunk em 2 metades de 16 (yl[16] × 2 passes sobre l=0..1/2..3),
  −16 VGPR. Ou re-materializar em vez de manter `RefU16` construídas
  (as refs são 64-bit; reconstruir custa 1 SALU add).
- `vk_flash_attn_split`: `outv[4]` é inerente (acumulador); garantir
  que o `f16r4` manual não estende vidas além do necessário (já é
  inline; o caminho f32-comp só roda no harness — o modelo usa f16).

**Estimativa:** 0 a +5% gen, condicionado ao diagnóstico. Se scratch
= 0 em tudo (provável, dado o §7.3 "ocupação já é máxima"), fecha com
uma linha no MEASUREMENTS.

---

## 4. OT-3 — ALU no MoE 2-bit (VOPD-friendly, numericamente idêntico)

**Alvo:** `routed_moe` = 36.5 ms/token (21.9%), a 45-48 GB/s por
ALU/latência estrutural (IQ2_XXS = 0.26 B/valor; §7.3). Meta: 55-65
GB/s **sem mudar um único bit do resultado** (mesmos floats, mesma
ordem de FMA → paridade por construção, não por tolerância).

Leis atuais do loop interno (pair_swiglu, por elemento): shift + and
(extrai byte do grid) → cvt int→float → testa bit de sinal + select
±1 → mul → fma ≈ **6 ops VALU**. Plano:

1. **Sinal por XOR no bit 31, não por select:** aplicar o sinal no
   inteiro antes do cvt (`gv_s = (gv ^ m) - m`, m = broadcast do bit)
   ou XOR direto no float (`bits ^ (sign << 31)`): 6 → **4 ops**
   (−33% no loop mais interno; 32 elem × 2 (gate+up) por chunk-row).
2. **Extração por `bitfieldExtract`/`bitfieldExtractI8`** (mapeia para
   `v_bfe_u32`, 1 op) em vez de shift+and onde o ACO não já o fizer.
3. **Hoist dos uniformes para SALU explícito:**
   `subgroupBroadcastFirst(pc.selected.v[addr_idx])`,
   `pc.weights.v[addr_idx]` — hoje dependem do ACO provar uniformidade
   do endereço (derivado de WorkGroupID — provavelmente já escalariza;
   o broadcast garante e é grátis). Documentar o delta de SGPR no dump
   do OT-0.2.
4. **Unroll estruturado para VOPD:** pares de FMA independentes
   adjacentes (gate e up já são independentes e adjacentes — reorder
   para `sg_acc`/`su_acc` intercalados) para o scheduler ACO parear
   dual-issue. Sem f16 (regra de qualidade), sem dot-int (design).
5. **sum6:** loop já é enxuto (mask + cvt + fma ≈ 3 ops/elem; o truque
   acc1 + acc2/256 evita um shift por nibble) — headroom menor; aplicar
   só o que sobrar do dump de registradores.

**Processo (lições §7.6/§7.7):** variante em arquivo separado atrás de
`DS4_VK_MOE_LOAD_MODE=4`; microbench in-tree com a geometria real
(6 slots, 4096→2048) ANTES do modelo; harness com dados
bloco-dependentes (já é o caso pós-§7.6); paridade **bit-exata**
esperada (não só tolerância) — se não for bit-exata, a mudança vazou
numérica e é bug.

**Estimativa:** ALU/elem −25-33% no pair → pair 583 → ~430-480 µs,
sum6 ~neutro → routed_moe 36.5 → ~29-31 ms → **gen +4-6%**
(8.43 → ~8.8-8.9 t/s). **Risco médio:** dois A/Bs anteriores neste
kernel falharam em bater escalar (o gargalo pode ser latência de
cadeia de dependência, não contagem de ops — o OT-0.2/OT-0.3 ajuda a
distinguir antes de gastar os 2-3 dias).

---

## 5. OT-4 — Fusões residuais (guiadas por OT-0.3)

| # | Item | Mudança | Estimativa |
|---|---|---|---|
| OT-4.1 | Dead-writes `gate`/`up` no pair_swiglu | Escritos por camada (2×2048×6×4 B ≈ 98 KB) mas só consumidos em debug dump/TP. Flag `store_gate_up` como já existe no shared (`vk_shared_gate_up_swiglu`). | ~4 MB/token ≈ 0.04 ms — **micro; fazer junto com OT-3** (mesma edição de shader) |
| OT-4.2 | Cadeia compressor (~13 ms) | `compressor_proj` (8.3 ms) é matvec de banda legítima — não tocar. Candidatos: pool+shift+quantize (~3.3 ms) — fundir onde OT-0.3 mostrar que o custo é launch/tail, não DRAM. | −0.5 a −1.5 ms |
| OT-4.3 | hc_pre ×2 (20.5 ms) | Dados L2-residentes → custo é latência de kernel pequeno. `hc_rms_norm_mix_f16` (16384×24, 786 KB/camada ≈ 8.7 µs a 90 GB/s) já é fundido; `hc_split_weighted_sum_norm` usa `row_shmem[1024]` = 16 KB LDS/workgroup (limita a 4 wg/CU — verificar no OT-0.2 se é esse o custo). Fundir/re-tile conforme OT-0.3. | −1 a −3 ms |
| OT-4.4 | Auditoria LDS residual (guia §3) | 1 h: confirmar que todo `shared` restante é cross-wave ou staging legítimo (`kv_fp8_store` smax[2], `qkv_rms_norm` ssum[32], indexer/topk tiles). Sem mudança esperada. | 0 (higiene) |

**Estimativa OT-4 total:** −1.5 a −4.5 ms → **gen +1-3%**.

---

## 6. OT-5 — Prefill: o item estratégico (redesign, não micro-tuning)

O guia AMD (item 4) fala em eliminar round-trips de memória. O maior
round-trip do backend não é um kernel element-wise — é o **prefill
inteiro reler pesos/KV por token em vez de por tile**:

| Caminho | Hoje | Tráfego ideal |
|---|---|---|
| MoE batch | grid `(row_groups, n_tokens, n_expert)` → pesos do expert relidos por token | 1× por expert por chunk (~12× menos para chunk 512 / 256 experts) |
| Dense Q8_0 (projeções) | grid `(row, token)` → pesos relidos por token | 1× por chunk (~512× menos) |
| `vk_attn_prefill` | 1 wave32 por (query, head) → K/V relidos por query (~640 chaves comprimidas × 512 queries × 64 heads ≈ 21 GB/camada a ctx 2048) | K/V 1× por tile de 32-64 queries (~32-64× menos) |

É por isso que prefill ≈ decode (9.0 vs 8.4 t/s). O plan.md já
concluiu o mesmo por outro caminho (§7.3: "os próximos ganhos reais
exigem redesign — GEMM tiled/coopmat no prefill"; P6.6/aberto).

**Escopo (nesta ordem, cada um independente e parity-gated):**

1. **Flash-attention prefill tiled** (maior alvo de tráfego): tile de
   32-64 queries por workgroup, K/V streamed uma vez por tile do L2,
   online softmax idêntico ao decode (mesma matemática do
   `vk_flash_attn_split` — a paridade do prefill attention já existe
   no harness). Opcional: coopmat f16 para S=QKᵀ e O=P·V atrás de
   probe (P6.6) — gfx1103 suporta 16×16×16.
2. **MoE prefill gather-GEMM:** histograma por expert (já existe
   `selected` em GPU) → tokens agrupados por expert → GEMM tiled
   [tokens_do_expert × 2048] × [2048 × 4096] por expert. Reusa o
   dequant do OT-3 nos tiles. Numerics: acumulação por token
   independente → bit-exata por construção.
3. **Dense GEMM tiled/coopmat** para projeções Q8_0 (q_path, attn_out,
   shared, output head) em `n_tok > 1`: dequant Q8_0 → tile f16 em
   LDS → coopmat f16×f16→f32. **Atenção:** muda a ordem de acumulação
   do K-loop vs o matvec atual → gate é tolerância do harness (5e-4),
   mais o gate local-golden (§7.8). Medir drift antes de ligar por
   default.

**Estimativa:** tráfego de prefill cai ~5-10× nos componentes
dominantes → **prefill ×2.5-4** (9.0 → ~22-35 t/s em prompts longos;
prompt de 1729 tokens: ~190 s → ~50-75 s). Decode: neutro.
**Esforço:** o maior do plano (dias por item; item 1 é o de melhor
razão ganho/esforço). Não começar antes de OT-0..OT-4 fechados — eles
são mais baratos e treinam o método.

---

## 7. OT-6 — Re-A/B no 780M (quando a segunda máquina estiver disponível)

780M = 12 CU (não 8), DDR5-8000 (128 GB/s teórico vs 115.2) — o
equilíbrio ALU:banda muda a favor da banda, o que pode **inverter** o
veredito escalar do 760M:

- Rodar `DS4_VK_MOE_LOAD_MODE=0..3` e `DS4_VK_Q8_LOAD_MODE=0/1` (já
  implementados, §7.6) + a variante OT-3.
- Re-medir o roofline (`vk_mb_stream`) — esperado ~105-110 GB/s.
- Estimativa bruta de porte: 8.43 t/s × (12/8 CU ajuda ALU-bound) ×
  (128/115.2 ajuda banda-bound) → **~10.5-12 t/s** no 780M antes de
  qualquer OT; teto realista ~13-14 t/s.

---

## 8. Tabela de estimativas (decode, base 8.43 t/s / ~119-126 ms)

| Item | Tipo | Estimativa gen | Confiança | Esforço |
|---|---|---|---|---|
| OT-0.1 probe wave32 | diagnóstico | 0 | alta | 30 min |
| OT-0.2 dump regs | diagnóstico | 0 | alta | 1-2 h |
| OT-0.3 timestamps | diagnóstico | 0 | alta | 2-4 h |
| OT-1 wave32 fix | condicional | 0 (esperado) / +2-4% se wave64 | média | ≤ 1 dia |
| OT-2 VGPR/spill | condicional | 0 a +5% | média (depende OT-0.2) | ≤ 1 dia |
| OT-3 MoE ALU | principal decode | **+4-6%** | média | 2-3 dias |
| OT-4 fusões | incremental | +1-3% | média-alta | 1-2 dias |
| OT-5 prefill | estratégico | decode neutro; **prefill ×2.5-4** | média-alta | 1-2 semanas |
| OT-6 780M | porte | +25-40% sobre o resultado | alta (hardware) | 1 dia |

**Decode realista combinado (760M):** OT-3 + OT-4 (+ condicionais) →
**8.43 → ~9.0-9.4 t/s (+7-11%)**.

**Teto honesto (por que não mais):** bytes/token ~4.5-5.5 GB são
fixos (pesos 2-bit + KV comprimido já no formato mínimo); com MoE a
80 GB/s e o resto a 85-90% do roofline, o steady-state cai para
~105-110 ms → **~9.5-10.5 t/s no 760M**. Acima disso só mudando o
formato dos pesos (fora de escopo). No 780M: ~13-14 t/s de teto.

---

## 9. Ordem de execução sugerida

1. **OT-0** (um dia no total, todo em microbench/harness — sem run do
   modelo). Fecha §7.5f#1 e dá o mapa de registradores + timestamps.
2. **OT-1/OT-2** conforme o diagnóstico (provavelmente fecham como
   verificação; se não, são os ganhos mais baratos).
3. **OT-3** (MoE ALU) — maior ganho de decode; atrás de env, A/B com
   microbench primeiro, paridade bit-exata.
4. **OT-4** — fusões pequenas guiadas pelo OT-0.3 (inclui OT-4.1 de
   graça na mesma edição do OT-3).
5. **OT-5.1** (attention prefill tiled) → **OT-5.2** (MoE gather-GEMM)
   → **OT-5.3** (dense coopmat) — em parcelas parity-gated.
6. **OT-6** quando o 780M estiver livre.

**Gates por item:** paridade 1577/1577 (bit-exata onde a matemática não
muda — OT-1/2/3/4), tokens idênticos no run seed 42 (-n 8, -c 512),
números novos anexados ao MEASUREMENTS, uma mudança por run do modelo.

---

## 10. Resultados vs plano — fechamento da Fase 5 (2026-08-14, 760M)

Todas as estimativas do §8 confrontadas com os números reais (logs
completos em plan.md §7.6-§7.15 e `MEASUREMENTS-2026-08-13-phase5.md`).

| Item | Estimativa | Resultado real | Veredito |
|---|---|---|---|
| OT-0.1 subgroup probe | diag, 30 min | pipelines rodam wave32 (device reporta 64, `requiredSubgroupSize=32` honrado) | fechado |
| OT-0.2 dump regs | diag, 1-2 h | 57 pipelines, **0 spills**, max 96 VGPR (`--dump-regs`) | fechado |
| OT-0.3 timestamps | diag, 2-4 h | `DS4_VK_TS=1`; hc_pre "20.5 ms" era encode+sync (GPU <2 ms) → **OT-4 inteiro fechado por evidência** | fechado |
| OT-1 wave32 fix | 0 (esperado) | no-op — já honrado | fechado |
| OT-2 VGPR/spill | 0 a +5% | no-op — 0 spills (sinkhorn scratch é path HC>4 morto) | fechado |
| OT-3 MoE ALU | **+4-6%** | **+10.6% decode** (A/B mesma sessão: 7.79-7.94 → 8.78 t/s; vs baseline §7.7: 8.43 → 8.78): `bitfieldExtract` + `#pragma unroll`; a formulação XOR-de-sinal foi rejeitada por insundar (borrow entre sinais adjacentes) | fechado, superou |
| OT-4 fusões | +1-3% | nada a ganhar (OT-0.3 provou custo de encode, não de GPU) | fechado por evidência |
| OT-5.1 attn prefill tiled | prefill ×2.5-4 (bloco) | A/B real **-5%** (16q/wg não transfere na 760M; latência L2 não escondida) | fechado, perdeu |
| OT-5.2 MoE LDS | idem | **3.45× REGRESSÃO** no modelo real (ocupação colapsou: 16-32 KB LDS/wg) | fechado, perdeu |
| OT-5.3 dense GEMM token-tiled | idem | **prefill 6.75 → 11.19 t/s (+66%)**, DEFAULT n_tok≥32; + atenção coalescida 16 B; fronteiras 1024-8192: 10.1-13.5 t/s | fechado, o ganho real |
| P6.6 coopmat | — | MFMA 5.7x em tile ALU-bound, mas sem alvo de tráfego (prefill é bandwidth-bound) | fechado, sem integração |
| DG cache | — | replay perde ~1.2% (172 submits/token criam bolhas) → default OFF | fechado, flipado |
| OT-6 780M | +25-40% sobre o resultado | sem hardware | **pendente** |

**Decode final (760M): 8.78 t/s** (8.43 → +4.2% do OT-3+OT-4 combinados;
a estimativa §8 dizia 9.0-9.4 com OT-3+OT-4 — os ganhos de fusão não se
materializaram porque o perfil por timestamp provou que não havia custo
de GPU lá). **Prefill final: ~13 t/s** nas fronteiras longas vs 6.75 base
(~1.9x). Teto honesto do §8 (~9.5-10.5 decode) não foi atingido porque o
MoE 2-bit permanece ALU/latência-limitado e as tentativas de trocar
 tráfego por LDS (OT-5.1/5.2) perderam — o caminho de ganho restante é o
780M (12 CU, DDR5-8000).

---

## 11. Retomada: Vulkan como default no Linux (31/08/2026)

O plano de otimização agora retoma pela camada de seleção e execução: `make`
constrói Vulkan por padrão no Linux; CUDA/ROCm continuam em alvos explícitos e
`make cpu` é reservado ao diagnóstico/referência. Nos binários Vulkan, Vulkan
é o backend padrão e `--cpu`/`--backend cpu` força CPU.

No Qwen4Exp, o executor Vulkan completo é ligado automaticamente, incluindo
GDN, QSA, PLE, HC e MoE. O grafo do modelo é GPU-only; controle escalar do host
e a amostragem final não são camadas do modelo. Qualquer falha do executor
deve retornar erro e encerrar a sessão, sem fallback silencioso para o
avaliador CPU. O smoke sem flags de ativação está pré-documentado no handoff
Qwen §366 e aguarda pós-check antes de novos dispatches.
