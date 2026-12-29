# Medições da Fase 5 — backend Vulkan (2026-08-13)

> Documento de referência com TODAS as medições de performance da Fase 5
> (tuning RDNA3) no box alvo. Guarde este arquivo: os números são o
> resultado de ~8 runs reais do modelo + microbenchs in-tree, e servem
> de baseline para qualquer tuning futuro (780M, coopmat, etc.).
>
> **Máquina:** AMD Ryzen 7 8700G (APU) / Radeon 760M (RADV PHOENIX,
> gfx1103, 8 CUs, L2 2 MB), 91 GiB RAM. **Memória: DDR5-7200** (não
> 8000; o box reporta 7200 MT/s) — teórico dual-channel = 115.2 GB/s.
> Modelo: DS4F IQ2XXS-w2Q2K chat-v2 (86.7 GB, arena 80.76 GiB).
> Baseline geral: prefill ~8.9-9.0 t/s, geração ~7.8-7.9 t/s (run
> `./ds4 --cuda -m ds4flash.gguf -p "Hello there" -n 8 --seed 42 -c 512`).
>
> **Regras de medição (§P11):** microbenchs in-tree, iterações fixas,
> wait após CADA submit, `timeout` externo, `free -g` antes/depois,
> nunca dois runs pesados consecutivos sem folga (o drain da arena
> atrasa e o segundo run falha o vkAllocateMemory de ~79 GiB).

---

## 1. Custo de sincronização (tests/test_vk_microbench.c, N=101 mediana)

| Medição | Resultado |
|---|---|
| wait fast-path (timeline, sem submit) | 0.69 µs |
| submit+wait, 1 dispatch (engine path) | 33.3 µs (latência de turnaround) |
| dispatch com barreira, engine path (K=64) | 1.67 µs por dispatch |
| dispatch sem barreira, engine path (K=64) | 0.49 µs por dispatch |
| **barreira, engine path** | **1.18 µs** |
| dispatch com barreira, replay (K=64) | 1.55 µs por dispatch |
| dispatch sem barreira, replay (K=64) | 0.49 µs por dispatch |
| **barreira, GPU-only (replay)** | **1.06 µs** |

**Conclusão:** a estimativa da auditoria #2 (10-30 µs/barreira) era
10-25× pessimista. 715 barreiras/token ≈ 0.8 ms de ~126 ms = **<1%**.
P2 (política de barreiras por dependência) foi **rebaixado** — o gap de
roofline não está na sincronização.

## 2. Teto real de banda DRAM (vk_mb_stream.comp, 1 GiB spans
driver-allocated — o caminho de memória real do backend)

| Padrão | Tempo | GB/s | % do teórico (115.2) |
|---|---|---|---|
| READ uvec4 (1 GiB, 1M threads) | 11.11 ms | **96.7** | 84% |
| COPY (1+1 GiB) | 24.91 ms | **86.2** | 75% |

**Conclusão:** o roofline do Phase 0 (~90-110 GB/s) se confirma no 760M.
O decode efetivo (~36-43 GB/s) está em **~40% do teto real** — o gap é
real e atacável, não é teto físico. (Nota: o primeiro microbench de
stream GPUVM-faultou — o array de somas de 64 KB foi apontado para os
últimos 4 KB do span; span dedicado resolveu. O harness de medição
também precisa de bounds checks!)

## 3. A/B de padrões de load (medidos no modelo real, seed 42, -n 8)

| Variante | Prefill t/s | Gen t/s | vs baseline | Veredito |
|---|---|---|---|---|
| **Baseline escalar (default)** | 8.93-8.99 | 7.79-7.94 | — | ✅ mantido |
| MoE AB (uvec4 janelas + vec4 x/mid) | 8.55-8.57 | 7.57-7.58 | ~3% pior | ❌ descartado |
| Q8_0 uvec4 janelas | 8.26-8.96* | 7.45-7.91* | ~6% pior | ❌ descartado |
| MoE LUT const-bank (P6.4) | 8.93 | 7.88 | neutro | ✅ mantido (código mais simples) |

\* o primeiro run do Q8_0 usou binário stale (wrapper antigo); o número
válido é 8.26/7.45 (com o print `Q8_0 matvec LOAD_MODE=1` confirmando).

**Conclusão:** no 760M os loads escalares de 1-2 B já coalescem bem no
L1; a ALU de extração das janelas uvec4 não é escondida em kernels
DRAM-bound. Os A/Bs ficam atrás de `DS4_VK_MOE_LOAD_MODE` /
`DS4_VK_Q8_LOAD_MODE` para o 780M (outro equilíbrio possível).

**Bugs reais encontrados pelo caminho (corretude, não perf):**
- Q2_K: máscaras de nibble das escalas ausentes na normalização (termo
  dall até 17× errado) — a "normalização" guardava o byte inteiro.
- sum6 vec4-mid: chunks carregados CONTÍGUOS em vez do layout STRIDED
  do caminho escalar (`mid[y4+32k..+8)`).
- Âncoras de janela na base do BLOCO (66 B ≡ 2 mod 16, 84 B ≡ 4 mod 16)
  em vez da base alinhada do expert — shift de 66·ibl / 84·ib. Invisível
  ao harness antigo (dados de peso periódicos por bloco) — o harness
  agora usa dados **dependentes do bloco**.
- Q8_0 janelas: avanço de janela `(ib-qb)*17` em vez de
  `((ib-qb)>>3)*17` → leitura 7× além da linha → GPUVM fault (pego pelo
  harness como end_commands falho).

## 4. Profile por estágio do decode (DS4_METAL_DECODE_STAGE_PROFILE=1,
token steady-state pos=15, EAGER — sem decode-graph replay)

**Total medido: 166.8 ms/token** (o steady-state replay normal é ~126
ms; o eager adiciona encode + ~21 ms de sync por estágio: ~15
estágios × 43 camadas × ~33 µs de submit+wait).

| Estágio | ms/token | % | GB/s efetivos (bytes estimados) |
|---|---|---|---|
| routed_moe | 36.5 | 21.9% | ~48 (50% do teto) |
| attn_output | 33.0 | 19.8% | ~35 (36%) |
| q_path | 21.6 | 12.9% | ~71 (**73%** — referência) |
| attn_inv_rope | 16.6 | 10.0% | ~11 (**11%** — anômalo) |
| attn_hc_pre | 10.4 | 6.3% | — |
| ffn_hc_pre | 10.1 | 6.0% | — |
| shared_gate_up | 10.0 | 6.0% | — |
| compressor_proj | 8.3 | 5.0% | — |
| shared_down | 6.5 | 3.9% | — |
| router | 3.8 | 2.3% | — |
| indexer_compressor_proj | 2.4 | 1.4% | — |
| compressor_update | 2.3 | 1.4% | — |
| kv_path | 1.9 | 1.2% | — |
| compressor_quantize | 1.0 | 0.6% | — |
| indexer_compressor_update | 1.0 | 0.6% | — |
| indexer_compressor_qat | 0.8 | 0.5% | — |
| norm/outros (~6 estágios) | ~0.5 | ~0.4% | — |

**Leituras:**
1. `q_path` (Q8_0 puro) a 73% do teto prova que o padrão de loads e o
   pipeline atingem ~70%+ — os kernels de dequant pesados (MoE,
   attn_output) ficam em 35-50% por ALU/ocupação, não por banda.
2. `attn_inv_rope` a ~11 GB/s é o caso mais anômalo — 10% do token a
   1/9 da banda. Suspeita: re-leitura de KV no flash-attn split-K
   (32 splits × KV) e/ou waves curtas demais (64 heads × splits).
3. MoE (36.5 ms) e attn_output (33 ms) juntos = 42% do token — os
   alvos seguintes depois do inv_rope.

**Bytes/token estimados (auditoria #2):** qkv ~40 MB, attn out ~26 MB,
MoE ~42 MB, shared ~26 MB, router ~9 MB, indexer ~8-16 MB por camada ×
43 ≈ 4.5-5.5 GB/token → a ~97 GB/s daria ~50-60 ms/token (~17-20 t/s)
se tudo rodasse no teto. Hoje: ~126 ms (7.9 t/s).

## 5. Condições e armadilhas (para não re-medir errado)

- O profile por estágio desqualifica os decode graphs (eager) — os
  números incluem encode + submit+wait por estágio. Para medir o
  steady-state real, use `DS4_VK_COUNT_DISPATCHES=1` (715 dispatches +
  715 barreiras por token em replay) e o t/s do run normal.
- Runs back-to-back sem folga falham com `vkAllocateMemory -2`
  (arena de ~79 GiB não cabe enquanto o drain do run anterior não
  termina). Aguardar `free -g` mostrar ~86-88 livres.
- Binário stale: `make vulkan` depois de mudar wrapper/shaders — o
  harness rebuilda o ds4_vulkan.o compartilhado, mas os binários
  principais não (o primeiro run do Q8_0 mediu o wrapper antigo).
- O harness de paridade é a garantia: 1577/1577 (1478 + 99 checks do
  A/B Q8_0). Rodar SEMPRE após mudar shaders.
- dmesg não é legível sem root neste box; GPUVM faults aparecem como
  `CS has been cancelled` / `VK_ERROR_DEVICE_LOST` no stderr.

## 7. Investigação do attn_inv_rope (2026-08-13, tarde) — FIX APLICADO

**Sintoma:** estágio attn_inv_rope = 16.6 ms/token (10%) a ~11 GB/s.

**Isolamento no microbench (geometria real: 64 heads, 12 keys, HD=512,
ring f32):**

| Variante | Tempo | GB/s |
|---|---|---|
| split grid (64, 32) fixo — o original | 322 µs | 9.8 |
| split grid (64, 1) = ceil(n_keys/32) | 104 µs | 30 |
| split grid (64, 32) @ 512 keys (todas úteis) | 838 µs / 134 MB | 160 (L2) |

**Causa raiz:** o split despachava o grid fixo (n_head, 32) — a geometria
do template Metal NSG=1 — mas o loop do kernel cobre qualquer n_keys
(`ic0 = iwg; ic0 += 32`). Para n_keys=12-128 (o decode real), só 1-4 das
32 waves por head trabalham; as outras 1984 de 2048 waves por camada
eram overhead puro de launch (2/3 do tempo do estágio!). Com waves
úteis o kernel atinge 160 GB/s (L2) — ele é eficiente quando ocupado.

**Fix (commit `0be70da`):** grid = (n_head, ceil(n_keys/32)); o reduce
recebe n_splits e trata lanes ≥ n_splits como partials vazios (M =
-FLT_MAX/2, S = 0) — slots de scratch stale nunca corrompem o merge.

**Resultado no modelo real (c=512, seed 42, 8 tokens, saída idêntica):**
- geração **7.88 → 8.38 t/s (+6.3%)**; c=1024: 8.42 t/s
- attn_inv_rope **16.6 → 7.9 ms/token** (−8.7 ms); total eager 166.8 →
  157.0 ms
- paridade 1577/1577 (todos os casos flash attn, incl. 2176 keys e
  masked comp)

**Restante no estágio (~7.9 ms):** split 104 µs × 43 ≈ 4.5 ms + reduce
~33 µs × 43 ≈ 1.4 ms + rope + sync. O próximo ganho ali seria o
staging f32→f16 do KV como o Metal faz (o Vulkan lê f32 do ring e
converte com f16r manual — 2× o tráfego de K/V + ~80 ops ALU por
chunk); custa um kernel de staging + mudança de layout, não feito.

### 7.1 — continuação: staging f16 do KV (commit `aa3b1e7`) — FEITO

O staging foi implementado (`vk_kv_stage_f16.comp` + split lendo
f16vec4 do buffer staged + wrapper com dispatch de staging e scratch
dedicado com retire policy). O RNE é mantido no staging (os valores do
ring já são f16-exatos no modelo; o RNE preserva a paridade do harness
com f32 arbitrário). Microbench (64h × 12k): split 104.5 → 67.7 µs;
512-key: 838 → 484 µs (277 GB/s L2). Modelo real: gen 8.38 → 8.43 t/s;
attn_inv_rope 7.9 → 6.3 ms/token.

**Resultado final da investigação do attn_inv_rope:** 16.6 → 6.3
ms/token (−10.3 ms), geração 7.88 → 8.43 t/s (+7% total), saída
idêntica, paridade 1577/1577.

**Lições da investigação:** (1) grids fixos com waves mortas são custo
real de launch — dimensione o grid pelo trabalho; (2) o microbench com
a geometria real isolou cada estágio em minutos, sem run do modelo;
(3) o harness de paridade validou cada mudança (todos os n_keys);
(4) staging de formato (f32→f16) paga quando o kernel converte o mesmo
dado 2× (K e V) com ALU manual.

### 7.2 — attn_output investigado: NÃO é ineficiente (2026-08-13)

Isolado no microbench com os shapes reais: out_a (8×1024×1024 groups)
134.9 µs (66.3 GB/s), out_b (8192×4096) 406.7 µs (87.8 GB/s), hc_expand
matvec (4096×4096) ~220 µs (~80 GB/s) → estágio ≈ 762 µs/camada ≈ 32.8
ms/token a **~82 GB/s (85% do roofline)** — bate com os 33 ms do
profile. O estágio é banda-bound legítimo (2.7 GB de Q8_0/token); os
kernels Q8_0 estão 66-88 GB/s. Sem gordura fácil. (O out_a a 66 GB/s
com linhas de 1088 B é o menos eficiente, mas fundir com o out_b é
impossível — dependência de dados.)

### 7.3 — MoE investigado: ALU-bound estrutural (2026-08-13)

Isolado no microbench (6 slots, shapes reais): pair 583 µs (44.5 GB/s),
sum6 182 µs (45.7 GB/s) → ~31 ms/token. Os 45-48 GB/s vs 66-88 dos
Q8_0 são esperados: IQ2_XXS tem 0.26 B/valor vs 1.06 B/valor do Q8_0
(4× menos bytes por MAC com ALU de dequant similar) — o kernel é
ALU/latência-bound por construção do formato, não por padrão de load
(os A/Bs uvec4/LUT confirmaram). Ocupação já é máxima (32 waves/CU).
Sem gordura fácil — o formato 2-bit custa ALU, ponto.

**Onde o tempo do token está agora (steady-state ~117-126 ms):**
routed_moe 36.5 (ALU do 2-bit), attn_output 33 (banda Q8_0 legítima),
q_path 21.6 (banda), hc_pre ×2 20.5, shared 16.5, compressor ~13,
attn_inv_rope 6.3, router 3.8. Os próximos ganhos reais exigem
redesign (GEMM tiled/coopmat no prefill, fusões de estágio), não
micro-tuning de kernels.

## 8. Estado dos itens da Fase 5 (plano §4)

| Item | Status |
|---|---|
| Microbench de barreira (P11) | ✅ feito — 1.1 µs, P2 rebaixado |
| Roofline de banda (Phase 0 re-medido no 760M) | ✅ 96.7/86.2 GB/s |
| A/B uvec4 vs scalar (P6.1/P6.2/P6.3) | ✅ medido — escalar vence |
| LUT const-bank (P6.4) | ✅ medido — neutro, mantido |
| Wave32 audit | ✅ (auditoria #3 — pipelines wave32) |
| Split-K grid sizing (attn_inv_rope) | ✅ **+6.3% gen** (7.88 → 8.38 t/s) |
| Barreiras por dependência (P2) | ⏸️ rebaixado (<1%) |
| Coopmat prefill (P6.6) | ⏳ pendente |
| Pipeline-cache warmup | ⏳ pendente |
| Hugepage on/off + GTT/TLB | ⏳ pendente (spans driver-allocated — TTM) |
| Prefill frontier 8192 | ⏳ pendente (~20 min fresh prefill) |
| KV staging f32→f16 (attn_inv_rope restante) | ⏳ pendente (~7.9 ms → ~4 ms?) |
| attn_output 35 GB/s / MoE 48 GB/s | ⏳ pendente |

## 9. OT-0 diagnostics + OT-3 MoE ALU (2026-08-13, noite — commits 406aa21, ...)

### 9.1 OT-0.1 — subgroup probe (fecha §7.5f#1): POLÍTICA HONRADA

Shader de 10 linhas (`vk_mb_subgroup.comp`) escrito por uma pipeline do
caminho normal (`ds4_vk_pipeline_get`, `requiredSubgroupSize=32`),
dispatch no init, readback via timeline wait. Resultado no 760M:

    device subgroup 64, pipelines subgroup 32   (print do init)

=> o `requiredSubgroupSize=32` É honrado pelo RADV; os kernels rodam
wave32 desde sempre. OT-1 = no-op (como estimado). Harness de paridade
agora ASSERTA `pipeline_subgroup_size == 32` (1579 -> 1579 checks; +2).

### 9.2 OT-0.2 — dump de registradores (VK_KHR_pipeline_executable_properties)

`DS4_VK_DUMP_REGS=1` (ou `--dump-regs`) no harness: 57 pipelines, todos
com stats RADV (VGPRs/SGPRs/spills/LDS/scratch). Verdicto:

- **Zero spills em TODOS os pipelines** (Spilled VGPRs=0, Spilled
  SGPRs=0). OT-2 = no-op.
- VGPR máx = 96 (`vk_moe_pair_swiglu`, `vk_attn_prefill`) — bem abaixo
  de 128; ninguém derruba waves.
- `vk_hc_split_sinkhorn`: Scratch=32768 — o caminho genérico tem
  `float c[256]` com indexação dinâmica. O modelo real roda HC=4 (o
  caminho float4 sem array) — alocação estática nunca executada, não é
  bug quente. Anotado para OT-4.3 (higiene).
- `vk_hc_split_weighted_sum_norm`: LDS=17408, 12 subgroups/SIMD — a
  suspeita do OT-4.3 ("16 KB LDS limita a 4 wg/CU") NÃO se confirma:
  cabem 12 waves/SIMD.

### 9.3 OT-0.3 — timestamps por dispatch (DS4_VK_TS=1)

`vkCmdWriteTimestamp2` em volta de cada dispatch (pool double-buffered,
leitura no retire do CB pendente, geração contra overlap de períodos;
stamp de início em ALL_COMMANDS — COMPUTE_SHADER atribuía o drain do
kernel anterior ao seguinte: um rms_norm de 1 us lia 94 us).

**Tabela steady-state por token (760M, eager, seed 42, c=512, token
pos 15; soma ~127 ms GPU):**

| Kernel | disp/token | µs médio | ms/token | nota |
|---|---|---|---|---|
| matvec_q8_0 (spv) | 216 | 194.6 | **42.0** | família Q8_0 (attn out_b, q_a, q_b, shared, hc_expand) — banda legítima 66-88 GB/s |
| moe_pair_swiglu | 43 | 545.4 | 23.45 | alvo do OT-3 |
| matvec_q8_0_groups | 43 | 353.1 | 15.2 | attn_output fundido |
| rms_norm | 131 | ~94 | 12.3 | skew de drain ANTES do fix; re-medir |
| matvec_f16 | 254 | 44.5 | 11.3 | |
| moe_sum6 | 43 | 256.4 | 11.0 | |
| shared_gate_up_swiglu | 43 | 176.7 | 7.6 | |
| flash_attn_reduce | 43 | 43.3 | 1.86 | |
| flash_attn_split | 43 | 28-34 | 1.2-1.5 | |
| hc_split_weighted_sum_norm | 86 | 5.2 | 0.44 | |
| router_finalize | 43 | 4.6 | 0.20 | |
| kv_fp8_store / rope_tail / hc_expand / qkv_rms_norm | ... | ... | ~0.7 | |

Leituras: (1) o perfil por estágio §4 escondia a família Q8_0: 42+15.2
= 57 ms/token (45%) em matvec Q8_0 puro — consistente com os 66-88
GB/s já medidos (banda legítima, sem gordura); (2) MoE pair+sum6 =
34.5 ms (27%) — o alvo do OT-3; (3) os kernels pequenos (hc_pre,
compressor, router, indexer) somam <2 ms — **as fusões do OT-4 não
têm o que ganhar** (o hc_pre de 20.5 ms do profile era maioritariamente
encode/submit do eager + drains, não GPU). (4) rms_norm 131× ficou
grande só pelo skew de drain; re-medir com o fix (esperado ~1-2 us).

### 9.4 OT-3 — MoE pair ALU (DS4_VK_MOE_LOAD_MODE=4, commit ...)

**Análise:** o plano previa 6->4 ops/elem via XOR de sinal; contas
mostram que a extração do bit de sinal por elemento custa o mesmo que
o select+mul atual (o espalhamento byte-a-byte falha por borrow entre
bytes adjacentes com sinais diferentes; XOR no float precisa de
shr+and+shl por elemento). O ganho real veio de:
1. `bitfieldExtract` (V_BFE_U32, 1 op) nos bytes dos LUTs de 64 bits
   divididos em metades de 32 bits (era shift64+and = 3 ops);
2. `#pragma unroll` nos loops l/j (as cadeias de select do gidx e as
   máscaras de sinal viram constantes).

Matemática bit-exata (mesmos bytes, mesma ordem de FMA). Registradores:
**VGPRs 96 -> 80, 12 waves/SIMD (era 10), code 15000 -> 13092, zero
spills**.

| Medição | scalar (0) | OT-3 (4) | delta |
|---|---|---|---|
| microbench pair 6x(4096x2048x2) | 581 µs | 487 µs | **-16.3%** |
| microbench pair+sum6 | 716.6 µs | 620.2 µs | **-13.4%** |
| modelo real gen (seed 42, -n 8) | 7.79-7.94 t/s | **8.78 t/s** | **+10.6%** |
| modelo real prefill | 8.93-9.0 t/s | 9.26 t/s | +3-4% |
| saída | — | idêntica | ✓ |

Paridade 1577 -> **1603/1603** (modo 4 coberto; modo 0 continua coberto
explicitamente). O modo 4 virou o DEFAULT (env 0-3 preservados para o
re-A/B no 780M, OT-6). Primeiro A/B do projeto que ganha do escalar —
os dois anteriores (uvec4, janelas Q8_0) perderam porque o gargalo era
ocupaão/latência; o OT-3 melhorou os DOIS (ops e ocupaão).

### 9.5 — Decomposição do PREFILL por kernel (OT-0.3 aplicado ao prefill)

`ds4-bench --ctx-start 1024 --gen-tokens 0` (prefill fresco de 1024
tokens, 6.75 t/s = 151.7 s wall; GPU 121.4 s), DS4_VK_TS=1 (após os
fixes 22675c2: pool 65536 pares, take sem gate de enabled, flush no
cleanup):

| Kernel | ms | % | leitura |
|---|---|---|---|
| vk_attn_prefill | 51159 (43 x 1.19 s) | 42.1% | K/V relido por (query, head): 1024 q x 64 h x ~640 keys x 2 KB = 84 GB/camada a ~70 GB/s — o alvo do OT-5.1 (tiling 16-32 queries corta o tráfego 16-32x via L2) |
| matvec_q8_0 | 44478 (302 x 147 ms) | 36.6% | pesos relidos por token A 96.6 GB/s (roofline!) — o alvo do OT-5.3 (GEMM tiled: pesos 1x por chunk) |
| matvec_q8_0_groups | 15433 | 12.7% | idem (attn_output fundido) |
| matvec_f16 | 9338 | 7.7% | projeções hc/compressor, mesmo padrão |
| todo o resto (rope 11062x, hc, indexer, topk, compressor, router) | ~1.5 | ~1% | — |

**Conclusão:** prefill = 91% em dois padrões de re-leitura (K/V por
query; pesos por token), ambos a ~70-97% do roofline quando medidos
por byte — não há kernel ineficiente; há TRÁFEGO em excesso. O
redesign OT-5.1 (attention tiled, ~32x menos tráfego K/V) + OT-5.3
(GEMM tiled, ~1024x menos tráfego de pesos) leva o prefill de 121 s
GPU para ~15-25 s (~6.75 -> ~25-35 t/s em prompts longos). Decode:
neutro.

### 9.7 — OT-5.1 tiled attention A/B: NÃO transferiu para o modelo real

`vk_attn_prefill_tiled.comp` (16 queries x 1 head por workgroup, 8
wave32, 2 queries/warp, K/V 1x por warp + reuso L2 entre as warps do
tile; bit-exato, 1671/1671 no harness). Microbench (64q, 512 keys,
sem modelo residente): **-22.5%** (19.1 -> 14.8 ms). Modelo real
(ds4-bench 1024 fresh, seed padrão): attention **-5.1%** (43 x 1.189 s
-> 43 x 1.130 s); prefill total **-1.8%** (151.7 -> 149.0 s wall;
GPU 121.4 -> 118.9 s). Descartado como A/B (mesmo veredito dos uvec4).

**Lições:** (1) o microbench SEM o modelo residente mede outro regime:
com 81 GiB residentes o kswapd reclaima constantemente (o desktop
sofre — timer atrasa, o usuário confirmou), a latência/banda DRAM
efetiva cai, e kernels que são banda-bound no microbench ficam
latency-bound no modelo real (o baseline attn mede 70 GB/s real vs
225 GB/s no microbench). A/Bs de banda precisam do modelo OU de
pressão de memória simulada; (2) o tiling reduziu o tráfego K/V
teórico 8-16x mas o tempo não caiu => o attention real NÃO é
banda-bound no modelo — é latência/ocupação (128 VGPRs -> 8
waves/SIMD vs 96/10 do baseline; o ILP por key é curto: K -> dot ->
reduce -> softmax -> O). O caminho para o prefill não é tiling puro;
as opções anotadas: (a) aumentar ILP com prefetch de K do key k+1
(double-buffer) e baixar VGPRs para 2 queries/warp com O em LDS;
(b) OT-5.3 (dense GEMM tiled) que ataca os matvecs (59.9 s = 49%,
roofline-bound de verdade); (c) medir o prefill com o reclaim sob
controle (vmstat si/so durante o run) antes de descartar qualquer
A/B de banda.

### 9.6 — Estado dos itens plan_ot.md (fim da sessão)

| Item | Estado |
|---|---|
| OT-0.1 probe subgroup | ✅ wave32 honrado (device 64, pipelines 32); assert no harness |
| OT-0.2 dump registradores | ✅ 57 pipelines, zero spills, máx 96 VGPR; OT-2 no-op |
| OT-0.3 timestamps | ✅ DS4_VK_TS=1 (decode + prefill); tabelas §9.3/§9.5 |
| OT-1 wave32 | ✅ no-op (política já honrada) |
| OT-2 VGPR/spill | ✅ no-op (sem spills) |
| OT-3 MoE ALU | ✅ **+10.6% gen** (8.78 t/s); default; commit 5989f6f |
| OT-4 fusões | ✅ fechado por evidência (hc_pre/compressor GPU <2 ms/token; os 20.5/13 ms do profile eram encode+sync do eager) |
| OT-5.1 attention prefill tiled | ⏳ desenhado (§9.5 + plan.md §7.9); ~30-60x no tráfego K/V |
| OT-5.2 MoE gather-GEMM | ⏳ depois do 5.1 |
| OT-5.3 dense GEMM tiled | ⏳ pesos 1x por chunk (~1024x menos tráfego) |
| OT-6 780M | ⏳ re-A/B com envs preservados |

### 9.8 — OT-5.3 token-tiled Q8_0 GEMM: DEFAULT, prefill +28-32%

`vk_matvec_q8_0_tiled.comp` (v2: 1 wave por (2 rows, 32 tokens); lane
mantém os 8 qs + d das 2 rows em registers, reusa para 32 tokens;
x vec4 carregado 1x por iteração e compartilhado pelas 2 rows). O
baseline (row, token) relia cada row de pesos 1x por token (medido a
104 GB/s = roofline, mas 36.5 GB por dispatch de q_b!). Bit-exato
(mesma ordem por lane, mesmo subgroupAdd); 112 VGPRs, 9 waves/SIMD,
zero spills.

| Medição | baseline | tiled | delta |
|---|---|---|---|
| microbench q_b 1024x32768 x1024tok | 350 ms | 90 ms | -74% |
| microbench shared 4096x2048 x1024tok | 91 ms | 22 ms | -76% |
| ds4-bench 1024 fresh (wall) | 151.7 s | 118.7 s | **+27.8%** (6.75 -> 8.63 t/s) |
| ds4 ubatch 1729 tok (prefill t/s) | 7.53 | 9.96 | **+32%** |
| geração (seed 42, -n 8) | 7.75 | 7.73 | idêntica (tokens iguais) |

GPU real do prefill 1024 (TS, nomes compostos incluidos — o agregado
antigo perdia moe_pair/sum6 por causa dos espaços nos nomes):
baseline ~156 s -> 118.8 s. Decomposição nova: attn_prefill 51.2 s
(43% — agora o maior item), moe pair+sum6 30.4 s (26%, OT-3 ja
aplicado), groups (out_a) 15.5 s (13%), matvec_f16 9.4 s (8%),
matvec_q8_0_tiled 11.3 s (9.5%, era 44.5).

Paridade 1752/1752 (casos 32/64/33 tokens + shapes reais q_a/q_b/
out_b/shared; env=0 cobre o baseline explicitamente). DEFAULT para
n_tok >= 32 (decode n_tok=1 nao e afetado); DS4_VK_Q8_TILED=0 forca o
baseline. Commit 62ee072 + flip (d632f03? nao — 62ee072 + seguinte).

### 9.9 — OT-5.2 MoE LDS (pair+sum6): VEREDITO — NÃO transfere (2026-08-14)

Build fix + cleanup + parity em plan.md §7.10. Números do A/B:

| Geometria | kernel | ms | GB/s | delta |
|---|---|---|---|---|
| decode (1 tok) | pair scalar | 0.582 | 44.6 | — |
| decode (1 tok) | pair LS | 7.482 | 3.5 | +1186% |
| decode (1 tok) | sum6 scalar | 0.181 | 45.8 | — |
| decode (1 tok) | sum6 LS | 2.344 | 3.5 | +1198% |
| prefill (64 tok) | pair scalar | 34.1 | 96.0 | — |
| prefill (64 tok) | pair LS | 211.7 | 7.9 | +521% |
| prefill (64 tok) | sum6 scalar | 8.1 | (tráfego real) | — |
| prefill (64 tok) | sum6 LS | 81.1 | 6.8 | +906% |

Modelo real (ds4-bench 1024 fresh, DS4_VK_MOE_LS=1): **prefill 3.24
t/s vs 11.19 baseline = 3.45× REGRESSION**. Causa: 16-32 KB LDS por
workgroup derruba a ocupação (2-4 wg/CU) e o footprint de pesos de
~1 MB/workgroup é latency-bound com poucas waves para esconder.

Veredito: scalar continua DEFAULT; LS atrás de DS4_VK_MOE_LS=1
(correto, parity 1763/1763 com LS) para re-A/B no 780M. Redesign de
salvamento (workgroups 1024 thr, ou 2 slots em LDS) adiado.

### 9.10 — Decode-graph cache em camadas reais: replay NÃO paga; default flipado OFF (2026-08-14)

`./ds4 --cuda -m ds4flash.gguf -p "Hello there" -n N --seed 42 -c 512`,
um run por medição (DG on = default antigo; DG off = DS4_VK_DECODE_GRAPHS=0):

| Run | DG on | DG off (eager) | delta |
|---|---|---|---|
| -n 8 | prefill 9.28 / gen 8.78 | prefill 9.29 / gen 8.89 | eager +1.2% |
| -n 16 | prefill 9.29 / gen 8.20 | prefill 9.29 / gen 8.29 | eager +1.1% |

Captures/replays (-n 8): 166 captures, 249 replays (83 ilhas em
steady-state, hits até 2); (-n 16): 913 replays (hits até 6). Saída
idêntica nos 4 runs (bit-exact). Causa: eager já esconde o encode de
CPU (token GPU-bound ~114 ms); o replay adiciona ~172 submits/token
que serializam o stream em bolhas. Consistente com §7.6/§7.7.

Ação: DS4_VK_DECODE_GRAPHS default = OFF; =1 re-habilita (máquina de
estados coberta pelo harness, 1766/1766).

### 9.11 — P6.6 coopmat probe (2026-08-14): MFMA 5.7x no ALU puro, sem alvo de integração

`test_vk_microbench` M10: f16 16x16x16 coopmat (VK_KHR_cooperative_matrix
rev 2, RADV gfx11 Mesa 26.1.3) vs FMA scalar, 2048 wg x 256 iters,
tile fixo por wg (L1 quente), A=B=1 -> C=16.0 (f16 0x4C00, checksum ok):

| kernel | ms | GFLOP/s |
|---|---|---|
| coopmat | 1.554 | 2764 |
| FMA baseline | 8.871 | 484 |
| ratio | | 5.7x |

Com tiles frios (ring it*64) ambos ficam DRAM-bound (~108 GB/s):
coopmat 904 vs FMA 484 GFLOP/s (1.87x) — o probe frio mostrou 0x4C00
que a expectativa errada 0x4180 (=2.75) marcou como fail; corrigida.

Veredito: hardware MFMA real e rápido; atenção prefill é
bandwidth-bound (K/V relidos), MoE é dequant-ALU-bound (f16 tiles
4x tráfego), Q8_0 é banda — sem alvo de integração sem redesign de
tráfego primeiro. P6.6 fecha por evidência; shaders ficam in-tree.

### 9.12 — Pipeline-cache warmup (2026-08-14): implementado, sem ganho mensurável no RADV

Antes: cache criado vazio e nunca salvo. Agora: load no init
(DS4_VK_PCACHE / XDG_CACHE_HOME / HOME/.cache, stale -> rebuild) e save
atômico no shutdown (205 KB no run real).

A/B real (prompt_mid 1729 tok, -c 4096, seed 42):
frio: prefill 12.49 t/s, gen 7.83, wall 2m53.4s
quente (cache 205 KB): prefill 12.48 t/s, gen 7.85, wall 2m53.2s
Saida identica. RADV compila as 57 pipelines em <1 s do prefill de
~138 s (GPU-bound) — sem efeito mensuravel; mantido como higiene.

### 9.13 — Crash 2026-08-14 12:13 + hugepage on/off: ITEM FECHADO (no-op nesta box)

**Crash report (a sessao que levou a tela abaixo):** apos o 9.12, a sessao
adicionou o switch `DS4_VK_NO_HUGE` em `ds4_vk_host_alloc` (A/B hugepage,
plan.md §7.5f) e recompilou ds4/ds4-bench/microbench (11:55). Rodou
`ds4-bench` (run pesado, arena ~79 GiB) que terminou ~12:10 com warning
`amdgpu: VM memory stats for proc ds4-bench ... non-zero when fini` (drain
incompleto), e logo em seguida `ds4_test` (outro arena ~79 GiB). 12:13:17:
`amdgpu: *ERROR* Not enough memory for command submission!` x2 (TTM/GTT
exausto — 2 arenas em demanda numa box de 91 GiB) -> libgallium abortou
dentro do Xorg (core dump) -> sessao de display morreu -> lightdm
reiniciou. Kernel intacto, zero oops, zero swap. **Causa raiz: violacao
da regra §7.6/§7.7 ("nunca dois runs pesados back-to-back; free -g >= 86-88
entre runs").** E o run em si nao tinha o que medir (veredito abaixo).

**Veredito hugepage on/off (fecha §7.5f#2):** o A/B e NO-OP nesta box:
1. Desde §7.2g toda memoria pesada (arena do modelo, KV, tensores) e
   driver-allocated TTM (`ds4_vk_span_alloc` -> vkAllocateMemory) — nao
   passa por `ds4_vk_host_alloc` de forma alguma.
2. O unico usuario de `ds4_vk_host_alloc` e o `ds4_vk_span_import`
   (userptr), dormente desde §7.2g.
3. `vm.nr_hugepages = 0` nesta box -> o MAP_HUGETLB do switch falha sempre
   e ambos os ramos caem no fallback 4 KiB.
Microbench A/B (11:55+12:20, M5 stream 1 GiB): default 97.5 GB/s READ /
84.8 COPY vs DS4_VK_NO_HUGE=1 98.1 / 85.3 — identicos (ruido). O switch
fica in-tree (inofensivo; util apenas numa box 780M com nr_hugepages
reservado E se o path userptr voltar a ser usado). O item plan.md §2.1
"hugepage-arena upgrade" ja estava superseded pelo §7.2g — registro
definitivo aqui.

**Seguimento (mesma sessao):** a regra virou enforcement EM CODIGO: a
arena do modelo agora e recusada quando MemAvailable < modelo + 1 GiB
(so o caso fisicamente impossivel — o envelope legitimo de ~90 GiB
usados, modelo + KV 131k, passa; ha warning nao-bloqueante quando a
margem e < modelo + 4 GiB). `DS4_VK_SKIP_MEM_GATE=1` contorna (perigo).
Local: `ds4_vk_model_arena_ensure_impl` em vulkan/vk_mem.c, apos o
check de idempotencia (re-registros no mesmo processo nao re-checkam).
Regra tambem gravada em AGENT.md (Safety) e no topo do plan.md
(bloco MACHINE SAFETY RULES) para as proximas sessoes.

### 9.14 — Prefill frontiers 1024-8192 completo + GTT aperture via sysfs (2026-08-14)

Fechou o item adiado (§7.5f#2 "prefill frontier 8192"). Um run
`ds4-bench --cuda -m ds4flash.gguf --prompt-file tests/long_context_story_prompt.txt
--ctx-start 1024 --ctx-max 8192 --step-incr 1024 --gen-tokens 0`, seed 42,
box descansada (gate de arena passou: MemAvailable 88.4 GiB), 0 erros,
drain total ao final (GTT 0.2 GB, free 86-88).

| frontier | prefill t/s |
|---|---|
| 1024 | 11.20 |
| 2048 | 10.09 |
| 3072 | 13.52 |
| 4096 | 13.42 |
| 5120 | 13.32 |
| 6144 | 13.22 |
| 7168 | 13.12 |
| 8192 | **13.03** |

vs o run pre-OT-5.3 (6.57/5.98/7.82/7.78/7.74/7.70 em 1024..6144): o
GEMM token-tiled + attention coalescida quase dobrou o prefill em todas
as fronteiras. O dip em 2048 persiste (era 5.98, agora 10.09 — ambos os
pontos baixos): hipotese = transicao do compressor ratio-4 -> ratio-128
mais os 4 chunks de prefill (512) com estado de pool a re-jogar; nao
investigado (nao e regressao vs vizinhos, e o valor absoluto subiu).

**GTT aperture / TLB counters (fecha o item §7.5f#2):** contadores via
sysfs, sem root: `mem_info_gtt_total` = 94.5 GiB (aperture dos boot
params), `mem_info_gtt_used` pico **89.8 GiB** durante o run (arena
80.76 + KV 131k-class + scratch) — a aperture cobre o pior caso (~90
GiB) com ~5 GiB de folga; **nenhuma mudanca de boot param necessaria**.
`mem_info_vram_total` = 2 GiB (carveout UMA, quase ocioso). Estatisticas
de page-table/TLB finas exigem root (`/sys/kernel/debug/dri/*/amdgpu_gtt`)
— documentado, nao bloqueia nada.
