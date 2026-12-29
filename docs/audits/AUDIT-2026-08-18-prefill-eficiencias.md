# AUDIT — Eficiência do prefill (prompt ~350 tok) no par TP-EP + avaliação das propostas ROWLISTS / SMALLN / Sparse-Attention

> **Trigger:** medição do usuário no par (2 nós, TP-EP **65/35**, `-c 32768`,
> DDR5-8000 nos dois nós): prompt de ~350 tokens processa a **no máximo
> ~15 t/s** — funcionalmente correto (saída == solo, gates F1 `sync=0`),
> mas o prompt processing não escala. Este audit decompõe onde o tempo do
> prefill vai, cataloga as ineficiências (solo + par), avalia a viabilidade
> e o ganho das três propostas apresentadas (MoE Pointer Pre-pass/ROWLISTS,
> Micro-Batch Hardcoding/SMALLN, Sparse-Attention Early Exit) e propõe as
> modificações GLSL concretas para ROWLISTS e Sparse-Attention.
> **Nenhuma linha de código foi alterada** — decisão por evidência, como o
> projeto manda. Os números marcados **[medido]** vêm de runs documentados;
> os marcados **[estimado]** são modelo a validar no P0.

---

## 0. TL;DR

| # | Achado | Magnitude | Veredito |
|---|---|---|---|
| I0 | O par entrega ~1.06× o solo do nó lento (15 vs 14.18 t/s) enquanto o modelo de trabalho por rank daria teto ~1.4-1.5×; **há ~30-40% do chunk não atribuídos** | ~30-40% | **P0: medir o par** (TS + gate trace) antes de qualquer código |
| I1 | **MoE prefill re-streama os pesos do expert por (token,slot)** — sem dedup entre tokens: 2100 slots × 7.08 MB × 43 camadas = **638 GB/chunk** a 350 tok | ~40% do chunk | **ROWLISTS v2 (expert-major)** é a correção — é a proposta do usuário, estendida. Ganho estimado +15-25% prefill |
| I2 | No par, o **denso (Q8_0/f16) é replicado**: row-split divide o compute, mas o GEMM é weight-bound a M pequeno → cada rank streama o set denso inteiro por chunk | limita o teto do par | k-split/out-split no prefill (maquinário do decode já existe: `vk_matvec_q8_0_kslice`, `test_kslice`) |
| I3 | **`matmul_f16` sem tiling**: grid `(out_dim, n_tok)` — pesos relidos por token (o mesmo padrão que o OT-5.3 corrigiu no Q8_0) | ~8% solo @1024 | tile f16 (cópia do OT-5.3): −60-75% do estágio |
| I4 | **Comp-KV em f32 no Linux** (`DS4_GPU_ATTN_COMP_CACHE_F16=0`, ds4.c:14963) — 2× o tráfego do Metal | 0% a 350 tok; cresce com ctx | staging f16 / cache f16 como o Metal |
| — | **ROWLISTS v1 como proposto** (lista densa de BDAs p/ eliminar "divergência SALU") | ~0.2-1% | **premissa não se aplica**: não há divergência SALU nos kernels atuais (branches uniformes por workgroup). Implementar a **v2 expert-major** (mesmo pre-pass, grouping por expert) |
| — | **SMALLN** (spec-const n_tok=1/8 unrolled) | ≤1-3% decode; **0% prefill** | viável (infra de spec-const existe), prioridade baixa; só ganha relevância com DSpark/draft-batch |
| — | **Sparse-Attention Early Exit** | 2-6% prefill [estimado], mais em ctx longo | implementável com **bound de erro provável** (τ vs running max); não bit-exato (política de tolerância); A/B obrigatório — atenção é latency-bound (§9.7) e cortar bytes sozinho já falhou uma vez |

---

## 1. Contexto e medições de referência

**Cenário medido pelo usuário (par):** prompt ~350 tokens, TP-EP 65/35
(líder 65% dos experts), `-c 32768`, DDR5-8000 nos dois nós, transporte
RDMA-RC (proto v8, `sync=0`). Resultado: prefill ≤ ~15 t/s.

**Âncoras documentadas [medido]:**

| Run | t/s prefill | Fonte |
|---|---|---|
| Solo 760M/DDR5-7200, 348 tok | **14.18** | AUDIT-2026-08-17-rdma-rc-vs-tcp-latency §3.2 |
| Solo 760M, frontiers 1024/4096/8192 | 11.20 / 13.42 / 13.03 | MEASUREMENTS §9.14 |
| Par 60/40 RC, decode | 11.33 (gen) | HANDOFF-2026-08-18 |
| **Par 65/35, 350 tok, c=32768, DDR5-8000** | **≤15 [usuário]** | este audit |

Nota: os docs registram o box líder como 760M/**DDR5-7200**; o usuário
reporta **DDR5-8000 nos dois nós** (upgrade?). Confirmar com
`sudo dmidecode -t memory` — muda o roofline (~96.7 GB/s medido no 760M/7200;
DDR5-8000 ⇒ teórico 128 GB/s, real ~105-110 esperado) e as conclusões de
banda. Pendência P0-j.

**Decomposição do prefill solo a 1024 tokens [medido, MEASUREMENTS §9.5/§9.8]**
(GPU 118.8 s, pós-OT-5.3): `vk_attn_prefill` 43%, MoE pair+sum6 26%,
`groups` (out_a) 13%, `matvec_q8_0_tiled` 9.5%, `matvec_f16` 8%, resto ~1%.

**Leis de escala por componente num chunk único de n_tok tokens:**

| Componente | Lei | A 350 tok [estimado] |
|---|---|---|
| attn_prefill | ∝ n_q × n_keys_médio (≈ quadrático no prompt) | 43% → ~6 s (~25%) |
| MoE pair+sum6 | ∝ n_tok (pesos re-lidos por (token,slot), §2 abaixo) | 26% → ~10 s (~40%) |
| Q8 tiled/groups | pesos ~1×/tile-32 + x re-lido por row-group (quase-plano + termo linear fraco) | 22.5% → ~8-11 s (~35%) |
| matvec_f16 | ∝ n_tok (grid (out_dim, n_tok), pesos por token) | 8% → ~3 s (~12%) |

⚠️ Prompt curto muda o ranking vs o perfil de 1024: **a atenção encolhe
quadraticamente e o MoE/denso passam a dominar**. A tabela acima é modelo —
o P0 (§7) fecha os números reais a 350 tokens com `DS4_VK_TS=1`.

---

## 2. Onde o tempo do prefill vai — mecanica por kernel

### 2.1 MoE (o maior item em prompt curto): re-stream por (token,slot)

`vk_moe_pair_swiglu_ot3.comp` (grid `(row_groups=256, n_tokens, n_expert=6)`)
e `vk_moe_sum6.comp` (grid `(row_groups=512, n_tokens, 1)` com loop de slots
interno) resolvem o expert **in-kernel** a partir de `selected` (variante
`_id_` do Metal — sem readback, sem tabela de endereços no host). Porém:
**cada (token,slot) streama integralmente as linhas do expert selecionado**
(gate+up 4.33 MB + down 2.75 MB = 7.08 MB/expert/camada). Não há dedup entre
tokens: dois tokens que escolhem o mesmo expert re-leem o expert da DRAM (a
iteração é token-major e o working set por expert, 7 MB, não cabe no L2 de
~2 MB do gfx1103).

- Tráfego por chunk a 350 tok: 350×6×7.08 MB = **14.9 GB/camada × 43 =
  638 GB** → a ~97 GB/s ≈ 6.6 s [consistente com os 26% medidos a 1024].
- Distinct experts ≈ 256·(1−e^(−350·6/256)) ≈ 256 — o tráfego *mínimo*
  (leitura única por expert) seria 256×7.08 = 1.81 GB/camada = 78 GB/chunk:
  **~8× de folga**. É exatamente a ineficiência que o ROWLISTS v2 (§5.1)
  ataca.
- No par, cada rank faz isso só sobre o seu shard (65/35), mas o líder
  (65%) carrega 9.7 GB/camada — o maior termo do seu chunk.

### 2.2 Atenção prefill: 1 wave/(query,head), K/V re-lido por query

`vk_attn_prefill.comp` (grid `(n_q, n_head)`): cada wave varre TODAS as
keys serialmente (online softmax). O V-load já é pulado por key mascarada
(`if (score > -1.0e30f)`). O tiling OT-5.1 (`vk_attn_prefill_tiled.comp`,
16q×1h, bit-exato) **cortou o tráfego 8-16× e não moveu o tempo** (−1.8%)
porque no regime modelo-real o kernel é **latência/ocupação-bound**, não
banda (MEASUREMENTS §9.7 — lições documentadas). A 350 tok a atenção é
~25% [estimado]; a 1024+ volta a ser o #1 (43%).

### 2.3 Denso Q8_0 (tiled OT-5.3) e f16 (NÃO tiled)

- `vk_matvec_q8_0_tiled.comp`: 1 wave/(2 rows, 32 tokens) — pesos lidos
  ~1× por tile de 32 tokens (o fix do OT-5.3, −74% no microbench). O
  re-stream residual é 1×/32-tokens + re-leitura de x por row-group.
- **`ds4_gpu_matmul_f16_tensor` (ds4_vulkan.c:2084) despacha grid
  `(out_dim, n_tok)`** — o f16 (projeções hc/compressor) **relê os pesos
  por token**, o padrão exato que o OT-5.3 eliminou no Q8_0. A 1024 tok
  custou 9.4 s medidos (8%). Um tile f16 análogo ao Q8 (mesma matemática
  por lane, uint64 half-quad loads) corta o estágio ~3-5×.

### 2.4 Comp-KV f32 no Linux

`DS4_GPU_ATTN_COMP_CACHE_F16=0` fora da Apple (ds4.c:14963): as linhas
comprimidas são f32 e o shader consome com `f16r` (flag COMP_F16 existe,
não usada no Linux). Em contexto longo (o par roda `-c 32768`; extensão de
checkpoint/ratio-128) isso dobra o tráfego de K/V comprimido da atenção vs
o Metal. Irrelevante a 350 tok (primeiro chunk quase não tem comp rows),
cresce linearmente com o contexto.

---

## 3. Anatomia do prefill no par (o que divide, o que replica, gates)

Do código (`metal_graph_encode_layer_attention_batch` /
`_ffn_batch`, ds4.c:28206/29608) para `tp_world==2` e chunk ≥ 32 tokens
(350 tok = 1 chunk; `DS4_CUDA_TP_DEFAULT_PREFILL_CHUNK=2048`):

| Estágio | Divisão no par | Tráfego de pesos por rank |
|---|---|---|
| Atenção (K/V re-read) | **row-split de queries** (tp_row0/tp_rows) | ~0.5× solo |
| q_a/q_b, out_a/out_b, shared (Q8_0), f16 | **row-split de linhas/tokens** (views `tp_q`, `tp_ffn_x`…) | **~1.0× solo** — GEMM é weight-bound: os pesos são streamados integrais por rank por chunk independente do nº de linhas |
| MoE roteado | **expert-split** (tp_base/tp_count nos shaders) | 0.65× / 0.35× (re-stream por (token,slot) de §2.1 dentro do shard) |
| Router, HC, norms, compressor, indexer | replicado | ~1-2% |
| Gates | **2/camada** (ATTN troca meia-matriz 2.9 MB; FFN all-reduce 5.7 MB) | 370 MB/chunk ≈ 125-160 ms de fio + ~2-4 ms fixos/gate ⇒ ~1-1.5% |

**Modelo de teto do par a 350 tok [estimado]:**
t_rank ≈ 0.5·attn + f·moe + ~1.0·(denso Q8) + 0.5·f16 + gates ⇒ líder
(760M?, f=0.65) ≈ 65-70% do chunk solo ⇒ **teto ~1.4-1.5× o solo do nó
lento** (~20-22 t/s). Medido: 15 t/s ≈ 1.06× do solo 760M/7200 —
**~30-40% do chunk não são explicados pelo modelo de trabalho** ⇒ I0/P0.

Candidatos do gap (a medir no P0, em ordem de suspeita):
1. **Serialização por camada**: TP força split de commands por camada
   (§7.23-3.1c) + `big_gate_wait` no caminho crítico ⇒ o exchange e o
   encode da camada k+1 não sobrepõem o GPU da camada k (86 pontos de
   barreira/chunk);
2. **Desequilíbrio por estágio** em nós assimétricos: o lockstep é
   `max(líder, worker)` **por estágio de cada camada** (2 gates), não por
   chunk — nós de GPU/memória diferentes + 65/35 amplificam cada espera;
3. **kswapd/reclaim no worker** (48 GB?): shard 35% (25.4 GiB) + denso
   8.19 + KV@32768 (~1-1.6 GiB replicado) + desktop ≈ 36-38 GiB — se o
   worker ainda é 48 GB, há pressão de reclaim durante o chunk (o líder
   fica ocioso esperando);
4. **Skew de pipeline-compile** no worker (cache 4× menor, §7.22 —
   mitigado pelo warm-up de init `e0ae8b0`, confirmar no log);
5. Custo real do arrival-spin/release por gate (granularidade ~8 µs/probe).

---

## 4. Catálogo de ineficiências (ranqueado)

| ID | Ineficiência | Onde | Magnitude [base] | Correção |
|---|---|---|---|---|
| **I1** | MoE re-stream por (token,slot) — 638 GB/chunk a 350 tok | `vk_moe_pair_swiglu_ot3.comp`, `vk_moe_sum6.comp` | ~40% do chunk [modelo §2.1] | **ROWLISTS v2 expert-major** (§5.1, GLSL §6.1-6.3) |
| **I0** | Gap par×modelo não atribuído (~30-40%) | par, gates/lockstep/encode | até ~7 t/s no par | **P0 medir** (§7); depois dos candidates §3 |
| **I2** | Denso replicado no par (row-split não corta pesos) | encode batch TP | teto do par 1.4-1.5× → ~1.7-1.8× com k-split | estender kslice/out-split (decode já tem: `vk_matvec_q8_0_kslice.comp`, `attention_output_q8_tp`, `tests/test_kslice.c`) para o path batch; combine pega carona no gate FFN existente |
| **I3** | `matmul_f16` sem tiling (pesos por token) | ds4_vulkan.c:2084, `vk_matvec_f16.comp` | ~8% solo @1024 | tile f16 (espelho do OT-5.3) |
| **I5** | Atenção 1 wave/(q,head), K/V re-lido; tiled não transferiu (latency-bound) | `vk_attn_prefill.comp` | 25%→43% conforme ctx | Sparse-Attention early-exit (§5.3) + re-A/B tiled no HW novo (OT-6); coopmat 5.7× ALU espera um redesign de tráfego (§7.12) |
| **I4** | Comp-KV f32 (2× vs Metal) | ds4.c:14963, shader flags | 0% a 350 tok; cresce com ctx | cache/staging f16 (o shader já tem COMP_F16) |
| **I6** | Dead workgroups do pair-MoE no rank não-dono: worker@65/35 lança 537.600 WGs/camada e 65% morrem no filtro tp (custa ~0.5-1 µs cada: load do id + latência) | `vk_moe_pair_swiglu_ot3.comp` (early return) | ~0 no crítico a 65/35; ~0.5-1% a 50/50 | eliminado por construção no ROWLISTS v2 (só entries owned entram na lista) |
| **I7** | Gate payload+fio: 370 MB/chunk, 86 gates | ds4_tp.c | ~1-1.5% | já ok (F1 sync=0); não prioritário |
| **I9** | 65/35: líder é caminho crítico do MoE (0.65 vs 0.35) | config | ~1-3% | se o worker ganhou 96 GB: 50/50 + líder=nó mais rápido (fit gate decide) |
| **I10** | Compressor/indexer/HC/router replicados | encode batch | ~1-2% | ignorar (abaixo do ruído) |

---

## 5. Avaliação das três propostas (viabilidade × ganho)

### 5.1 MoE Pointer Pre-pass (ROWLISTS) — premissa v1 não se aplica; v2 é o maior ganho disponível

**A premissa:** "os kernels vk_moe fazem masking/indexing condicional
interno causando divergência SALU; um pre-pass escreve um array denso de
BDAs e os kernels pesados iteram sem branch".

**A realidade do código atual:** não há divergência SALU para remover.
A resolução de expert já é in-kernel (variante `_id_` — sem readback, sem
tabela no host); todos os branches são **uniformes por workgroup**:
- pair: `if (exp_id < 0 || ≥ ne02) return;` e o filtro TP
  (`tp_base/tp_count`) são iguais para todas as lanes do workgroup (o WG
  inteiro compartilha (token,slot)) — o WG ou executa ou morre;
- sum6: `continue` de slot é uniforme; loops internos não têm branches
  dependentes de dados;
- atenção: `score` pós-`subgroupAdd` é uniforme (o pulo de V por key
  mascarada não diverge).

Um array denso de BDAs por (token,slot) não remove nada disso (e BDAs de
64-bit seriam tráfego pior do que os u32 que já trafegam). **Ganho do v1
como escrito: ~0.2-1%** (elimina os dead WGs do I6 e um load+branch por WG).

**MAS o paradigma do pre-pass é exatamente o habilitador da correção do
I1** se o gather emitir a lista **agrupada por expert** (expert-major):
com entries {token, slot, expert_local, weight} ordenadas por expert, os
kernels pesados iteram a lista densa e os ~8 tokens médios de cada expert
(350×6/256) tornam-se adjacentes no grid ⇒ as linhas do expert são lidas
~1× da DRAM e as re-leituras vêm do L2. Tráfego MoE 638 → ~78-100
GB/chunk (**6-8×**). O pre-pass também elimina os dead WGs (I6) por
construção (só owned entram) e, no par, equilibra o trabalho
proporcionalmente ao shard.

**Ganhos estimados:** prefill solo 14.18 → **~17-19 t/s** (+15-25% — o MoE
passa de ~40% para ~8% do chunk a 350 tok); no par, corta o maior termo do
líder proporcionalmente. Decode: neutro (n_tok=1 já é 1 entry/expert).
**Riscos:** nenhum uso de LDS (a lição do OT-5.2 §7.10 foi ocupação por
LDS — v2 não usa); determinismo preservado (escritas disjuntas por entry;
combine do sum6 em kernel separado mantém a ordem por slot); paridade
bit-exata na fase 1 (pair), tolerância 2e-3 na fase 2 (moE gate padrão).
**Veredito: IMPLEMENTAR como v2 expert-major** (GLSL §6.1-6.3), atrás de
`DS4_VK_MOE_ROWLISTS=1`, parity-gated.

### 5.2 Micro-Batch Hardcoding (SMALLN) — viável, prioridade baixa, zero efeito no prefill

- **Viabilidade:** a infra existe (`VkSpecializationInfo` no cache de
  pipelines, vk_pipeline.c; 4 shaders já usam `constant_id`). Ressalva
  GLSL: **tamanho de array não pode vir de spec-const** — variantes com
  `acc[N]` fixo precisam de arquivos separados (o projeto já faz isso com
  os `_ab`/`_ls`) ou spec-consts apenas para flags escalares.
- **Ganho:** o problema relatado é prefill (n_tok=350) — SMALLN não toca.
  Para decode/micro-batch de servidor (n_tok 1-8): os kernels de decode
  são DRAM-bound com loops já apertados (q_path a 73% do roofline, zero
  spills — OT-0.2) e não há "loop genérico de tokens" no caminho quente
  (o tiled exige ≥32 e o baseline é 1 wave/row sem loop de token). O
  ganho realista é **≤1-3% em micro-batch** (menos instruções/instr-cache
  no tile de 8) e ~0 no decode puro. Ganha relevância só se os caminhos
  DSpark/draft-batch (fora do escopo v1) voltarem.
- **Veredito:** arquivar como backlog; reabrir com DSpark.

### 5.3 Sparse-Attention Early Exit — implementável com bound provável; A/B obrigatório

A proposta: bloco com max-score preliminar abaixo de um limiar ⇒ early
break/continue que pula os fetches de V.

**Correção matemática (o ponto crítico):** não dá para pular K (o score
precisa do K); o que se pula é **V + a atualização de softmax/O do bloco
inteiro**. Com online softmax e running max `M`: se
`block_max < M − τ` então cada key do bloco tem peso pós-softmax
≤ e^{−τ} (M só cresce). Massa total omitida ≤ n_keys·e^{−τ}: com τ=20 e
32768 keys ⇒ ≤ 6.6e-6 rel — **abaixo do gate 5e-4 do harness**, mas NÃO
bit-exato ⇒ mesma política do FP8-KV (§7.8: gate tolerante local-golden;
harness ganha casos com τ=0 exato + τ=20 com tolerância). Default τ=0
(comportamento atual bit-exato).

**Evidência contrária a pesar (§9.7):** o tiled attention cortou o tráfego
K/V 8-16× e NÃO moveu o tempo — no regime modelo-real a atenção é
**latência/ocupação-bound**. Early-exit também corta bytes, MAS difere do
tiling em um ponto essencial: **encurta a cadeia serial de dependências
por wave** (as renormalizações de softmax e os FMAs de V dos blocos frios
saem da cadeia), que é exatamente o gargalo medido. Há chance real de
ganho onde o tiling falhou — mas só um A/B decide.

**Ganho estimado:** 2-6% do prefill em contexto médio (V é ~metade do
tráfego de atenção; skip-rate desconhecida — medir com contador atômico
antes de otimizar); potencialmente mais em 8-32k ctx (blocos antigos vs
match recente + sink). A 350 tok (primeiro chunk, causal curto) a
skip-rate deve ser baixa — **o ganho imediato é pequeno; o valor cresce
com o contexto** (que é o regime `-c 32768` do par).
**Veredito: implementar atrás de `DS4_VK_ATTN_SKIP_TAU`** (GLSL §6.4),
com contador de skip-rate e A/B no par.

---

## 6. Modificações GLSL propostas

### 6.1 NOVO `vulkan/shaders/vk_moe_gather_ptrs.comp` (pre-pass ROWLISTS v2)

Um workgroup (256 threads) + 2 micro-dispatches (count+scan, scatter). A
"lista de ponteiros" vira uma lista de **entries u32** (o BDA do expert é
recomputável em 1 instrução a partir de `base + id*nb02` — guardar BDA de
64-bit seria tráfego/indireção pior). As entries saem **agrupadas por
expert por construção** (cursor por expert ⇒ offsets são ranges por
expert) — sem sort.

```glsl
// vk_moe_gather_ptrs.comp — ROWLISTS v2 pre-pass: avalia o roteamento
// (selected/weights) e emite a lista DENSA de ativações owned, agrupada
// por expert (expert-major). Saídas:
//   counts  u32[n_owned]              (por expert; debug/tamanho)
//   offsets u32[n_owned + 1]          (ranges por expert na entries)
//   entries u32x4[n_entries]          {token, slot, expert_local, weight_bits}
// Push constants estendem os do MoE (mesma base de endereços do blob).
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_NV_explicit_typecast : require

layout(buffer_reference, std430) readonly buffer RefI32 { int  v[]; };
layout(buffer_reference, std430) readonly buffer RefF32 { float v[]; };
layout(buffer_reference, std430) buffer RefU32  { uint v[]; };

layout(push_constant, std430) uniform PC {
    RefI32 selected;   // i32 [n_tokens][n_expert]
    RefF32 weights;    // f32 [n_tokens][n_expert]
    RefU32 counts;     // u32[n_owned]      (zeroizado pelo host)
    RefU32 offsets;    // u32[n_owned + 1]  (scan de counts)
    RefU32 entries;    // u32x4[n_tokens * n_expert]
    uint  n_tokens;
    uint  n_expert;
    uint  n_owned;     // tp_count > 0 ? tp_count : n_total_expert
    int   tp_base;     // TP-EP (0 quando world<2)
    int   tp_count;
    uint  mode;        // 0 = count/scan, 1 = scatter
} pc;

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared uint sh[256];

void main() {
    const uint t = gl_LocalInvocationID.x;
    const uint n_pairs = pc.n_tokens * pc.n_expert;
    if (pc.mode == 0u) {
        /* pass 1: counts[expert]++ sobre os (token,slot) owned */
        for (uint i = t; i < n_pairs; i += 256u) {
            const int id = pc.selected.v[i];
            if (id < 0) continue;
            uint e = uint(id) - uint(pc.tp_base >= 0 ? pc.tp_base : 0);
            if (pc.tp_count > 0 &&
                uint(id) < uint(pc.tp_base) || uint(id) >= uint(pc.tp_base + pc.tp_count))
                continue;                       /* peer: fora da lista */
            atomicAdd(pc.counts.v[e], 1u);
        }
        barrier();
        /* pass 2 (mesma dispatch): scan exclusivo de counts -> offsets.
           Hillis-Steele em LDS; n_owned <= 256 (range residente). */
        if (pc.n_owned <= 256u) {
            sh[t] = t < pc.n_owned ? pc.counts.v[t] : 0u;
            barrier();
            for (uint s = 1u; s < 256u; s <<= 1) {
                uint add = 0u;
                if (t >= s) add = sh[t - s];
                barrier();
                sh[t] += add;
                barrier();
            }
            if (t <= pc.n_owned) pc.offsets.v[t] = t == 0u ? 0u : sh[t - 1u];
        }
        /* n_owned > 256 nunca ocorre (DS4F: 256 experts) */
    } else {
        /* pass 3 (2a dispatch): scatter das entries nos ranges por expert */
        for (uint i = t; i < n_pairs; i += 256u) {
            const int id = pc.selected.v[i];
            if (id < 0) continue;
            if (pc.tp_count > 0 &&
                (uint(id) < uint(pc.tp_base) || uint(id) >= uint(pc.tp_base + pc.tp_count)))
                continue;
            const uint e   = uint(id) - uint(pc.tp_base);
            const uint idx = pc.offsets.v[e] + atomicAdd(pc.counts.v[e], 1u);
            pc.entries.v[idx * 4u + 0u] = i / pc.n_expert;          /* token  */
            pc.entries.v[idx * 4u + 1u] = i % pc.n_expert;          /* slot   */
            pc.entries.v[idx * 4u + 2u] = e;                        /* expert */
            pc.entries.v[idx * 4u + 3u] = floatBitsToUint(pc.weights.v[i]);
        }
    }
}
```

Host (`ds4_vk_routed_moe_impl`): aloca counts/offsets (≤1 KB) + entries
(≤ n_tokens·6·16 B = 33.6 KB a 350 tok) no scratch pool, `tensor_fill`
counts=0, dispatch mode 0, barrier (o coarse pré-dispatch cobre), dispatch
mode 1, barrier, e então os kernels pesados. Custo total ≪ 1 ms/camada
(2 dispatches de 256 threads sobre 2.100 pares).

### 6.2 `vk_moe_pair_swiglu_ot3.comp` → consumir a rowlist (fase 1)

Troca do cabeçalho de resolução de expert (o corpo NR0×OT-3 fica
**idêntico** — bit-exato por construção):

```glsl
 // ANTES (grid (row_groups, n_tokens, n_expert)):
 const uint slot = gl_WorkGroupID.z;
 const uint token = gl_WorkGroupID.y;
 ...
 const uint addr_idx = token * pc.n_expert + slot;
 const int exp_id = pc.selected.v[addr_idx];
 if (exp_id < 0 || uint(exp_id) >= pc.ne02) return;
 uint expo = uint(exp_id);
 if (pc.tp_count > 0) { ... return; expo -= uint(pc.tp_base); }
```

```glsl
 // DEPOIS (grid (row_groups, n_entries, 1)):
 layout(push_constant, std430) uniform PC {
     uint64_t gate_base, up_base;
     RefF32  x;
     uint64_t x_raw;
     RefF32W dst_gate, dst_up, dst_mid;
     RefU32  entries;      // u32x4 {token, slot, expert_local, weight_bits}
     uint32_t ne00, ne0, ne00_tok, nb01, nb02;   // ne02/tp_* saem do PC
     float clamp;
     uint n_entries;       // substitutes n_expert no grid
 } pc;

 void main() {
     const uint entry_i = gl_WorkGroupID.y;
     const uint r0 = gl_WorkGroupID.x;
     const uint token = pc.entries.v[entry_i * 4u + 0u];
     const uint slot  = pc.entries.v[entry_i * 4u + 1u];
     const uint expo  = pc.entries.v[entry_i * 4u + 2u];   /* já LOCAL e
        OWNED — sem branch, sem dead workgroup, sem load de selected */
     const float route_w = uintBitsToFloat(pc.entries.v[entry_i * 4u + 3u]);
     ...
     /* corpo inalterado; dst_* indexam (token*n_expert + slot) como hoje;
        pc.weights.v[addr_idx] -> route_w (a entrada já traz o peso) */
```

Sem branches, sem dead WGs, iteração expert-major (entries agrupadas ⇒ os
256 row-groups × ~8 tokens do mesmo expert são adjacentes no grid ⇒
tráfego de gate/up 9.1 → ~1.1 GB/camada). Fase 1 mantém o `vk_moe_sum6`
atual (down inalterado): MoE total 14.9 → ~7 GB/camada (**~2×**).

### 6.3 `vk_moe_sum6.comp` → rowlist (fase 2; tolerância 2e-3)

O down também re-streama por (token,slot) (5.8 GB/camada). Duas opções:

- **v2a (recomendada, determinística):** grid `(row_groups, n_entries, 1)`;
  cada entry faz o matvec Q2_K de **um** (token,slot) escrevendo em
  `down_slots[entry][4 rows]` (buffer do tamanho do `routed_down` atual);
  um **combine** por token soma os ≤6 slots dele **na ordem de slot**
  (lookup `entry_of[token][slot]` emitido pelo gather) — matemática igual
  à do sum6 atual, ordem preservada ⇒ determinístico; tráfego down
  5.8 → ~0.6 GB/camada.
- v2b (atomicAdd direto em `out[token]`): menos um kernel, mas ordem de
  soma não-determinística — **rejeitado** (o projeto exige replay
  bit-exato/determinismo).

Com 6.2+6.3: MoE ≈ 14.9 → ~1.8-2.3 GB/camada (**~6-8×**), o I1 fecha.

### 6.4 `vk_attn_prefill.comp` → Sparse-Attention Early Exit (bloco τ)

Reestruturação do loop de keys em blocos de 32 com scores em LDS (custo
LDS 128 B/wave — hoje o kernel não usa LDS; VGPRs inalterados). τ=0 é
**bit-exato** (a sequência de updates por key é preservada; só os scores
são pré-computados):

```glsl
 // push constants: + float skip_tau;  (100 -> 104 B; cabe em 128)
 // (+ opcional RefU32 skip_stat p/ contador de skip-rate em debug)

 shared float s_blk[32];                 /* scores do bloco corrente */

 for (uint b0 = 0u; b0 < n_keys; b0 += 32u) {
     const uint b1 = min(b0 + 32u, n_keys);
     /* fase A: scores do bloco (K loads — inevitáveis), em ordem */
     float bmax = NEG_FLT_HALF;
     for (uint k = b0; k < b1; ++k) {
         /* ... corpo atual de load de K + dot + subgroupAdd + mask ... */
         const float score = dot * pc.scale /* + mask como hoje */;
         if (lane == (k - b0)) s_blk[k - b0] = score;   /* 1 escrita/lane
            — ou simplesmente s_blk[k-b0] = score (uniforme, 32 lanes
            escrevem o mesmo valor; barato e sem ballot) */
         bmax = max(bmax, score);
     }
     /* EARLY EXIT: bloco inteiro abaixo de M - tau => peso pós-softmax
        de cada key <= e^-tau; massa omitida <= n_keys * e^-tau
        (tau=20, 32768 keys: 6.6e-6 rel). Uniforme na wave (bmax/M
        uniformes) => sem divergência. tau == 0 => nunca pula. */
     if (pc.skip_tau > 0.0f && bmax < M - pc.skip_tau) {
         /* if (pc.skip_stat != 0) atomicAdd(skip_stat.v[0], b1 - b0); */
         continue;
     }
     /* fase B: softmax online + V na ORDEM original (bit-exato p/ tau=0) */
     for (uint k = b0; k < b1; ++k) {
         const float score = s_blk[k - b0];
         /* ... corpo atual: m2/ms/vs/S/O + V loads (o pulo por key
            mascarada score > -1e30 continua como hoje) ... */
     }
 }
```

Notas de implementação:
- `M`/`S` são uniformes na wave (pós-`subgroupAdd`), `O[i]` é por-lane —
  o `continue` do bloco é uniforme (sem SALU divergence);
- o sink virtual continua AFTER o loop (inalterado);
- o harness ganha: casos existentes com τ=0 (bit-exato) + casos com τ=20
  sob tolerância 5e-3 (política FP8-KV §7.8; gate local-golden);
- **medir skip-rate antes de otimizar**: `skip_stat` + um run solo; se a
  skip-rate a 350 tok for <10%, o ganho é ruído — avaliar só em ctx longo.

### 6.5 SMALLN — esboço (backlog)

Variante do `vk_matvec_q8_0_tiled.comp` com tile rígido de 8 (arquivo
separado `..._tiled8.comp` — array `acc[16]` fixo; spec-const não dimensiona
arrays em GLSL): grid `(ceil(ne01/2), n_tok)`, unroll total do loop de
tokens; despachar só para `2 <= n_tok < 32` (micro-batch de servidor).
Ganho esperado ≤1-3% nesse regime; sem efeito no cenário deste audit.

---

## 7. Plano de ação priorizado (gates de validação entre passos)

| Prio | Ação | Gate | Ganho esperado |
|---|---|---|---|
| **P0** | **Atribuir o gap do par**: solo por nó + par com `DS4_VK_TS=1` e `DS4_TP_GATE_TRACE=1`, mesmo prompt ~350 tok (arquivo), seed fixa; comparar soma-GPU por kernel, round/sync/arrival por gate, `vmstat` (kswapd no worker?), confirmação DDR5 (dmidecode) | tabela de atribuição feita | decide onde estão os ~30-40% |
| **P1** | `matmul_f16` tiled (espelho OT-5.3; I3) | parity + microbench + run real | +3-6% prefill (solo e par) |
| **P2** | **ROWLISTS v2**: gather (§6.1) + pair rowlist (§6.2) [+ sum6 v2a (§6.3)] atrás de `DS4_VK_MOE_ROWLISTS=1` | parity bit-exato (fase 1) / 2e-3 (fase 2) + A/B real | **+15-25% prefill**; kill I6 |
| **P3** | k-split/out-split do denso no prefill TP (I2; gabarito `test_kslice.c`) | parity solo + tokens == solo no par | teto do par 1.4-1.5× → ~1.7-1.8× |
| **P4** | Sparse-Attention early-exit (§6.4) com contador de skip-rate; A/B solo→par | τ=0 bit-exato; τ=20 tolerante; skip-rate >20% para manter | 2-6% prefill (mais em ctx longo) |
| **P5** | Comp-KV f16 no Linux (I4) | parity + drift local-golden | cresce com ctx (c=32768) |
| **P6** | Re-A/Bs OT-6 no HW novo (tiled attention, MOE_LS, load modes) + SMALLN backlog | A/B padrão | opcionais |

**Regras de máquina valem** (plan.md §MACHINE SAFETY RULES): um run pesado
por vez, `free -g` ≥ 86-88 entre runs, `DS4_VK_DUMP_SPANS=1` nos dois nós,
log do worker em `~/worker.log`. Os P0/P1 não tocam o maquinário de gates;
P2/P3/P4 são kernels novos atrás de env — risco de corretude contido pelo
harness de paridade (1793 checks hoje).

---

## 8. Síntese

1. O prefill de ~350 tok **não está limitado pelos kernels de atenção**
   (eles encolhem quadraticamente em prompt curto) e sim pelo **MoE
   re-streamando pesos por (token,slot) (I1)** + **denso/f16** — e, no par,
   por um **gap de lockstep/gates/serialize de ~30-40% ainda não atribuído
   (I0)** que nenhum dos três proposals ataca diretamente: **P0 é medir**.
2. **ROWLISTS**: a premissa (divergência SALU) não existe no código atual,
   mas a versão **expert-major do mesmo pre-pass é a maior melhoria
   isolada disponível** (+15-25% prefill) e de quebra elimina os dead
   workgroups do TP — recomendo implementar (GLSL em §6.1-6.3).
3. **SMALLN**: viável e barato, mas sem efeito no prefill e ≤1-3% em
   micro-batch de decode — backlog até DSpark.
4. **Sparse-Attention early-exit**: implementável com **bound de erro
   provável** (τ), não bit-exato (política de tolerância como FP8-KV);
   corta V + a cadeia serial (o gargalo real da atenção segundo §9.7), mas
   o ganho a 350 tok depende de skip-rate **a medir** — valor cresce no
   regime `-c 32768`. GLSL em §6.4.

*Evidências: MEASUREMENTS-2026-08-13-phase5.md §9.5/§9.7/§9.8/§9.14;
plan.md §7.6-§7.24; AUDIT-2026-08-17-rdma-rc-vs-tcp-latency §3.2;
HANDOFF-2026-08-18-fase6; código: ds4.c:28206-30660 (encode batch TP),
ds4_vulkan.c:4185-4560 (routed_moe_impl), ds4_vulkan.c:2084 (matmul_f16),
ds4.c:14963 (comp cache f32); shaders: vk_moe_pair_swiglu_ot3.comp,
vk_moe_sum6.comp, vk_attn_prefill.comp, vk_matvec_q8_0_tiled.comp.*
