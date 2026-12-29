# Handoff de sessão — matvec v2 experimental IQ2/IQ4 N=1 (03/09/2026)

> **Regra da sessão (protocolo pré-teste):** documentar o estado ANTES de cada novo
> teste Vulkan com a GPU (exigência 02/09 preservada), para retomada após possível
> `DEVICE_LOST`/GPUVM fault/reset. Este arquivo é o handoff da sessão atual.

## 1. Objetivo da sessão

Implementar shaders matvec experimentais N=1 (decode) replicando o padrão de
execução do `llama.cpp` (auditoria `AUDIT-2026-09-02-qwen-llama-cpp-vantagens-gap-ds4-tp-ep.md`
§4), **sem modificar o caminho promovido** (controle = `..._selected_rows4.comp`
staging int-exact). Prioridades pedidas:

- expert-base/BDA hoisted fora do K loop;
- `dotPacked4x8EXT` com `OpSDot` comprovado no SPIR-V;
- acumuladores em VGPR;
- redução por subgroup;
- fragmentos de ativação em VGPR;
- zero BDA lookup no hot loop.

Duas variantes por quant (IQ2_XS, IQ4_NL): **register-only** (sem LDS/barreiras)
e **hybrid** (LDS só para staging coalescido da ativação, ping-pong, 1 barreira/
bloco). **Não assumir que register-only vence**: F1a (leitura direta, 188 vs
168 µs) e F1c (F32 vec4, 214 vs 96 µs) já regrediram na 780M. Promoção só se o
microbench IQ2/IQ4 N=1 **e** E2E decode vencerem com paridade `15480/0` e stream
greedy idêntico (gates de `plan_qwen.md` §142).

## 2. Estado da máquina (coletado em `2026-09-03T11:22:39-03`)

| Campo | Valor |
|---|---|
| Host | `ai-terminator` |
| Kernel | `7.1.2-3-cachyos` |
| GPU | AMD Radeon 780M Graphics (RADV PHOENIX) `0x15bf`, GFX1103, 12 CU |
| Vulkan | instance `1.4.350`, device API `1.4.348` |
| Mesa/RADV | `26.1.3-arch3.1` (driverInfo) |
| DRM | `/dev/dri/card1`, `/dev/dri/renderD128` |
| Térmica | `thermal_zone0 = 16.8 C` |
| Memória | `MemAvailable ≈ 87 GiB` (91 total) |
| Commit | `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` + worktree suja (458 mudanças) |
| Binário `ds4` | `sha256 817ff00f4ec61de550ed1a907f3fd43a...` (identidade primária — worktree suja) |
| GTT/VRAM | não disponível via sysfs nesta sessão (arquivos `mem_info_*` ausentes) |

**Evento dmesg registrado (histórico desta sessão, do teste já executado):**
`2026-09-03 11:22:21` — ring `gfx_0.0.0` timeout no `test_qwen_vk_mi` (PID 29205),
`AMDGPU device coredump file has been created`, `Ring gfx_0.0.0 reset succeeded`,
`device wedged, but no recovery needed`. Isto é a consequência do primeiro
dispatch do IQ2 register-only (fault abaixo), **não** um estado pré-existente.

## 3. O que foi implementado (código + shaders, antes de qualquer teste)

### 3.1 Shaders novos (4, todos experimentais, default OFF)

| Shader | Variante | LDS | barreiras | redução |
|---|---|---|---|---|
| `vk_matvec_iq2_xs_q8_k_selected_rows4_reg.comp` | register-only | 0 | 0 | `subgroupAdd` (Wave32) |
| `vk_matvec_iq2_xs_q8_k_selected_rows4_hyb.comp` | hybrid (ativação em LDS ping-pong `sx[2][256]`) | 2 KB | 1/bloco | `subgroupAdd` |
| `vk_matvec_iq4_nl_q8_0_selected_rows4_reg.comp` | register-only | 0 | 0 | `subgroupClusteredAdd(…, 8)` |
| `vk_matvec_iq4_nl_q8_0_selected_rows4_hyb.comp` | hybrid (ativação em LDS ping-pong `sx[2][32]`) | 256 B | 1/bloco | `subgroupClusteredAdd(…, 8)` |

Pontos de desenho (para retomada, caso o worktree seja perdido):

- **BDA hoisted:** `wbase` calculado UMA vez por workgroup antes do loop K —
  `expert_bases.v[expert]` (modo bases) ou `(expert*stride_blocks + row0*blocks_per_row)*74|18`
  (modo stride). No loop: `addr = wbase + row*row_bytes + block*74|18` (apenas
  adições; zero lookup BDA no hot loop).
- **IQ2 register-only:** lane `l` cobre o code `c=l` (elementos `[8l, 8l+8)`);
  ativação Q8_K lida como 8 int8s por lane em VGPR, reusada pelas 4 linhas do WG;
  4 acumuladores float (um por linha); `subgroupAdd` int por linha; epílogo por
  bloco `sumf[r] += f16(w.d)*x.d*float(block_sum)` e `*0.125f` no fim.
- **IQ2 hybrid:** mesmo layout, mas ativação stageada no LDS no padrão do
  controle (stride-32) com double-buffer (`block&1`) → 1 barreira/bloco.
- **IQ4 register/hybrid:** mantém clusters de 8 lanes (4 valores/lane → 1
  `dotPacked4x8EXT` por lane), pesos em leitura direta com base hoisted;
  ativação em VGPR (reg) ou LDS ping-pong `sx[2][32]` (hyb).
- **Exatidão:** somas inteiras por bloco são associativas → mesmo `block_sum`
  inteiro do controle em cada bloco e mesma sequência float por (slot,row) →
  saída **bit-idêntica** ao controle (paridade `15480/0` esperada sem tolerância
  extra; stream greedy idêntico).

### 3.2 Integração C (`ds4_vulkan.c`)

- Includes + registros de pipeline dos 4 `.spv.h`.
- Helpers `qwen_vk_matvec_v2_enabled` / `qwen_vk_matvec_v2_pick(quant)` —
  flags:
  - `DS4_QWEN_EXPERIMENTAL_IQ2_MATVEC_REG=1` (register-only IQ2)
  - `DS4_QWEN_EXPERIMENTAL_IQ2_MATVEC_HYB=1` (hybrid IQ2)
  - `DS4_QWEN_EXPERIMENTAL_IQ4_MATVEC_REG=1` / `_HYB=1`
  - ambas as variantes do mesmo quant setadas = **ambíguo**: warning + controle
    (nenhuma promovida).
- Seleção nos wrappers `ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor` e
  `..._iq4_nl_q8_0_selected_bases_tensor`: `v2 reg → v2 hyb → F1c (IQ2) → rows4 v1
  (controle) → selected`, com fallback e banners únicos por variante.
- `qwen_vk_rows4_enabled` ainda governa `rows4`; `ds4_vk_qwen_path_set(2)` não
  foi alterado (família rows4).

### 3.3 Validação estática concluída (sem GPU)

- `vulkan/shaders/gen_spv.sh` compilou os 4 shaders sem erro.
- `spirv-dis` comprovou `OpCapability DotProductInput4x8BitPacked` + `OpSDot`
  nos 4 (IQ2: 2× OpSDot/bloco; IQ4: 1× OpSDot/bloco).
- Contagens SPIR-V: reg = `OpControlBarrier 0`, `OpVariable Workgroup 0`,
  `OpGroupNonUniformIAdd 1`; hyb = `OpControlBarrier 1` (dentro do loop),
  `OpVariable Workgroup 1`.
- `make -j2 vulkan` passou (somente warning preexistente `ds4_vulkan.c:7770`).
- `make tests/test_qwen_vk_microbench tests/test_vulkan_parity` passou.

## 4. Resultados já obtidos (testes GPU executados nesta sessão)

### 4.0 Nota histórica — gate `MOE_BATCH_ONLY` não exercita os shaders v2

`DS4_VK_QWEN_MOE_BATCH_ONLY=1` (+ `IQ2_MATVEC_REG`) passou `15480/0`, MAS o
banner v2 não apareceu no log: esse gate usa o caminho **batch fused**
(`ds4_gpu_qwen_moe_selected_batch_tensor`), não o wrapper
`..._selected_bases_tensor`. O gate que exercita os shaders v2 é
`DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1` (bases mode, N=1) — resultado em §4.3.

### 4.1 Microbench controle (sem flags, binário `817ff00f...`)

Log `/tmp/mb-control.log` — `stream READ 110.1 GB/s`, `COPY 97.5 GB/s`:

| benchmark | tempo | GB/s |
|---|---:|---:|
| IQ2_XS selected 10x 2560→640 1 tok | **0.147 ms** | 32.2 |
| IQ4_NL selected 10x 2560→640 1 tok | **0.387 ms** | 23.8 |

### 4.2 Diagnóstico fechado — CAUSA RAIZ do fault + bug bases (03/09/2026)

O gate correto (`EXPERT_ROUTER_REDUCE_ONLY`, bases mode) reprovou com
**43 checks, 9 failures** (SwiGLU `max_abs ~3e4`) — dois bugs de
endereçamento, não de matemática:

1. **Modo bases (parity, 9 failures):** `wbase` não incluía o offset da linha
   absoluta — o controle indexa `base + (row*blocks_per_row + block)*74|18`;
   eu somava apenas `(r*blocks_per_row + block)` sem `row0` (IQ2) / `row`
   (IQ4). Corrigido: `wb_abs = bases[expert] + row0*row_bytes` (IQ2) e
   `+ row*bpb*18` (IQ4), hoisted antes do loop.
2. **Modo stride (microbench, GPUVM fault `0x13000`):** eu multiplicava o
   índice por 74/18 e usava o RESULTADO como ENDEREÇO BDA absoluto
   (`RefIQ2XS(wb_addr)`), mas no modo stride o controle indexa
   `pc.w.blocks[block_index]` — offset RELATIVO à base `pc.w` (o BDA do
   modelo). Offset relativo usado como VA absoluta → endereço baixo `0x13000`
   → GPUVM fault. Corrigido para o padrão do controle: `pc.w.blocks[w_idx0 +
   r*bpb + block]` com `w_idx0` hoisted.

### 4.3 Paridade REAL pós-fix (gate que exercita os shaders v2)

`DS4_VK_QWEN_EXPERT_ROUTER_REDUCE_ONLY=1` (bases mode, N=1, shapes reais do
MoE decode incl. experts bases):

- **REG: `43 checks, 0 failures`** — log `/tmp/parity-rr-reg.log`
  (`30e141e6...`); banner v2 REGISTER-ONLY ativo nos dois quants.
- **HYB: `43 checks, 0 failures`** — log `/tmp/parity-rr-hyb.log`
  (`52f8da01...`); banner v2 HYBRID ativo nos dois quants.
- Sem `DEVICE_LOST`/fault novo. O GPUVM fault do stride mode foi sanado com o
  fix 4.2-2 (microbench re-rodado limpo em §4.4).

### 4.4 Microbench A/B final (pós-fix, 2 execuções estáveis cada)

| variante | IQ2_XS selected 10x N=1 | IQ4_NL selected 10x N=1 |
|---|---:|---:|
| **controle (staging v1, default)** | **0.147 ms / 32.2 GB/s** | **0.384 ms / 24.0 GB/s** |
| REG (register-only) | 0.164 ms (+11.6%) / 28.9 | 0.548 ms (+42.7%) / 16.8 |
| HYB (hybrid) | 0.163 ms (+10.9%) / 29.0 | 0.523 ms (+36.2%) / 17.6 |

Logs: `/tmp/mb-ctrl-2.log` `cd7e1901...`, `/tmp/mb-reg-2.log` `5664909d...`,
`/tmp/mb-hyb-2.log` `3620eeb5...`. **Ambas as variantes PERDEM no microbench**
N=1 — consistente com F1a (188 µs), F1b (215 µs) e F1c (214 µs): na 780M o
staging LDS coalescido + cluster-8 + base hoisted do controle vence.

### 4.5 Smoke E2E real (Hello -n 8, seed 42, temp 0, ctx 32)

| variante | stream greedy (8 tok) | generation t/s | prefill t/s |
|---|---:|---:|---:|
| controle | `We’ve noticed that you haven’t` | **12.15** | 6.32 |
| REG | `We’ve noticed that you haven’t` (idêntico) | 11.15 (−8.2%) | 6.58 |
| HYB | `We’ve noticed that you haven’t` (idêntico) | 11.16 (−8.1%) | 6.07 |

Logs: `/tmp/smoke-ctrl.log` `189aa30a...`, `/tmp/smoke-reg.log` `7e4df976...`,
`/tmp/smoke-hyb.log` `00e67422...`. Todos `exit 0`, sem fault/`DEVICE_LOST`.

### 4.6 DECISÃO — família v2 não promovida (fechamento da sessão)

**As duas variantes v2 (register-only e hybrid) perdem no microbench N=1 e no
E2E decode** com paridade perfeita (43/0 + stream greedy idêntico). Nenhuma é
promovida; o default permanece o shader de controle (staging v1 int-exact). As
variantes ficam **quarentenadas atrás das flags experimentais**
(`DS4_QWEN_EXPERIMENTAL_IQ2/IQ4_MATVEC_REG|HYB=1`) para A/B futuro, seguindo a
política `plan_qwen.md §142.6` (experimento derrotado = evidência registrada,
binário/quarentena preservados). Família v2 entra no histórico junto de
F1a/F1b/F1c: na GFX1103/Wave32, LDS staging coalescido da ativação + pesos
vence leitura register-only.

Próximo alvo sugerido (sem mudança de default): continuar P3/P4 do backlog
(QSA batched, refinamento grouped MoE prefill) ou microbench MMVQ de tiles
M×K — ver `HANDOFF-2026-09-02-qwen-optimization.md`.

## 5. Planos de teste (histórico — EXECUTADOS, ver §4.3–4.5)

1. **Harness de paridade isolado** por variante (um por processo, com
   `VK_ICD_FILENAMES` fixo e `timeout`):
   - `DS4_VK_QWEN_MOE_BATCH_ONLY=1` + `DS4_QWEN_EXPERIMENTAL_IQ2_MATVEC_REG=1`
     (espera: `15480 checks, 0 failures` se a math int-exact estiver correta);
   - idem para `_HYB`; idem para `IQ4_REG`, `IQ4_HYB`.
2. Microbench A/B por variante (controle vs reg vs hyb) — `test_qwen_vk_microbench`.
3. Smoke real `Hello -n 8`, seed 42, temp 0 (stream greedy idêntico ao controle).
4. ENSO `-c 32768 -n 48` p50 5 runs se uma variante vencer microbench.

Regras fixas (protocolo dos audits `plan_qwen.md §142.13`): `VK_ICD_FILENAMES=
/usr/share/vulkan/icd.d/radeon_icd.json`; `timeout` explícito; `dmesg -T | tail`
antes/depois; SHA-256 dos logs; um teste por vez; sem `DEVICE_LOST`/fault novo
sem registrar recuperação; não limpar worktree.

## 6. Arquivos relevantes

| Arquivo | Papel |
|---|---|
| `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4_reg.comp` | v2 IQ2 register-only (novo) |
| `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4_hyb.comp` | v2 IQ2 hybrid (novo) |
| `vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_reg.comp` | v2 IQ4 register-only (novo) |
| `vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_rows4_hyb.comp` | v2 IQ4 hybrid (novo) |
| `ds4_vulkan.c` | includes, registry, helpers v2, seleção nos wrappers IQ2/IQ4 |
| `vulkan/shaders/spv/*_rows4_{reg,hyb}.spv(.h)` | SPIR-V embutido (gerado) |
| `plan_qwen.md §142` | gates e histórico F1/F2 |
| `AUDIT-2026-09-02-qwen-llama-cpp-vantagens-gap-ds4-tp-ep.md` | padrão llama.cpp a replicar |
| `/tmp/mb-control.log`, `/tmp/mb-reg.log`, `/tmp/mb-reg-iq2.log` | logs desta sessão |

---
*Snapshot pré-teste escrito em 03/09/2026 11:22 -03, antes de qualquer novo dispatch
Vulkan. Retomar por este arquivo.*
---
## 7. Sessão 2 — Audit do gap de 19 ms do MoE roteado (03/09/2026, snapshot pré-teste)

**Objetivo (pedido 03/09):** explicar por que o MoE roteado de decode N=1 custa
`~29.59 ms/token` no DS4 vs `~10.53 ms` no llama.cpp (mesmo GGUF, mesma 780M)
sendo que o primitivo isolado mede `0.147 ms` (IQ2) / `0.384 ms` (IQ4).
Entregável: `docs/audits/AUDIT-2026-09-03-qwen-moe-19ms-gap.md` com 5 fases
(ISA forense, accounting do MoE, topologia llama.cpp, Q8_1 vs Q8_K/Q8_0,
transações de memória) + ROOT CAUSE classificado + plano P1-v3. **PROIBIDO**
escrever shader substituto antes do diagnóstico. REG/HYB preservados como
evidência negativa quarentenada (não deletar).

**Estado coletado `2026-09-03T11:49:45-03`:** host `ai-terminator`, kernel
`7.1.2-3-cachyos`, RADV PHOENIX `0x15bf`, Mesa `26.1.3-arch3.1`, Vulkan
`1.4.350/1.4.348`, `thermal_zone0=16.8 C`; binário `ds4` `e41287e2...`,
microbench `43af8f0b...`; dmesg sem eventos amdgpu novos desde o reset das
11:22 (somente UFW BLOCK); worktree suja preservada (458 mudanças, sem commit).

**Plano de coleta (sem tocar código de produção):**
1. `DS4_VK_DUMP_REGS=1` no microbench (stats RADV reais: VGPR/SGPR/LDS/spills/
   waves) para os 4 pipelines v2 + controles.
2. `spirv-dis` dos 4 shaders DS4 + shaders llama (`mul_mat_vec*.comp`,
   quantização Q8_1) para contagem estática de instruções.
3. Leitura do llama.cpp: seleção de path MUL_MAT_ID (vec vs mmq), geometria
   rows/cols p/ GFX1103, Q8_1, fusões (MUL_MAT_ID_MUL).
4. Leitura do caminho DS4 real (`qwen_vulkan_moe_experts` em ds4.c) p/
   accounting de dispatches/bytes por estágio do token.
5. Microbench controlados de Q8_1 vs Q8_K se a hipótese sobreviver à leitura.

### 7.1 Sessão 2 concluída — AUDIT `AUDIT-2026-09-03-qwen-moe-19ms-gap.md` publicado

**Entregável:** `docs/audits/AUDIT-2026-09-03-qwen-moe-19ms-gap.md` (28.9 KB) com as 5 fases pedidas (ISA forense, accounting, topologia llama, ativação, memória) + ROOT CAUSE classificado + plano P1-v3.

**Principais achados (medidos nesta sessão, binário `e41287e2`, prompt Hello seed 42 temp 0):**
1. **O gap de 19 ms dos audits de 02/09 não é o estado atual**: routed subtotal DS4 = 22.60 ms; llama no mesmo grafo (batch=2, 2 grafos=2 tokens) = 19.95 ms/2 → ~10.0 ms/token normalizado (proporção real routed ≈ 2.2×, E2E 16.6 vs 12.1 t/s = 1.37×).
2. **O "multiplicador" é o número de dispatches (94 IQ2 + 48 IQ4 = 142/token)**, não degradação do primitivo: dispatch real IQ2 = 93.8 µs (vs harness 147), IQ4 = 281 µs (vs 384).
3. **IQ4 down (13.51 ms, 61% do routed) é o único termo ≥1.4× vs llama por dispatch** — geometria (8 vs 64 lanes/row), dependência de staging LDS para coalescência de nibbles, 2 barreiras × 20 blocos.
4. **Disproven**: "remover LDS" (v2 perdeu), "pressão de VGPR" (RADV: 64 VGPR/16 subs-SIMD em todas as variantes), "llama usa Q8_1/int-dot" (0 OpSDot; pipeline Q8_1 não existe para IQ2/IQ4), "primitivo degrada no real" (é mais rápido).
5. **Descoberta de processo**: o `GGML_VK_PERF_LOGGER` do llama agrupa grafos batch=2 — o valor 10.53 ms do audit de 02/09 é agregado de outra sessão e não deve mais ser referência; os números de 02/09 do DS4 (29.6 ms) eram de binário pré-F2/F3.

**Plano P1-v3 (para sessão futura, NÃO implementado aqui — regra do pedido):** P1-v3a IQ4 down F32 estilo llama (WG 64 lanes/row, 0 barreiras, sem Q8_0) — estimativa −2 a −4 ms; P1-v3b fusão scale+reduce no epílogo do down (estilo MUL_MAT_ID_MUL); P1-v3c batch=2 no decode. Todos com gates de paridade/stream antes de promoção. Handoff `HANDOFF-2026-09-02-qwen-optimization.md` continua sendo o ponteiro de retomada.

### 7.2 Tarefa 1 — LLAMA_BATCH2_MEANS RESOLVIDO (instrumentação direta do llama.cpp)

**Instrumentação** (env `LLAMA_DS4_TRACE=1`, checkout `159b74142`, build Release): 
- `llama_context::decode()` público (n_tokens/ids/pos/seq/logits por chamada);
- `process_ubatch` (ubatch + walk do grafo: todos os MUL_MAT_ID com src0/src1/src2/dst ne[] reais);
- contador real de dispatches Vulkan (`ggml_vk_dispatch_pipeline`, reset por grafo);
- `common_sampler_sample` (token amostrado por idx).

**Teste controlado:** 1 sequência, greedy temp 0, seed 42, `-p Hello -n 8`, sem speculative/MTP, `-c 4096`: 12 chamadas `llama_decode` (2 de marcadores ChatML, 1 prompt de 42 tok, 1 de 7 tok, 1 de 4 tok, depois 6× de 1 token), 29 grafos.

**Evidência das dims (trace):**
- grafos 6–11 (decode greedy): `src1(X).ne=[2560,1,1,1]`, `src2(ids).ne=[10,1,1,1]`, `dst.ne=[640,10,1,1]` (gate/up) e `[2560,10,1,1]` (down) → **1 token por grafo**, `ids.ne[1]=1` → path `_VEC` como previsto.
- grafo 5 (4 tokens de prompt juntos): `X.ne=[2560,1,4,1]`; grafo 3 (42 tok): `[2560,1,42,1]` → o `ne[2]` = nº de tokens do ubatch.
- **"batch=2" do `GGML_VK_PERF_LOGGER` = `dst.ne[2]*dst.ne[3]`** (código `vk_perf_logger::get_node_fusion_name`, ggml-vulkan.cpp:~2331) = nº de tokens no grafo — nos logs da sessão anterior os grafos de decode tinham 2 tokens porque o CLI agrupou (`-n 4`, prompt tokenizado em 2+2 ou template). No decode greedy 1-token puro o batch é 1.

**`LLAMA_BATCH2_MEANS = "conta de tokens no ubatch do grafo (ne[2] do dst), NÃO dois tokens autoregressivos; no decode greedy simples o batch é 1."**

**Correção da referência llama por token (6 grafos decode 1-token, média):**
- IQ2_XS VEC `m=640 n=10 k=2560`: 94 × **54.3 µs** = 5.10 ms
- IQ3_XXS VEC: 2 × 65.1 µs = 0.13 ms
- IQ4_NL (MUL_MAT_ID_MUL/VEC) `m=2560 n=10 k=640`: 48 × **98.4 µs** = 4.72 ms
- **routed subtotal ≈ 9.95 ms/token** (o audit anterior acertou o número ~10 ms por acidente: os valores 110/203 µs eram grafos com 2 tokens; por token real é 54.3/98.4 µs).
- Dispatches/grafo 1-token: **3956 dispatches Vulkan** (150 MUL_MAT_ID: 96 gate/up + 48 down + 6 ffn-final — confere com grafo=6 BUILT).
- Proporção routed DS4/llama = 22.60 / 9.95 ≈ **2.27×** (não 1.13× da leitura inicial do audit: aquele número comparou subtotal do grafo de 2 tokens sem normalizar — o §0 do audit fica corrigido por esta seção).

**Artefatos:** `/tmp/llama-trace8.log`; patch de instrumentação NÃO commitado (checkout local, para reverter/reusar).

### 7.3 Tarefa 2 — shader experimental IQ4_NL F32 selected (em andamento)
Ver próximo handoff. Objetivo: `vk_matvec_iq4_nl_f32_selected_rows4.comp` (64 lanes/row, F32 direto, sem LDS/barreiras no K loop, subgroupAdd), alvo ~98 µs/dispatch (llama) vs 281 µs atual.
