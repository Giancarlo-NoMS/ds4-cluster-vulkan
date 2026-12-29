# Sumário Qwen — audits + handoff de otimização (2026-08-30 → 2026-09-02)

> Fonte primária: `docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md` (ponteiro de retomada) + `plan_qwen.md §141-142` + audits de `02/09/2026`. Binário corrente **não commitado**: `cbf91e11...` (F2 v2 promovido, worktree suja, `c50e4d40` + sujeira). `/tmp` é `tmpfs` — logs morrem no reboot, hashes já em `docs/measurements/`.
> Gerado em: 2026-09-03 para discussão externa.

## 1. Resumo executivo

Suporte Vulkan 1 nó p/ `Qwen3.8-Flash-Next UD-Q2_K_XL` (73.45 GiB, 3 shards, `qwen4_exp`) foi de **executor serial sem prefill batch** p/ **executor default automático** com batch causal, DP4/rows4, GDN batched e grouped MoE. Ganho real validado: **prefill `0.80 → 17.60 t/s` (22×) e geração `0.54 → 11.34 t/s` (21×)** no ENSO `ctx=32768` na 8700G/780M GFX1103 DDR5-8000. Auditoria `02/09 pos-plan` considerou fechamento P0-P6 **otimista**: ~40% do hot path (`MoE 38ms + GDN 30ms`) não tinha sido atacado. Segunda onda re-estimou teto físico: `4.36GB/token / 110GB/s = 39.6ms` só de leitura → **15-18 t/s realista** no artefato atual, **20 t/s só com sidecar** (router F32→Q8 -185MB + GDN Q5/6→Q4 -0.34GB), **25 t/s = meta estendida com MTP**.

## 2. Linha do tempo (o que cada audit disse)

| Audit/Handoff | Veredito |
|---|---|
| `AUDIT-2026-08-30-qwen4exp-vulkan-prefill` (Fase prefill) | Baseline: 446 tok em 446× decode serial, `520 waits/token`, `2230 dispatches`, `325ms` só kernels, `171ms` MoE. Sem prefill. |
| `AUDIT-2026-09-01-qwen4exp-implementacao-pos-auditoria` | Corrige causa raiz anterior `ssm_a = -exp(A_log)` (antes `exp(-exp(A_log))`) → `gdn_out RMS 0.03 → 2.5e-8`. Falso loop thinking/Nothink resolvido. |
| `AUDIT-2026-09-01-qwen-vulkan-gfx1103-smoke` | Primeira leva `DP4/rows4`: `Q4 40.7→4.6ms` (9×), `2.10→7.57 t/s` (+3.6×). ROWLIST `4.21→2.89 t/s` rejeitado. |
| `AUDIT-2026-09-02-qwen-vulkan-pos-plan` | **Auditoria destrutiva**: P0 parcial (sem baseline versionada p50/p95/clocks/ISA), P2/P3/P5 parciais (MoE fundido só em batch, IQ2 rows4 sem `OpSDot`, GDN 4 dispatches, QSA serial, head tiled no-op N=1). `MOE_ROWLISTS/OUTPUT_TILED/ARGMAX` quarentenar. |
| `AUDIT-2026-09-02-qwen-vulkan-pos-plan-RESOLUCAO` | Resolve processo: parser bool unificado, `auto_chunk` default (128/64/32/16/8/4/1), startup policy line, IQ2 `dotPacked4x8EXT`, fused decode tentativo. |
| `AUDIT-2026-09-02-qwen-llama-cpp-vulkan-vs-ds4` + `rerun` | `llama.cpp vulkan 159b741`: **ENSO `33.6 / 16.3 t/s`** vs DS4 `10.71 / 10.16` (3.14×/1.60×), `pp128 95.0 vs 11.95` (7.95×). `GDN 2.5ms vs 30.85ms`, `GET_ROWS/CPY 5.2ms` detectado. Gap decod. é estrutural. Rerun pós P2.2/P2.3: DS4 `13.91/10.22` = 41%/62% do llama. |
| `AUDIT-2026-09-02-qwen-vulkan-8700g-segunda-onda` | **Re-baseline limpa** `env -i DS4_DESKTOP_FRIENDLY=0`: `prefill 10.71 gen 10.16`, token P25 `93.4ms GPU /96.75ms tot 2254/1882`, sweep 128→1024 `11.97→9.56` prefill. Estima orçamento. Backlog P0-P8 reordenado. Base p/ `plan_qwen §142`. |
| `AUDIT-2026-09-02-qwen-moe-fused` + `qwen-barriers` | Fusão MoE/Q4 argmax/barriers promovida por partes, cada uma com gate parity+smoke+A/B. |
| `HANDOFF-2026-09-02-qwen-optimization` | Consolida toda sessão 02/09: F1→F3→F1c→F2 v2. Próximo = refinamento F2 (tiles M×K) ou P3 QSA batched. |

## 3. Benchmarks — inicial vs atual

**Hardware fixo:** 8700G 780M RADV PHOENIX GFX1103 12CU Wave32, Vulkan 1.4.350/1.4.348 Mesa 26.1.3, subgroup 64, `coopmat + dot4x8` ok, `READ 108-110GB/s COPY 96-98GB/s`, binário SHA como identidade (worktree suja).

| Marco | prefill t/s | geração t/s | nota / evidência |
|---|---|---|---|
| **Baseline 30/08 audit** | 0.80 (446 tok long) | 0.54 | `Hello -n1` 2.10 t/s, 520 submits, 2230 disp, `qwen-executor-prefill-...log` `85cbc9...` |
| Fase A (1 submit/chunk, scratch persist) | 2.44 (`-n1` profile) | 2.38 | 1 wait/chunk, leak `shared_scaled` fix |
| Fase B chunk=4 batch causal | 3.29 | 3.16 | `+311%/485%` vs audit, `GTT 48MiB`, parity `chunk 4vs1` fix `plane_tokens` |
| C1 ROWLIST opt-in | 3.68 (+11.9% vs 3.29) | 3.15 (0%) | `15480/0` mas logo rejeitado em A/B largo |
| **1a leva DP4/rows4 (Q5 rows4)** | 8.54 | 7.57 | `Q4 40→4.6ms`, `Q5 198→24ms`, `QSA 77→19ms` `/tmp/qwen-8700g-current-clean...` `e8d003a4...` |
| **Pos-plan limpo (audit 2a onda)** | **10.71** | **10.16** | ENSO `23→48tok ctx32768 temp0 seed42` 93.4ms GPU (MoE 38.00 40.7% + GDN 30.85 33.1% + HC 11.5% + QSA 7.8% + logits 4.48) 2254/1882 `/tmp/qwen-8700g-current-profile...` `6b9237bd...` Prefill N128: 10.655ms 11.95 t/s 52k disp (4608× GDN rec+ssm_out, 1536× QSA) |
| Pós P2.1 norm-once (IQ2 dot + GDN inv) | 12.02 | 10.08 | IQ2 15.85ms (era 16.74 -0.89ms), GDN 30.74 (-0.14ms) |
| **P0/P2.2/P2.3 fechado (baseline p50 5×)** | **13.91 p50** | **10.22 p50** | `+29.9%/+0.6%` vs audit, `GDN 30.85→27.5ms (-10.9%)`, `gdn_prefill_batch 36/36`, `14k→359 disp` `baseline-gfx1103-20260902.md` SHA `qwen-p0-...` |
| **F3 GDN column-shard** | **14.36 p50** | **10.36 p50** | Rec decode `7.18→62-68µs/layer`, prefill 75tok `288→113.5ms (-61%)`, 36 disp GDN, stream idêntico `qwen-f3-sweep.csv` |
| **F2 v2 grouped block-major PROMOVIDO** | **17.60** (limpo) vs 15.98 ctrl +10.1% | **11.34** vs 11.35 (~0) | `batch_moe 2119→1685ms (-20.5%)` down -44.6% gate+up -13.3% `cbf91e11...` `qwen-f2-*.sha256` parity `15480/0` |

**vs llama.cpp:** 10.71/10.16 → 13.91/10.22 → 14.36/10.36 → **17.60/11.34** vs llama `33.6/16.3` = **31%→41%→42%→52% prefill**, **62%→62%→63%→69% geração**. `pp128` sintético 95 vs 11.95 ainda 7.95× (artefato diferente, não meta).

Microbench após F3: `Q6 2560→640 0.063ms`, `IQ2 sel10x 0.226ms`, `IQ4 sel10x 0.383ms`, `Q4 output p50 4.69ms p95 5.22ms` — MoE ~20-24GB/s vs head 78GB/s (espaço em MoE).

## 4. O que DEU CERTO e ganhos

| Entrega | Ganho medido | Como |
|---|---|---|
| **Executor default sem flags** | de `DS4_QWEN_VULKAN_EXECUTOR=1` + 5 flags p/ zero flag | `ds4.c:70089` auto, 92 vars → policy line `prefill=auto_chunk ... quarantined` |
| **Prefill batch causal + chunks** | `0.80→3.29` (+311%) e `3.29→10.71→13.91→17.60` | `qwen_vulkan_executor_eval_batch`, `plane_tokens`, `x->vulkan_batch_cap`, `auto_chunk 128` p/ `MemAvail 14.9GiB` |
| **Rows4/DP4 (Q4/Q5/Q6/IQ4)** | `Q4 40.7→4.6ms`, `Q5 GDN 198→24ms` (-87%), `QSA 77→19ms`, `output 4.45ms @76GB/s` | `vk_matvec_*_dp4_rows4` Wave32 LDS `qwen-8700g-current-profile` |
| **IQ2 selected rows4 dotPacked** | `16.74→15.85ms -0.89ms` decode, `spirv-dis OpSDot` ok | `vk_matvec_iq2_xs_q8_k_selected_rows4.comp` `GL_EXT_integer_dot_product` `5a4ff3e9...403ee` |
| **GDN norm once + álgebra** | `7.21→7.06→3.74ms` rec, `30.91→27.5→~22ms` GDN | `q/k_inv` 1×/qk_head (32 lanes), identidade `q^T S' = q^T S_d + (q^T K) delta` 2R+1W |
| **GDN prefill batched** | `14.075→359 disp` GDN, `52k→23k` tot, `12.71→14.05 t/s` | 1 dispatch/layer + `ssm_out` batched, `gdn_prefill_batch 36/36 SELECTED` |
| **GDN column-shard F3** | `103-111→62-68µs/layer`, `288→113ms` (-61%) sem divergência `GDN 17/0 prefill 45/0` | Estado transposto `128×128` em shards 32 lanes×4 rows VGPR, RMS separado, `1R+1W`, parity idêntico |
| **MoE fused batch** | Pass `15480/0` ambas rotas, Mid `4.7e-07` | `gate+up+SwiGLU→mid` + `down+reduce` com tile Wave32, default em `ds4_vulkan.c:3720` |
| **Grouped MoE v2 block-major** | **`2119→1685ms -20.5%`**, prefill `15.98→17.60 +10.1%` | Pesos 1 bloco staged (~2KB LDS), entradas em loop interno, `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=1` default, `15480/0` |
| **Barriers** | `2110/1726→2110/1690` (-36) e `2254/1918 vs 2206` (-288) sem divergência `Hello -n8 I have a...` | Ledger RAW/WAR/WAW: D3 (`z/alpha/beta`), `conv→coeff`, `select→Q8`, `routed→shared`, `reduce→inject`, `QSA proj` NOBARRIER |
| **Lifecycle/estabilidade** | Zero `DEVICE_LOST/GPUVM/fence` nos gates finais, `GTT 52→50MiB` estável, `1956/0` parity full | `BDA tables` pers, `scratch` sess, `shared_scaled` leak fix, `FULL parity` guard, fallback silencioso com contadores |

## 5. O que DEU ERRADO e por quê

| Fracasso | Causa raiz | Evidência |
|---|---|---|
| **MoE fused decode N=1** quarentenado (`DS4_QWEN_EXPERIMENTAL_MOE_FUSED_*` off) | Fused escalar sem `dotPacked` + LDS por linha, custo decode `38.00→47.30ms +9ms`, IQ2 `20.76 vs 15.85µs` | `qwen-profile-fused.log`, `plan_qwen §142` — batch vence, decode perde; promoção só por shape quando `≤25ms→≤22ms` |
| **IQ2 fused v1** ainda escalar | Não usava `dotPacked4x8EXT`, `spirv-dis` sem `OpSDot` | Audit pos-plan §2 + segunda onda §3.3 |
| **F1a matvec sem LDS** revertido | `187.7 vs 168µs` IQ2, `285 vs 281µs` IQ4 — LDS coalescido vence na 780M | `plan_qwen §142.18` |
| **F1c F32 vec4 `mul_mat_vec`** quarentenado | `214.5 vs 95.7µs/disp` (2.24× pior) — F32 extra + sem dot int | `plan_qwen §142.21`, `qwen-f1c-binaries.sha256` |
| **F2 v1 entry-major** rejeitado | LDS `13.6KB → 4 WGs/CU` ocupação collapse, `batch_moe 2119→3893ms` | `§142.23` |
| **ROWLIST inicial (C1)** `+11.9%` só no small | Não era grouped GEMM Strix: `u32x4 16B` + `entry_of`, 1 WG/linha, 2 buffers F32, `97→312ms` no A/B largo | Audit 8700G §3.6, `plan_qwen §142.6` — Strix reusa tile `8/16/32` linhas |
| **Output tiled Q4_K** `N>=8` no-op | Executor só `N=1` (`last_output`), microbench `35→107/236ms` p/ N=8 | `AUDIT pos-plan §5` `ds4_vulkan.c:2548` |
| **Output argmax fused** `DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1` | Paridade sint `10/0` ok mas autoregressivo `Hello -n8` divergiu (`t vs the`, `We've vs Ids4`) — redução F32 associativa + buffer logits | `AUDIT moe-fused` logs `56e88f...`/`f6af84...` `fb5afe...` |
| **GDN tile 128×32 LDS v3** descartado | `145→243µs/layer` ocupação > tráfego | `plan_qwen §142.14 P2.2` — final ficou register decay + K/Q shared |
| **GDN multi-output** não entregue | Ainda 4 dispatches (QKV+z+alpha+beta) c/ mesma ativação Q8_K, não 1 dispatch BDA row-range | Audit pos-plan §3 |
| **QSA batch** não entregue | `for(t) qwen_vulkan_full_attention_device` → N128: 1536 grupos, `16.8k disp` projeção | `AUDIT 8700G §3.5` |
| **PREFILL_AUTOTUNE** falso | Só `max chunk que cabe` (128/64/32...), não mede tempo | `ds4.c:53473` |
| **Barriers** sem ganho tput | `10.67 vs 10.76 t/s` dentro do ruído | `audit barriers` — manter p/ correção não p/ perf |
| **Flags** `MOE_ROWLISTS/OUTPUT_TILED/ARGMAX` `=1` vs `false` ativa por engano, drift testes/scripts | Parser inconsistente (`only "1"` vs `0` vs `false`) + `tests/test_qwen4exp_vulkan_session` exigia flags legadas | Resolvido c/ `ds4_qwen_parse_bool_str` + `qwen_vulkan_print_policy()` |

Infra: `BTRFS csum failed inode 4080090` (`corrupt 60→61`, `GTT 52MiB`), `Fence fallback timer`, `VM non-zero when fini` históricos, `llama.service 203` loop — não causa provada de reset pino `BP_SYS_RST_L` 23:25, mas motivou `VK_ICD_FILENAMES` fixo, `mem_info_gtt_used` check, `timeout` e partição parity.

## 6. O que FALTA FAZER (P0-P8 da 2a onda, `plan_qwen §142.6`)

| Prior. | Entrega | Meta / Gate |
|---|---|---|
| **P0** | Medição inequívoca: `enum path_result` + contadores `attempted/selected/fallback` + `selected_path_id` no profiler + p50/p95 `4+32tok ×5` + clocks/temp/GPU busy/gaps `end→begin` | `docs/measurements/baseline-gfx1103-20260902.md` já tem template, falta preencher 5× pós-F2 `cbf91e11` c/ `env -i` |
| **P1** | MoE packed-dot real: fused v2 c/ `dotPacked4x8EXT` + down IQ4 fused, layout intercalado `[expert][tile][block][gate][up]` via sidecar | **MoE `38→ ≤25ms → ≤22ms`** sem divergência, `spirv-dis OpSDot` no fused |
| **P2** | GDN v2 já feito (F3), refinamento GDN Q5/Q6 pesos sidecar | `GDN 30.85→ ≤22ms` (rec ≤4ms) já `62-68µs`, final ≤20ms após pesos |
| **P3** | **Grouped MoE prefill v2 refinado** (próximo): tiles `M×K` + microbench MMVQ | Vencer todas formas N=32/64/128/256 profund 0/1k/8k, já `−20.5%` mas refinamento pendente |
| **P4** | QSA batched real (eliminar `for t`) + KV dequant 1× + `P` hoist | `qsa_proj 4.89ms` + `qsa_out 1.78` batched, `16.8k→~132 disp` |
| **P5** | HC/shared fusion (RMS+Q8 matvec, 4 streams, SiLU/scale) | `HC 11.5→8-9ms`, shared `4.47→~3ms` |
| **P6** | **Sidecar quant mista** (router F32→Q8, GDN Q5/6→Q4_K, HC Q8→Q6) versionado `model hash × layout × GPU family` | `-0.185GB` router + `-0.34GB` GDN p/ cruzar 18-20 t/s, gate NLL + top-10 agreement + estado GDN |
| **P7** | Submissão/driver: graph replay (`param buffer`/`indirect`), Mesa RADV novo via `VK_DRIVER_FILES`, `DS4_DESKTOP_FRIENDLY 0 vs1` | Gap `~94ms` já GPU-bound, mas `1882` barriers ainda redutível |
| **P8** | **MTP** (>1 tok/pass) c/ snapshot/rollback GDN/PLE/QSA break-even | `tokens/(draft+verify) > decode_base`, só após P6 |

Política pós-audit: **1 rota produção** (seleção auto `fingerprint × family × shape`), experimentos só `DS4_QWEN_EXPERIMENTAL_*` (`DISABLE_*` c/ prazo), toda otimização prova `spirv-dis OpSDot` + histograma hot path.

## 7. Próximo passo imediato (handoff)

**F2 refinamento** (tiles `M×K` + microbench `MMVQ`) **ou** **P3 QSA batched** — cada um com A/B p50/p95 + `selected_path_id` + parity `15480/0` `16/0` `44/0` antes de promoção. F1 encerrado.

F2 v2 já default: `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=0` para voltar ao `selected`. Binário corrente preservado sem commit — publicar `docs/measurements/qwen-f2-*.sha256` e 5 runs `env -i DS4_DESKTOP_FRIENDLY=0 -c 32768 --think -n 48 ENSO`.

Reprodução:

```bash
env -i PATH="$PATH" HOME="$HOME" DS4_DESKTOP_FRIENDLY=0 \
  ./ds4 --vulkan -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 32768 --think --temp 0 --seed 42 \
  -p "Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade." -n 48

# A/B F2
DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=0 ./ds4 ... # vs default (grouped)
# perfil
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 ./ds4 ... -n 4
```

## 8. Notas operacionais

* P0-P6 fechados p/ executor local, M1/M2/meta `15-18 t/s` atingidos; WMMA não habilitado (decode N=1). **TP-EP Qwen fora deste fechamento** (sem 2o nó/ownership).
* Pré-teste obrigatório: `hostname/kernel/Mesa/RADV/vulkaninfo --summary/GTT/VRAM/dmesg` + `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` + `timeout` + `SHA` log (protocolo `plan_qwen §142.13`).
* Não limpar worktree; não adicionar novos `DS4_QWEN_VULKAN_*` públicos — usar tabela interna.
* Artefatos: `docs/measurements/baseline-gfx1103-20260902.md`, `qwen-f2-*.sha256`, `qwen-p0-baseline-*.log` (p50/p95), `/tmp/qwen-f2-enso-clean-*.log` (promoted, SHA `qwen-f2-promoted.sha256`).

---
*Documentado antes de novo teste GPU que possa causar DEVICE_LOST (exigência 02/09). Próxima sessão retoma por `HANDOFF-2026-09-02-qwen-optimization.md` topo.*

---

## 9. Apêndice — Achados exclusivos do `llama.cpp` (NÃO são do DS4)

> **Todo este apêndice é medição/código do `llama.cpp` Vulkan.** Serve para comparar e copiar técnicas, não para atribuir desempenho ao DS4. Host idêntico: Ryzen 7 8700G / Radeon 780M (RADV PHOENIX GFX1103, 12CU) / DDR5-8000, Mesa 26.1.3 Vulkan 1.4.350. `llama.cpp` commit `159b741427337a2e9a58b08121001545d66b5825` (`b10774-159b74142`, bin `5c04648f...`), build Release `GGML_VULKAN=ON` `glslc 2026.2`. Harness: `tools/qwen-vulkan-bench.sh` em `/home/terminator/llama.cpp`. DS4 comparado: `c50e4d40` bin `d286a41f...` (depois `cbf91e...`), mesmo GGUF `UD-Q2_K_XL 73.44GiB` `ctx 32768 temp 0 seed 42`.

### 9.1 Benchmarks fim-a-fim (mesmo prompt ENSO)

| cenário | `llama.cpp` | DS4 antes → depois | vantagem llama |
|---|---|---|---|
| ENSO conversacional `prompt` | **33.6 t/s** | 10.71 → 13.91 → 17.60 | 3.14× → 1.91× |
| ENSO `generation` | **16.3 t/s** (60.5ms decode, logger 61.5/59.6/60.3 ms) | 10.16 → 10.22 → 11.34 | 1.60× → 1.43× |
| `pp128` sintético `llama-bench -b512 -ub512` | **95.04 ±0.99 t/s** | 11.95 (DS4 N128) | 7.95× |
| `pp32/64/128/256` | 54.26 / 67.69 / 86.71 / 112.58 t/s | — | — |
| `tg32` decode sintético `b {128,256,512} ub {128,256,512}` | **15.96–16.25** (melhor 16.25 `b256/ub512`) | — | variação <2% — decode é 1 seq, não batch |

> `pp128` não substitui prompt real (chat template + thinking mudam tokens/grafo). Comparação justa é ENSO.

### 9.2 Decomposição por operação — decode ~60.5ms no llama vs 96.75ms DS4

Média de 3 tokens steady-state (`GGML_VK_PERF_LOGGER=1`):

| operação `llama.cpp` | tempo/token | DS4 equivalente | delta |
|---|---:|---:|---:|
| `MUL_MAT_VEC q5_K 10240×2560` | 5.64 ms | GDN Q5 12.58 + QSA | — |
| `MUL_MAT_ID_VEC iq2_xs` (MoE) | 5.44 ms | MoE IQ2 15.85–16.14 | **+10.57ms 2.9×** |
| `MUL_MAT_ID_MUL iq4_nl` (MoE) | 4.97 ms | MoE IQ4 13.45 | **+8.48ms 2.71×** |
| **MoE roteado subtotal** | **10.53 ms** | **29.59 ms** | **+19.06ms 2.81× (61% do gap)** |
| shared `q5/k 640×2560` + GLU | ~1.41 ms (1.21+0.13+0.029) | 4.66 ms | +3.25ms 3.3× |
| `MUL_MAT_VEC q6_K 2560×6144` | 4.41 ms | GDN Q6 8.03 | — |
| `MUL_MAT_VEC q8_0` (2 formas) | 6.67 ms | HC Q8 6.32 | — |
| `GDN QKV/Z Q5 + ssm_out Q6` | **13.45 ms** | **20.68 ms** | **+7.23ms 1.54×** — correção do audit `vantagens` |
| `GATED_DELTA_NET` (core recorrência) | **2.50 ms** (2.49/2.48/2.53) | **3.74 ms** | +1.24ms — **não é 27.5 vs 2.5** |
| `SSM_CONV_SILU` | 0.29 ms (0.33/0.22/0.32) | 1.50 ms (DS4 conv) | +1.21ms |
| `MUL_MAT_VEC q4_K 248320` | 3.00 ms (3.00/2.99/3.00) | 4.45 ms | +1.45ms |
| `GET_ROWS` | 2.84 ms | — | — |
| `CPY` | 2.33 ms | — | 5.17 ms juntos = overhead roteamento MoE, mais promissor que tile |
| `MUL+SCALE+SIGMOID` | 2.17 ms | — | — |
| `FLASH_ATTN_EXT` | 0.16 ms | 0.54 ms QSA attn | atenção não é gargalo decode |

**Correção crítica (audit `vantagens` §3):** `llama.cpp` constrói GDN em 7 nós (`qwen4exp.cpp:443/867/887/936/952/954/962`): QKV/Z, beta/alpha, conv/SiLU, L2 Q/K, recorrência, RMS/gate, `ssm_out`. `GATED_DELTA_NET` ≠ estágio `attn_gdn` DS4 (30.85ms). Comparação normalizada acima.

Valores detalhados llama por token (para auditoria): IQ2 `5.54/5.40/5.37`, IQ3 `0.129/0.13/0.13`, IQ4 `5.11/4.93/4.84`, shared Q5 94× `1.31/1.22/1.21` + GLU `0.132`, GDN Q5+Q6 `13.45` média.

### 9.3 Microbenchmarks de profundidade e Flash-Attention (llama.cpp)

Protocolo `-p512 -n32 -d 0,8192,16384,24576 -b512 -ub512 -r1`:

| profundidade | pp512 | tg32 |
|---:|---:|---:|
| 0 | 128.00 | 16.16 |
| 8192 | 111.09 | 14.73 |
| 16384 | 86.85 | 13.46 |
| 24576 | 72.47 | 12.58 |

Referência p/ qualquer mudança KV/atenção: melhoria deve achatar inclinação, não só d0.

FA / KV em `d16384`:

| config | pp512 | tg32 |
|---|---:|---:|
| f16 `-fa on` | 87.74 | 13.52 |
| f16 `-fa off` | 101.38 | 6.75 |
| q8_0 KV `-fa on` | 103.99 | 13.43 |

→ No 8700G, FA é essencial p/ decode (`6.75→13.52` 2×), mas prefill `-fa off` é 15.5% mais rápido. Q8 KV +18.5% prefill, sem efeito decode (MoE/GDN dominam). Deve ser A/B auto por profundidade, não flag manual.

### 9.4 Soluções interessantes do llama.cpp que o DS4 quer copiar

**a) Família `mul_mat_vec` parametrizada** (`mul_mat_vec_base.glsl:89-92`, `ggml-vulkan.cpp:5292`): `BLOCK_SIZE/NUM_ROWS/NUM_COLS` + `rows_per_wg`=4 em RDNA3, ativação em vetores/registradores (`mul_mat_vec.comp:45-114`), loop K unroll blocos 4→2 (`160-240`), redução por subgroup (`base:93-128`), `MUL_MAT_ID_MUL` fused (`ggml-vulkan.cpp:17730`), escala router no epílogo (`base:104-115`), quant Q8_1 + integer dot p/ K≥2048 (`9550/10586`) inclusive Q5_K — nome `MUL_MAT_VEC` é nó lógico, não shader interno. DS4 hoje: LDS + 2 barreiras/bloco (`vk_matvec_iq2_xs_q8_k_selected_rows4:91-170`, `iq4:72-115`) + BDA lookup no loop (`98-104`/`78-84`) vs offset estável no llama (`base:47-86`) → `28-34GB/s` DS4 vs `556-573 GFLOP/s` llama IQ2.

**b) MoE prefill matricial por expert** (`ggml-vulkan.cpp:10216/10365/10504/10531`): `count → compact/hoist ids 16b → reuse scratch → quant Q8_1 se dot → ggml_vk_matmul_id por expert`. DS4 ainda `[token][slot][mid/out]` (`ds4_vulkan.c:3795`) — kernels selected p/ todos pares, não GEMM. Medido: llama batch 42 `592ms (14.1ms/tok)` e 28 `340ms (12.2)` vs DS4 75tok `2151ms (28.7ms/tok)` 2× mais caro. `row-lists` Strix `+8-11%` via `prefix-sum/scatter` 1× vs scan por WG.

**c) GDN column-sharded** (`gated_delta_net.comp:95/65/184`): partição `(head, seq, col_group)`, `ROWS_PER_LANE` em VGPRs (`95-114`), redução subgroup (`65-92`), grava 1× no fim (`184-188`). Decode muitíssimo mais paralelo que DS4 (48 WGs longos, 256 threads/head, 2R+1W ainda). Prefill llama `7.6/5.4ms` (chunks 42/28) vs DS4 `288ms` (loop token → recarrega estado T vezes) — técnicas: estado column-major em registradores, core separado de RMS/gate, `SSM_CONV+SILU` fundido (`ggml-vulkan.cpp:17761`, 0.29ms).

**d) Seleção por forma/hardware** (`ggml-vulkan.cpp:5274/9550`): fabricante+arch+tipo+K,N,rows+dot/subgroup/coopmat+custo quant. DS4 usava flags; política desejada: rota auto `(family, quant, M,N,K,align,TP)` + micro-autotune + cache por fingerprint.

**e) Executor com hazard/fusões** (`ggml-vulkan.cpp:15701/18011/17702/17619`): registra `read/write ranges`, só barreira em RAW/WAR/WAW real, reordena grafo, forma `MULTI_ADD/MUL_MAT_ADD/MUL_MAT_ID_MUL/RMS_NORM_MUL/SSM_CONV_SILU/top-k`, agrupa submissions p/ overlap CPU/GPU. DS4: `ALL→ALL` global por dispatch (`vk_pipeline.c:587/661`) + `NOBARRIER` manual (`540/684`) → `2254/1882` decode, `23566/20482` prefill 75 — audit `vantagens §8` propõe IR C c/ `ownership+external_fence` p/ TP.

**f) Fork Strix Halo** ([Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp), `BRANCHES.md`): `rowlists+grouped 8-11%`, `BM64 +1.3%`, `SMALLN ~0%`, `TILE16 -3.8%`, `packed INT -8.5%`, `scale epilogue +4%`, `silu*mul +0.76% E2E`, `concat 32×32 LDS 12.4×`, `KV dequant-once 2.6× deep prefill`, `P-hoist`. DS4 será `matvec_quant_gfx11` c/ `quant_type/activation_type/rows_per_wg/cols_per_wg/subgroup` sem LDS p/ K=640/2560, base expert hoisted, variantes só quando microbench vencer na forma real.

**g) Outros detalhes llama:** `GET_ROWS/CPY` já somam `5.2ms` (alvo fácil), `TOPK_MOE` 0.23ms vs DS4 router 0.35ms, `FLASH_ATTN` pré-carregado c/ `dequant-once` p/ scratch transposto, `P` hoisted fora tile loop, `wave32` só se device suporta (DS4 780M = 64, não copiar Strix cegamente).

### 9.5 Orçamento DS4 vs llama (audit vantagens §15)

| marco | GPU/E2E | t/s |
|---|---:|---:|
| DS4 atual (F2) | 91.6ms GPU; 97.9ms E2E (10.22) | 10.22 |
| MoE local corrigido (P1) | 68-74ms GPU | 13.0-14.5 |
| + denso GDN+conv (P4) | 60-66ms GPU | 14.5-16.0 |
| + planner/HC/QSA (P5-6) | 58-64ms E2E | **15.5-17.2** ≈ paridade llama |
| 20 t/s | ≤50ms E2E | precisa menos bytes ativos |
| 25 t/s | ≤40ms | abaixo roofline `4.36GB/101.9GB/s=42.8ms` — impossível 1tok/pass c/ artefato atual |

Arquivos brutos llama em `/tmp` recriáveis via harness: `llama-qwen-enso-clean-*.log`, `llama-qwen-enso-vkprof-*.log`, `llama-qwen-bench-*.md` (`prefill/bub/decode/depth/fa/q8kv`).
