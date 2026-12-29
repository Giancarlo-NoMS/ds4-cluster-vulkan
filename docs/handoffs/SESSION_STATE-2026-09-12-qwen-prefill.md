# Session checkpoint — 2026-09-12 — Qwen prefill: auditoria vs llama.cpp + P0/P1

Date: 2026-09-12
Workspace: `/home/terminator/ds4`
Status: **five prefill changes promoted and verified; nothing in flight.**
The session started from the audit "prefill 24,88 t/s vs llama.cpp
140,6 t/s" and closed with five production defaults, four rejected
candidates documented, and a prioritized backlog.

> **Update (12/09, 22:00) — backlog #1 (router F32) implemented and
> promoted.**  Token-tiled F32 GEMM (4*R rows × TM tokens per workgroup,
> LDS activation tile, exact rows4 FP32 arithmetic): router projection
> **83,45 → 23,87 ms/chunk** (3,5×) and authority **37,38 → 37,86 t/s**.
> Trajectory matrix story/security byte-identical.  Handoff:
> [HANDOFF-2026-09-12-qwen-router-f32-toktile.md](HANDOFF-2026-09-12-qwen-router-f32-toktile.md).
> The sections below keep the pre-update numbers unless noted.
>
> **Update (12/09, 23:15) — backlog #2 (HC) implemented and promoted.**
> Token-tiled Q8_0 GEMM (RR rows × TR tokens por wave, decodificação dos
> pesos hoistada para o load) com geometria por forma: `(5,12)` para
> contração (HC down) e `(3,16)` para expansão (HC up, shared down).
> `batch_hc_down` 94,06 → 63,55 ms/chunk, `batch_hc_up` 116,86 → 95,62 e
> `batch_moe_shared_down` 21,51 → 16,21 (−57,1 ms/chunk nos três);
> autoridade 37,53/37,61 (rollback) → **38,46/38,51 t/s**, decode 15,45.
> Matriz story/security byte-idêntica, ilha `max_diff=0`.  Handoff:
> [HANDOFF-2026-09-12-qwen-hc-q8-toktile.md](HANDOFF-2026-09-12-qwen-hc-q8-toktile.md).

## 1. Where we stopped

Promoted defaults (all bit-exact / trajectory-identical, all with `=0`
rollback):

| # | change | rollback | effect (story ctx2048) |
|---|---|---|---|
| 1 | token-tiled Q5_K/Q6_K × Q8_K GEMM | `DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0` / `..._Q6_TOKTILE=0` | prefill 24,88 → 35,79 t/s |
| 2 | QSA online attention with 4 heads/WG (GQA sharing) | `DS4_QWEN_QSA_ATTN_H4=0` | 35,79 → 36,54; attention 203,5 → 109,5 ms/chunk |
| 3 | grouped MoE down IQ4_NL with 16 rows/WG (per-block staging) | `DS4_QWEN_MOE_IQ4_R16B=0` | 36,54 → **37,38 t/s**; down 764,3 → 684,6 ms/chunk |
| 4 | router F32 token-tiled GEMM (R=4, TM=8/16, LDS activation tile) | `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0` | 37,38 → **37,86 t/s**; router projection 83,45 → 23,87 ms/chunk |
| 5 | Q8_0 token-tiled GEMM (RR×TR, decode dos pesos hoistado; `(5,12)` contração, `(3,16)` expansão) | `DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0` | 37,53/37,61 → **38,46/38,51 t/s**; HC down 94,06 → 63,55, up 116,86 → 95,62, shared down 21,51 → 16,21 ms/chunk |

**Current authority** (story ctx2048, fixed token 54767, 32 gen, 31 steady,
`tests/long_context_story_prompt.txt`):
**prefill 38,2–38,5 t/s / gen_steady 15,45 t/s** (após backlog #1+#2; reps
38,46/38,51/38,20; mesmo A/B com rollback do Q8: +1,5–2,5%).
Session start: 24,88 / 15,57.  Decode is unchanged.

Trajectory matrix with the three defaults (story/security ×
128/512/2048/8192, fixed token, `--show-output`): **byte-identical** to the
pre-promotion baseline; incremental prefill t/s:
story 22,15 / 30,28 / 42,14 / 42,09;
security 22,56 / 29,76 / 39,51 / 41,36.

## 2. Current chunk profile (story ctx2048, M=128, promoted defaults)

Median chunk GPU ~2,66 s (pré-Q8 ~2,72 s; baseline at session start:
4,43 s).

| stage | ms | notes |
|---|---:|---|
| `batch_moe` | 1557,1 | 58,6% |
| – `batch_moe_gate_up` (IQ2_XS 47 + IQ3 1) | 774,6 | geometry hypotheses exhausted |
| – `batch_moe_down_matmul` (IQ4_NL) | 674,2 | R16B promoted |
| – router F32 + shared | 94,9 | router 23,9 (promoted); shared total 71,0 |
| `batch_attn_gdn` | 530,8 | qkv 181,0, ssm_out 130,8 (toktile) |
| `batch_attn_qsa` | 347,7 | attention 109,8 (H4), proj ~184 |
| `batch_hc_attn` + `batch_hc_ffn` | 194,1 | Q8 toktile promoted (was 248,9) |
| `batch_hc_down` + `batch_hc_up` | 159,2 | was 210,9; `norm` 19,5 + `tail` 16,8 |

## 3. Campaign results

| step | result | record |
|---|---|---|
| auditoria DS4 vs llama.cpp | 24,88 vs 140,6 t/s (ub512) no mesmo prompt; gap é estrutura de kernel (densos 11–32×, MoE 1,7–3,4× no mesmo M) | `docs/audits/AUDIT-2026-09-12-qwen-prefill-vs-llama.md` + `tools/qwen_prefill_compare.py` |
| P0: Q5/Q6 token-tiled GEMM | ilha 4,34–4,72× (`max_abs=0`); qkv 769→181, z 462→107, ssm_out 307→131 ms; matriz idêntica; +43,9% | `HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md` |
| WMMA Q5 v2 (barreira-reduzida) | bit-exato, mas 0,25× do toktile (256 VGPRs / 1 subgroup per SIMD); rejeitado, opt-in | `HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md` §3.1 |
| MoE: FC1024, R16 full-K, staged | FC1024 +11,8% em ctx4096 mas host-bound; R16 3,3× mais lento; staged 1,33× mais lento | `HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md` |
| WMMA atenção dense | correto (ctx128 idêntico), mas 272,6 vs 203,5 ms; 256 VGPRs/1 wave; rejeitado, opt-in | `HANDOFF-2026-09-12-qwen-attention-wmma-dense.md` |
| H4 GQA sharing (atenção SIMT) | 203,5 → 109,5 ms (1,86×), bit-exato; promovido | `HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md` |
| IQ4 rows16 per-block (R16B) | 764,3 → 684,6 ms (1,12×), bit-exato; promovido | `HANDOFF-2026-09-12-qwen-moe-iq4-rows16.md` |
| IQ2 rows16 | bit-exato, sem ganho (755,9 vs 748,1); opt-in | `HANDOFF-2026-09-12-qwen-moe-iq4-rows16.md` §4 |
| Router F32 toktile (R/TM/LDS) | 83,45 → 23,87 ms (3,5×), bit-exato; promovido (+0,62 t/s) | `HANDOFF-2026-09-12-qwen-router-f32-toktile.md` |
| HC Q8_0 token-tiled (RR×TR, decode hoistado) | down 94,1→63,6 / up 116,9→95,6 / shared down 21,5→16,2 ms; ilha `max_diff=0`; autoridade +1,5–2,5%; promovido | `HANDOFF-2026-09-12-qwen-hc-q8-toktile.md` |
| Q8_0 ativação compacta (Q8A) | bit-exato mas ≤0,93× em (2,32); melhor 1,23× em (4,16); rejeitado, ilha | `HANDOFF-2026-09-12-qwen-hc-q8-toktile.md` §7 |
| INT8-WMMA HC down (opt-in) | soma HC 549,6→475,4 ms mas down 70,1 vs 63,6 do toktile; up intocado; rejeitado | `HANDOFF-2026-09-12-qwen-hc-q8-toktile.md` §7 |

## 4. Source changes in the tree

Novos shaders (promovidos):

1. `vulkan/shaders/vk_matvec_q5_k_q8_k_dp4_rows4_toktile.comp`
2. `vulkan/shaders/vk_matvec_q6_k_q8_k_dp4_rows4_toktile.comp`
3. `vulkan/shaders/vk_qwen_attention_indexed_online_batch_h4.comp`
   (HG = spec constant 2/3/4/6/12, default 4)
4. `vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_rows16.comp`
5. `vulkan/shaders/vk_matvec_f32_toktile.comp` (router; TM/R/LDS_X)
6. `vulkan/shaders/vk_matvec_q8_0_toktile.comp` (HC/shared Q8_0; TR/RR)

Novos shaders (opt-in, evidência de hipóteses rejeitadas):

7. `vk_qwen_int8_wmma_fused_q5_k_q8_k_v2.comp` (`DS4_QWEN_WMMA_Q5_V2=1`)
8. `vk_qwen_attention_wmma_dense.comp` (`DS4_QWEN_QSA_WMMA_ATTN=1`)
9. `vk_qwen_moe_grouped_iq4_nl_r16.comp` (`DS4_QWEN_MOE_IQ4_ROWS16=1`)
10. `vk_qwen_moe_grouped_iq4_nl_staged.comp` (`DS4_QWEN_MOE_IQ4_STAGED=1`)
11. `vk_qwen_moe_grouped_iq2_xs_rows16.comp` (`DS4_QWEN_MOE_IQ2_R16=1`)
12. `vk_matvec_q8_0_q8a.comp` (ativação Q8_0 compacta; ilha
    `DS4_QWEN_HC_Q8A_BENCH_ONLY=1`)

Código:

- `ds4_vulkan.c`: pipelines + spec constants + dispatch dos promovidos;
  seleção dos opt-ins; `qwen_moe_iq4_small_pipeline()` R16B→staged→R16→
  fallback; H4 com spec constant; `qwen_f32_toktile_pipeline()`;
  `qwen_q8_0_toktile_pipeline()` e seletor por forma; includes.
- `ds4.c`: allowlist dos envs novos; precedência do Q6 toktile sobre o
  INT8-WMMA do `ssm_out`; markers de diagnóstico `batch_hc_*` (no-op sem
  `DS4_QWEN_GPU_PROFILE`).
- `Makefile`: entradas SRCS/HEADERS/ARTIFACTS dos 12 shaders.
- `tests/test_qwen_vk_microbench.c`: ilhas `ROUTER_F32_TOKTILE`,
  `HC_Q8_TOKTILE` e `HC_Q8A`.
- `tools/qwen_prefill_compare.py`: parser de perfil DS4 × llama.cpp.
- `plan_qwen.md`: blocos datados da auditoria e das cinco promoções.

## 5. Correctness witnesses

- Ilha Q5 toktile: `max_diff=0` vs produção e CPU em M=16..256.
- Matriz story/security × 128/512/2048/8192 byte-idêntica ao baseline:
  `matrix-{story,security}-toktile56.log` (P0),
  `matrix-{story,security}-attnh4.log` (H4),
  `matrix-{story,security}-iq4r16b.log` (default triplo),
  `matrix-{story,security}-routertoktile.log` (router) e
  `matrix-{story,security}-q8toktile.log` (HC, reconferida em 13/09).
- Ilhas bit-exatas: router 48 pontos M=16..512 `max_diff=0`; Q8 toktile
  8 geometrias × 3 shapes × M=128/256/512 `max_diff=0` vs o kernel 2×32.
- Decode M=1 inalterado em todas as promoções (15,2–15,6 t/s).
- Zero fault de GPU em toda a campanha (`amdgpu` fault/reset/timeout e
  GPUVM permaneceram 0).

## 6. Backlog priorizado para a próxima sessão

1. ~~**Router F32** (~84,6 ms/chunk, 12,6× atrás do llama no mesmo M)~~
   **CONCLUÍDO**: token-tiled + LDS (R=4, TM=8/16) → 23,87 ms/chunk,
   37,86 t/s.  Ver
   [HANDOFF-2026-09-12-qwen-router-f32-toktile.md](HANDOFF-2026-09-12-qwen-router-f32-toktile.md).
2. ~~**HC** (~249 ms/chunk): HC down/up Q8_0 [10240→320] e [320→10240]~~
   **CONCLUÍDO**: Q8_0 token-tiled com decode hoistado e seletor por forma
   (`(5,12)` contração, `(3,16)` expansão) → down 63,55 / up 95,62 /
   shared down 16,21 ms/chunk (−57,1 ms), 38,46/38,51 t/s.  Ver
   [HANDOFF-2026-09-12-qwen-hc-q8-toktile.md](HANDOFF-2026-09-12-qwen-hc-q8-toktile.md).
3. **MoE gate/up IQ2** (774,6 ms, o maior estágio): as três geometrias
   testadas (R16 full-K, staged, rows16 per-block) não ganharam — o kernel
   já expõe ILP suficiente.  O caminho real é **batch 512–1024**.
4. **Destravar batch 512–1024**: (a) o chunk grande é **host-bound** pelo
   loop por-token da QSA (o perfil coarse de GPU estoura o pool de
   timestamps em 65535 pares); (b) o fault P1 de continuação pós-2048
   continua sem root cause (não reproduzido nesta campanha; FC512/FC1024
   limpos).  Sem esses dois itens o FC1024 fica em +11,8% (39,84 t/s em
   ctx4096) e não justifica promoção.
5. **Atenção QSA k/v indices**: `batch_qsa_batched_proj` ainda tem k/v a
   ~57 ms cada (a projeção q caiu para ~67 ms com o toktile); verificar se
   k/v usam outro caminho.
6. **WMMA**: não retomar sem mudar o cache QSA para F16 (para
   `coopMatLoad` direto) ou o mapeamento de linhas; os três testes
   (Q5 denso, atenção e HC down) mostraram que o desenho de tile 16×16 +
   epílogo perde para o SIMT com reuso.

## 7. Reprodução

```bash
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf

# autoridade atual (defaults promovidos)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 32 \
  --csv docs/audits/artifacts/qwen-prefill-20260912/repro.csv

# perfil por estágio
DS4_BENCH_FIXED_TOKEN_ID=54767 DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1 \
  ./ds4-bench ... --gen-tokens 8

# matriz de trajetória (2 prompts x 4 contextos)
DS4_BENCH_FIXED_TOKEN_ID=54767 ./ds4-bench -m $M \
  --prompt-file tests/long_context_<story|security>_prompt.txt \
  --ctx-start 128 --ctx-max 8192 --step-mul 4 --gen-tokens 32 --show-output

# rollback de qualquer promoção
DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0 DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE=0 \
DS4_QWEN_QSA_ATTN_H4=0 DS4_QWEN_MOE_IQ4_R16B=0 \
DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0 \
DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0 ./ds4-bench ...
```

## 8. Artefatos

Tudo em `docs/audits/artifacts/qwen-prefill-20260912/` (README indexa):
perfis, CSVs de autoridade, matrizes, ilhas, ISAs (WMMA Q5/atenção),
preflight/dmesg.  Referência cruzada do baseline llama.cpp:
`llama-bench-pp*.log`, `llama-cli-story-ctx4096-ub*.log`.

Os itens #1 e #2 do backlog têm diretórios próprios:
`docs/audits/artifacts/qwen-router-f32-20260912/` (ilhas R/TM/LDS, ISA de
produção, perfis before/after, A/B de autoridade, matriz e FC1024) e
`docs/audits/artifacts/qwen-hc-20260912/` (ilhas Q8 toktile/Q8A, ISA
`(5,12)`/`(3,16)`, perfis HC, A/B de autoridade, matriz e FC1024).

## 9. Estado da máquina

Sem processos `ds4`/`llama`; `GTT` ~41 MiB em repouso; `dmesg` sem
fault/reset/timeout de runtime (só as linhas de boot/display);
`MemAvailable` ~89 GiB.  Nenhuma ferramenta de benchmark nova pendente
além do `tools/qwen_prefill_compare.py`.
