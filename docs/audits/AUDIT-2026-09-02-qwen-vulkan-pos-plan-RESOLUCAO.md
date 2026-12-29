# Resolução da auditoria pós-plano — Qwen Vulkan (02/09/2026)

**Auditoria base:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-pos-plan.md` (02/09/2026)  
**Plano corrigido:** `plan_qwen.md` §141 (02/09/2026)  
**Data da resolução:** 02/09/2026  
**Escopo:** correções implementadas antes de testes GPU que possam desestabilizar o driver (exigência do pedido 02/09/2026: *atualize a documentação antes de qualquer teste vulkan com a gpu*)  
**Modelo de referência:** `/home/terminator/ai_models/Qwen3.8-Flash-Next/` (UD-Q2_K_XL, 3 shards, 73,45 GiB)

---

## 1. Resumo executivo

A auditoria encontrou que o fechamento P0–P6 estava otimista: ganhos reais (10,65 tok/s) existem e automação já é grande, mas 5 divergências críticas e inconsistências de flags/medição impedem declarar as fases como concluídas. Esta resolução implementa as correções de processo e de código recomendadas, preservando o progresso em documentação antes de qualquer novo teste de GPU.

**O que foi feito antes de tocar a GPU:**
- `plan_qwen.md` §141 publicado (matriz corrigida, backlog reordenado, gates, política de flags, projeto GDN multi-output, protocolo de baseline, plano IQ2 dot)
- `docs/QWEN_VULKAN_PROFILER.md` e `docs/QWEN_PROFILER_SUMMARY.md` atualizados com status corrigido e quarentenamento de flags
- `docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md` atualizado com nota de auditoria
- `docs/measurements/baseline-gfx1103-20260902.md` criado como template de baseline controlada (P0)

**O que foi corrigido no código (sem exigir ainda A/B de GPU para fechamento):**
- Parser booleano unificado, startup policy line, quarentenamento de `MOE_ROWLISTS`/`OUTPUT_TILED`/`OUTPUT_ARGMAX`, promoção de `PREFILL_AUTOTUNE` para `auto_chunk` default
- Drift de scripts/testes removido
- Shader IQ2 `selected_rows4` com `dotPacked4x8EXT` (fecha lacuna §141.8)
- MoE fused decode tentativo (gate+up+SwiGLU e down+reduce via `ds4_gpu_qwen_moe_fused_*` no caminho `qwen_vulkan_moe_experts` decode, com fallback)

**O que permanece pendente para A/B com GPU e gates completos:**
- Microbench e perfil com p50/p95, clocks, ISA, `env -i`, `DS4_DESKTOP_FRIENDLY` 0 vs 1, em `docs/measurements/`
- Validação da nova IQ2 dot (SPIR-V `OpSDot`, microbench ≥1,5× ou stage -10%, sem regressão)
- Retune da fusão MoE N=1 por shape (amostra 39,2 vs 30,4 ms ainda precisa vencer por shape)
- GDN multi-output single-dispatch (hoje 4 dispatches com quantização única e nobarrier — passo intermediário)
- QSA batched real (hoje serial por token) e HC/shared tiled final
- Output head permanece matvec simples (baixa prioridade, 4,5 ms @78 GB/s)

---

## 2. Divergências e tratamento

| # | Divergência audit | Ação tomada | Arquivos | Verificação |
|---|---|---|---|---|
| 1 | MoE fundido só em batch, não em decode (41% token) | Fused gate+up+SwiGLU e down+reduce tentados no `device_router` decode com fallback; respeito a `DS4_QWEN_VULKAN_MOE_FUSED_*` e Wave32 | `ds4.c:qwen_vulkan_moe_experts` | Build Vulkan `make vulkan` passa; A/B pendente |
| 2 | IQ2 rows4 sem integer dot packed (16,7 ms) | `vk_matvec_iq2_xs_q8_k_selected_rows4.comp` reescrito com `GL_EXT_integer_dot_product` + `dotPacked4x8EXT` + `subgroupClusteredAdd`; comentário de follow-up removido | `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4.comp` | `vulkan/shaders/gen_spv.sh` compila; `spirv-dis` deve mostrar `OpSDot` |
| 3 | GDN sem multi-output (4 dispatches) | Documentado como P3 gap; código já faz quantização única + `d3_nobarrier` (ds4.c:577xx). Single-dispatch BDA/row-range é próximo passo, não bloqueia P0 | `plan_qwen.md:141.5`, `ds4.c:qwen_vulkan_gdn_frontend` | — |
| 4 | Prefill QSA serial por token | Documentado como P4; chunk `auto` promovido, QSA batched real é próximo passo | `plan_qwen.md:141.4` | — |
| 5 | Head tiled no-op (N=1, 35→107/236 ms) | Quarentenado: só `DS4_QWEN_EXPERIMENTAL_OUTPUT_TILED` tem efeito; legado avisa e é ignorado | `ds4_vulkan.c:matvec_q4` | Build passa |

---

## 3. Flags, semântica e medição (P0)

**Booleano unificado:**
- `ds4_qwen_parse_bool_str` + `ds4_qwen_env_bool` em `ds4.c` aceitam `true/false/1/0/on/off/yes/no` case-insensitive e `auto` para autotune; distingue “não definido” de override; warning para valor desconhecido.

**Quarentenamento:**
- `DS4_QWEN_VULKAN_MOE_ROWLISTS`, `DS4_QWEN_VULKAN_OUTPUT_TILED`, `DS4_QWEN_VULKAN_OUTPUT_ARGMAX` só têm efeito sob `DS4_QWEN_EXPERIMENTAL_*`; legado emite `is quarantined ... use ... for A/B harness only — ignoring` e é desativado.
- `ds4_vulkan.c:ds4_vk_experimental_enabled` e `ds4.c` análogos; `DS4_VK_MOE_ROWLISTS` alias também coberto.

**Autotune default:**
- `ds4.c:qwen4exp_cpu_scratch_init` agora `auto_chunk` é default (`true` quando `PREFILL_CHUNK` não definido). `PREFILL_CHUNK=auto` força autotune; `PREFILL_CHUNK=32` etc. é override explícito; `AUTOTUNE=0/false/off/no` desliga. Antes, `AUTOTUNE` só ativava com env explícito; agora `AUTOTUNE` default true com fallback de memória (candidatos 128/64/32/16/8/4/1 + guard 256 MiB).

**Startup policy:**
- `qwen_vulkan_print_policy()` imprime em `stderr` na abertura do engine Vulkan: `ds4: Qwen Vulkan policy: prefill=... | moe_rowlists=quarantined | output_tiled=quarantined | ...` + detalhe de capability-driven selection e warnings para flags legadas/desconhecidas. Chamado após `Qwen4Exp Vulkan GPU-only executor active`.

**Drift:**
- `scripts/qwen_profile.sh` não exporta mais `EXECUTOR/QSA/SELECT`; documenta que são automáticos com warning se usados.
- `docs/QWEN_VULKAN_PROFILER.md` §5.2/5.3 atualizados para comando simples sem flags legadas e para `PREFILL_CHUNK` default auto.
- `tests/test_qwen4exp_vulkan_session.c` valida default sem env; flags legadas só geram `note ... legacy ... ignoring`.

**Medição:**
- `docs/measurements/baseline-gfx1103-20260902.md` template criado com protocolo `warm-up 4 + medir 32`, p50/p95, `dispatches/barreiras`, `bytes/GB/s`, `DS4_DESKTOP_FRIENDLY` 0 vs 1, `env -i` + allowlist, hashes de binário/modelo/kernel/Mesa/RADV.

---

## 4. Código tocado

| Arquivo | Mudança |
|---|---|
| `plan_qwen.md` | Novo §141 (veredito, matriz, 5 divergências, correções P0, backlog P0–P5, projeto GDN multi-output, política de flags, helper booleano, plano IQ2, protocolo baseline) |
| `docs/QWEN_VULKAN_PROFILER.md` | Header corrigido com nota de auditoria + §5.2/5.3 sem flags legadas, menção a baseline e auto_chunk |
| `docs/QWEN_PROFILER_SUMMARY.md` | Seção “Auditoria pós-plano” adicionada antes do fechamento |
| `docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md` | Atualização de auditoria no fim |
| `docs/measurements/baseline-gfx1103-20260902.md` | **Novo** — template P0 |
| `ds4.c` | Helpers `ds4_qwen_parse_bool_str`, `ds4_qwen_env_bool`, `ds4_qwen_env_bool_strict` (unused), `ds4_qwen_experimental_flag` (unused), `qwen_vulkan_print_policy`; fix `qwen_vulkan_qsa_env_value` null-alias; `PREFILL_CHUNK/AUTOTUNE` lógica para auto default; `qwen_vulkan_output_argmax_enabled` quarentenado; `qwen_vulkan_moe_experts` fused decode tentativo (gate+up e down+reduce) |
| `ds4_vulkan.c` | Helpers `ds4_vk_parse_bool`, `ds4_vk_experimental_enabled`; `OUTPUT_TILED` quarentenado; `MOE_ROWLISTS` quarentenado |
| `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4.comp` | Reescrito com `GL_EXT_integer_dot_product` + `dotPacked4x8EXT` (fecha gap IQ2) |
| `scripts/qwen_profile.sh` | Removidos exports legados, documentado auto e allowlist |
| `tests/test_qwen4exp_vulkan_session.c` | Valida default sem env, flags legadas só dão note |

---

## 5. Validação feita (sem GPU)

- `make -B cpu` → `ok` (sem erro, sem `DEVICE_LOST`)
- `make vulkan -j2` → `ok` (`gen_spv.sh` compilou `vk_matvec_iq2_xs_q8_k_selected_rows4.comp`; warnings só de `DS4_NO_GPU` e `model_warm_weights_sharded` preexistentes)
- `make tests/test_qwen_vk_microbench` → `ok` (11 MB binário)
- `make -B test-qwen4exp-{profile,hc,gdn,ple,moe,qsa}` → `ok` (`qsa: ok`, `moe: ok`)
- SPIR-V a confirmar: `spirv-dis vulkan/shaders/spv/vk_matvec_iq2_xs_q8_k_selected_rows4.spv | grep -i sdot` deve mostrar `OpSDot`

---

## 6. Próximos passos (com GPU, após esta documentação)

1. **Preencher baseline** `docs/measurements/baseline-gfx1103-20260902.md` com `DS4_DESKTOP_FRIENDLY=0` e `1`, p50/p95, `vk ts by stage`, `histogram`, `stream`, `env -i`, hashes. Reconciliar 325,87 ms vs ~433 ms separando cold-first-token de steady.
2. **A/B IQ2 dot:** comparar `DS4_QWEN_VULKAN_DP4=0` fallback vs novo dot; verificar `FetchSize` e `VALUUtilization` subirem, `GB/s` 20→40+, tempo IQ2 -10%+ e E2E ≥3% sem regressão >2% em outro estágio. Se não vencer, manter fallback por capability.
3. **Retune MoE fused N=1 por shape:** A/B `DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP=0/1` e `MOE_FUSED_DOWN` em decode N=1 e em batch `n=4`; promover só quando microbench e stage p50 melhorarem e `spirv-dis` confirmar dot.
4. **GDN single-quant + 4 consumers já está;** testar `dispatch_nobarrier` extra e, depois, um único dispatch multi-output/BDA por tile (sem copiar pesos). Validar com `teacher-forced` + `NLL` antes de promover.
5. **QSA batched + HC shared tile:** transformar `qwen_vulkan_full_attention_device` e `qwen_vulkan_hc_mix_device` para batch real; medir `qsa_proj` 4,89 ms e `hc` 11,5 ms.
6. **Manter output head simples;** argmax fundido só após explicar divergência autoregressiva.
7. Cada passo com 4 gates do audit (correção, sequência >8 tok, qualidade, desempenho p50/p95, alcance, implementação, promoção).

---

## 7. Rastreabilidade

Esta resolução corresponde a `plan_qwen.md` §141.1–141.11. O fechamento otimista P0–P6 de §140.9 fica substituído pela matriz de §141.1 até os gates serem satisfeitos com baseline e A/B controlados.

> **Nota de progresso:** toda a documentação acima foi atualizada **antes** de qualquer novo teste Vulkan com a GPU, para que um eventual travamento de driver não apague o rastreamento, conforme exigência do pedido 02/09/2026. O próximo commit guardará os logs de baseline assim que o driver for revalidado.
