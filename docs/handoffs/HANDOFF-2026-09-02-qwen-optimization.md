# Handoff Qwen Vulkan — PONTEIRO DE RETOMADA (estado em 02/09/2026, salvo para 03/09)

> **RETOMAR POR AQUI:** F1c fechado/revertido (F32 214,5 vs 95,7 µs/disp), F2 grouped
> MoE **v2 block-major PROMOVIDO a default** — prefill 17,60 vs 15,98 t/s (+10,1%),
> `batch_moe` −20,5%, parity 15480/0, streams idênticos. Evidência e hashes em
> `plan_qwen.md` §142.21–§142.24 e `docs/measurements/` (`qwen-f2-*.sha256`).
> Binário corrente: `ds4` `cbf91e11...` (worktree preservada, sem commit, política da sessão).
> **Próximos da fila:** refinamento F2 (tiles M×K + microbench MMVQ) ou P3 (QSA batched).
> Aviso: /tmp é tmpfs — logs de evidência morrem no reboot; números já estão nos docs.

---

# Handoff Qwen Vulkan — retomada após reset (02/09/2026)

## Estado recuperado

O último trabalho antes do travamento estava documentado em
`docs/audits/AUDIT-2026-09-02-qwen-moe-fused.md` e
`docs/audits/AUDIT-2026-09-02-qwen-barriers.md`: MoE gate/up/SwiGLU e down
fundidos já eram default; output Q4_K com argmax fundido continuava opt-in
porque divergiu no teste autoregressivo `Hello`, `n=8`.

O worktree foi preservado deliberadamente. O reboot atual começou às
`2026-09-02 12:00:11 -03:00`. A investigação encontrou um hard reset pelo
pino de reset, mas nenhum evento conclusivo de `DEVICE_LOST`, GPUVM ou reset
amdgpu no intervalo final do boot anterior; os avisos antigos de fence/VM não
foram tratados como causa provada. O binário/modelo não foi substituído.

## Trabalho retomado

Foi implementada e compilada uma segunda leva de elisão de barreiras shader→
shader em `ds4.c`:

- GDN causal conv→coefficients;
- HC reduce→inject;
- Shared MoE routed output→router, router→gate/up e gate→up.

Escapes independentes para A/B, todos desligando somente a otimização
correspondente:

```text
DS4_QWEN_VULKAN_GDN_CONV_COEFF_NOBARRIER=0
DS4_QWEN_VULKAN_HC_REDUCE_INJECT_NOBARRIER=0
DS4_QWEN_VULKAN_MOE_SHARED_ROUTED_ROUTER_NOBARRIER=0
DS4_QWEN_VULKAN_MOE_SHARED_ROUTER_GATE_NOBARRIER=0
DS4_QWEN_VULKAN_MOE_SHARED_GATE_UP_NOBARRIER=0
```

## Validação final

- `make -j2`: build Vulkan completo passou, com apenas warnings preexistentes.
- Gates Vulkan: argmax `10 checks, 0 failures`; MoE `15480 checks, 0
  failures`; GDN `44 checks, 0 failures`.
- Smoke real `Hello`, seed `42`, temperatura `0`, `ctx=32`, `-n 8`:
  default preservou `Ids4 have ads4 problem with the`, terminou `exit=0` e
  mediu `2254 dispatches / 1918 barriers`; controle com todos os escapes de
  barreira em `0` preservou a mesma saída e mediu `2254 / 2206`.
- Nenhum dos dois smokes registrou `DEVICE_LOST`, GPUVM ou novo evento amdgpu.

Logs finais:

- default: `/tmp/ds4-qwen-barriers-lead2-default-n8-20260902.log`, SHA-256
  `f58beed044f33c24ec26a43056aa91aac9c04c9254dcba3a4a8b27bf02eea4ad`;
- controle: `/tmp/ds4-qwen-barriers-lead2-control-n8-20260902.log`, SHA-256
  `583c9d33f09fad4c6b22157aa2477836ea745a6c2768dc9fca2dbd909d1901c2`.

## Próximo passo (registro anterior, substituído pelo fechamento abaixo)

Atacar Q4_K output tiled (`2560→248k`), mantendo o argmax fundido opt-in até
isolar a divergência autoregressiva já registrada. Fazer cada nova mudança
com os três gates, smoke `Hello -n 8`, perfil `DS4_QWEN_PROFILE=1 DS4_VK_TS=1`
e controle pelo escape correspondente. Não limpar/resetar o worktree.

## Fechamento após a retomada

O trabalho foi concluído no escopo do plano Vulkan Qwen de um nó. O build
Vulkan completo (`make -j2`), os testes CPU/reference Qwen e os gates finais
passaram. Os gates Vulkan foram: argmax `10/0`, MoE `15480/0` e GDN `44/0`.

O argmax fundido recebeu uma correção na associação da redução e passou a
paridade sintética, mas a comparação real ainda divergiu; permanece opt-in
por `DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1`. O output tiled foi medido e rejeitado:
no head completo, N=8 ficou em `35,842 ms` legado, `236,138 ms` no tile de
8 tokens e `107,994 ms` no tile reduzido. `DS4_QWEN_VULKAN_OUTPUT_TILED=1`
fica somente para A/B.

O QSA foi dividido em cinco estágios e as projeções independentes ganharam
elisão segura de barreira. O controle é
`DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER=0`; no A/B real, o default foi
`2110/1690` no lote inicial e `2254/1882` no decode, contra `2110/1726` e
`2254/1918` no controle, com a mesma saída. O perfil final sem o modo
experimental registrou `exit 0`, `10,65 tok/s` e ausência de `DEVICE_LOST`,
GPUVM ou novo evento amdgpu.

Artefatos novos desta etapa:

- profile final: `/tmp/qwen-final-profile-current-20260902.log`, SHA-256
  `0022594a83792841dc7b7d17031a70e856a7c0cab0ccb700093804efeaad8129`;
- microbench sweep: `/tmp/qwen-microbench-sweep-20260902-retry.log`, SHA-256
  `60628beb5e84c3bbe248348a0078f68c933d9319b6c7dbb8a5936f762234e610`;
- argmax parity: `/tmp/qwen-final-argmax-parity-20260902.log`, SHA-256
  `52a1a4ff28f2eaf99ba17ccb1183063155b980458470fc7b2769c655426efede`;
- argmax real A/B: `/tmp/qwen-argmax-rows4-fixed-20260902.log`, SHA-256
  `fb5afea75bdfe83ae984d5c7ba5902a9a74e18f374144103d04c005175708656`.
- tiled output parity: `/tmp/qwen-final-output-tiled-parity-20260902.log`,
  SHA-256 `8649c6e3fff326017b7214230455e7ec39cdf55e235894f304d03d50761c9580`.
- smoke limpo pós-rebuild: `/tmp/qwen-final-clean-current-20260902.log`,
  SHA-256 `34f7378f97ddd3ba12f103484506b49dbc1a0c13e30008f3a249ac0805239b31`,
  `prefill 6,36 t/s`, `generation 10,68 t/s`, sequência
  `I have a problem with the`.

P0–P6 ficam fechados para o executor local; M1, M2, a meta principal e o
stretch de GPU steady-state foram atingidos. WMMA não foi habilitado porque o
decode é N=1 e o prefill atual não forma um GEMM batched com reuso comprovado.
TP-EP Qwen continua explicitamente fora deste fechamento: o executor recusa
roles distribuídos e falta um segundo nó/contrato de ownership e exchange para
um gate válido. Não houve limpeza nem reset do worktree.

---

## Atualização 02/09/2026 — auditoria pós-plano (documentação atualizada antes de testes GPU)

**Auditoria:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-pos-plan.md` (02/09/2026).

O fechamento P0–P6 acima foi considerado **otimista** pela auditoria. Matriz corrigida em `plan_qwen.md` §141.1:
- P0 parcial (falta baseline versionada/CSV, p50/p95, clocks, ISA/ocupação, `env -i`); P1 majoritariamente entregue; P2/P3/P5 parciais (fechamento incorreto); P4 decisão aceitável mas não entrega; P6 correção fechada, ganho não provado.
- Divergências críticas: MoE fundido só em batch (41% do token decode ainda legado), IQ2 rows4 sem `dotPacked`, GDN sem multi-output (4 dispatches), prefill QSA serial, head tiled no-op (N=1). Flags quarentenadas: `MOE_ROWLISTS` (97→312 ms), `OUTPUT_TILED` (35→107/236 ms), `OUTPUT_ARGMAX` (divergiu, 4,51 vs 4,48 ms).
- Esta documentação foi atualizada **antes** de qualquer novo teste Vulkan com a GPU, conforme exigência do pedido 02/09/2026, para preservar o progresso em caso de falha de driver. O próximo passo executa P0 (baseline controlada em `docs/measurements/` com `DS4_DESKTOP_FRIENDLY=0` vs `1`, warm-up≥4 + ≥32 tok, manifest explícito) antes de kernels novos. Ver `plan_qwen.md` §141 para backlog reordenado e gates de promoção.

---

## Atualização 02/09/2026 — auditoria de segunda onda 8700G (documentação atualizada antes de testes GPU)

**Auditoria:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-8700g-segunda-onda.md` (02/09/2026).

**Estado da máquina medido:** Ryzen 7 8700G / Radeon 780M (RADV PHOENIX 0x15bf, GFX1103) / DDR5-8000 dual-channel, kernel `7.1.2-3-cachyos`, Vulkan 1.4.350 / device 1.4.348, Mesa 26.1.3-arch3.1, subgroup 64 / Wave32, coopmat + integer dot 4×8 disponíveis, stream READ 108–110 GB/s / COPY 96–98 GB/s, `MemAvailable` 14,9 GiB → chunk auto 128, binário `80450a1a...236d` (`c50e4d40` + worktree suja — hash do binário é a identidade primária).

**Baseline limpa (prompt representativo ENSO, `ctx=32768`, `temp 0`, `seed 42`, 23→48 tok, `env -i` + `DS4_DESKTOP_FRIENDLY=0`, sem enables):**
- `prefill 10,71 t/s`, `generation 10,16 t/s`, saída PT coerente, sem fallback/`DEVICE_LOST`/fault GPUVM. Log `/tmp/qwen-8700g-current-clean-20260902.log` SHA `e8d003a4b9a6cc1ee247d05bba1bf0316f9c1969473ed83a8c5e169c6822d8ed`.
- Token posição 25: **93,4 ms GPU / 96,75 ms total**, 2.254 dispatches / 1.882 barreiras. MoE 38,00 ms (40,7%, 768 disp) + GDN 30,85 ms (33,1%, 358) + HC FFN 5,79 + HC attn 5,74 + QSA proj 4,89 (132) + logits 4,48 + QSA out 1,78 + QSA attn/indexer/select 1,12 + PLE/combine 0,63. Kernels topo: IQ2×Q8_K 94×15,85 ms, IQ4×Q8_0 48×13,21 ms, GDN Q5_K×Q8_K 70×12,58 ms, `ssm_out` Q6_K×Q8_K 36×8,03 ms, GDN recurrence 36×7,18 ms, shared Q5 47×4,47 ms, output Q4_K×Q8_K 1×4,45 ms, QSA Q5 12×3,23 ms, HC Q8_0 192×6,32 ms, router F32 96×2,54 ms. Log `/tmp/qwen-8700g-current-profile-20260902.log` SHA `6b9237bdee5c1604e0ecac7687091dd450991e86d2203d60989c84912fe00052` (11,68 tok/s na execução de 4 tok não deve ser usado como throughput estável; 10,16 tok/s de 48 tok é a baseline E2E).
- Prefill N=128: 10.655 ms (11,95 tok/s), 52.402 dispatches / 47.410 barreiras — MoE batch 5.568 ms (52,7%, 576) + GDN batch 3.632 ms (34,3%, 14.075) + QSA proj 618 ms (16.896) + QSA out 226 ms + QSA attn 177 ms + HC 253 ms; 4.608 dispatches cada de `vk_gdn_recurrence_decode` e `ssm_out` (36×128), 1.536 grupos QSA (12×128). Log `/tmp/qwen-8700g-current-prefill-profile-20260902.log` SHA `56b4d58ba6cad8b7e8d0525fe482e0805d7cd72726367d2926a89c434f07fab2`.
- Sweep ctx 128→1024 (chunk 128, 4 tok geração/fronteira): prefill 11,97→9,56 tok/s, steady generation 10,19→8,34 tok/s (3 tok steady + espelho host, não substitui 10,16). Log/CSV SHA `7cc3687f...5d55da` / `50922799...458e`.

**Veredito que substitui §141 para a 8700G:** ganho real mas MoE fundido não está no decode (fallback silencioso; shader IQ2 fundido ainda escalar sem `OpSDot`), prefill percorre `ssm_out` + recorrência token-a-token, QSA batch é loop de decode, rowlist local ≠ grouped GEMM Strix Halo (+8–11% só com reuso de tile). 20 tok/s (50 ms) só com bytes menores; 25 tok/s (40 ms) exige 4,36 GB/token → 39,6 ms só de leitura, logo **15–18 tok/s** é a faixa técnica para o artefato atual, **20 tok/s** exige sidecar (router F32→Q8 economiza ~185 MB/token, GDN Q5/Q6→Q4_K ~0,34 GB/token) e **25 tok/s** é meta estendida com MTP >1 tok/passagem.

**Backlog reordenado (P0–P8, ver `plan_qwen.md` §142.6 e `docs/QWEN_VULKAN_PROFILER.md`):**
- **P0** seleção inequívoca (`enum ds4_vk_path_result`, contadores `attempted/selected/fallback` por shape, tabela pós-1º token, `selected_path_id` no profiler, p50/p95 4+32 tok ×5 repetições, clocks/temperatura/GPU busy/gaps `end→begin`, sem enable público).
- **P1** MoE packed-dot real (IQ2 fused v2 com `dotPacked4x8EXT`, down IQ4 fused, layout intercalado `[expert][tile][block][gate][up]` via sidecar); gate MoE ≤25 ms → ≤22 ms.
- **P2** GDN v2 gfx1103 (norm Q/K 1×, tile 128×32 16 KiB LDS, include GLSL único decode/prefill, 4.608→36 dispatches em N=128; GDN 30,85→≤22 ms, meta ≤20 ms após pesos).
- **P3** grouped MoE prefill compacto 32-bit `(token<<16)|slot` + tiles por expert com reuso 8/16/32 linhas; **P4** QSA batched real (eliminar `for t` por token) + KV dequant 1×; **P5** HC/shared fusion; **P6** sidecar quantização mista; **P7** submissão/driver/graph replay; **P8** MTP com break-even.
- Fases 1A (GDN) e 1B (MoE) paralelas, mas cada uma só promove se vencer A/B por shape no hardware elegível. Esta ordem substitui TP-EP de `plan_qwen.md` §138 e corrige ROWLIST/tiled/WMMA entre decode e prefill.
- Política: uma única rota de produção (seleção automática por `model fingerprint × GPU family × shape`), experimentos só em `DS4_QWEN_EXPERIMENTAL_*`, `DISABLE_*` temporário com prazo de remoção; toda otimização prova `spirv-dis` com `OpSDot` quando alega packed dot e histograma que prova hot path.

**Consequência operacional:** `docs/measurements/baseline-gfx1103-20260902.md` já tem template P0; próxima execução deve publicar baseline ENSO com `env -i`, p50/p95, `selected_path_id` e manifest antes de qualquer kernel novo (P0/P1A/P1B da segunda onda). Esta documentação foi atualizada **antes** de qualquer novo teste Vulkan com a GPU, para não perder a sessão em caso de `DEVICE_LOST`/GPUVM fault (exigência do pedido 02/09/2026).

---

## Execução P1.1/P2.1 — packed-dot IQ2 fused e GDN norm-once (02/09/2026, antes de testes GPU)

**Objetivo:** fechar P1.1 (packed integer dot no caminho MoE) e P2.1 (eliminar redundância Q/K norm no GDN), conforme §142.6, antes de novo teste que possa desestabilizar o driver.

**Mudanças implementadas (sem alterar o default de produção até A/B):**
- `vulkan/shaders/vk_qwen_moe_fused_gate_up_iq2_xs.comp`: reescrito para `dotPacked4x8EXT` com `GL_EXT_integer_dot_product`, 4× `OpSDot` verificados via `spirv-dis` (`DotProductInput4x8BitPacked` + `DotProduct`). Gate e up agora desempacotam 4× `int8` em `uint` e reutilizam `sx_q` por tile; escala `d*scale*(1/8)` só no epílogo F32. SPIR-V: `16: OpCapability DotProductInput4x8BitPacked` e 4× `OpSDot PackedVectorFormat4x8Bit`.
- `vulkan/shaders/vk_gdn_recurrence_decode.comp` e `vk_gdn_recurrence_prefill.comp`: norm Q/K calculada 1×/qk_head com 32 lanes cooperando (4× elementos/lane) via `sq_part/sk_part[32]` + redução em lane 0 e broadcast via `q_inv_s/k_inv_s`; antes cada uma das 128 lanes de valor refazia `128` mults para `q_ss/k_ss` (32k FLOPs/head desperdiçados, ×3 heads por qk_head).
- `ds4.c` `qwen_vulkan_moe_experts()`: fused decode quarentenado atrás de `DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP/DOWN` (default **desligado** para decode N=1, que regrediu 38,00→47,30 ms MoE/+9 ms com fused ainda escalar-pesado; batch fused permanece default em `ds4_vulkan.c` para prefill). Mantém `selected_rows4` rows4 com `dotPacked` já entregue (IQ2 15,85 ms, IQ4 13,20 ms).

**Compilação:** `vulkan/shaders/gen_spv.sh` passou (`vk_qwen_moe_fused_gate_up_iq2_xs`, `vk_gdn_recurrence_*`), `make -j2 vulkan` sem erros (warnings preexistentes), `spirv-dis` confirmou `OpSDot`.

**Validação parity (antes de medir throughput):**
- `DS4_VK_QWEN_MOE_BATCH_ONLY=1`: **15480 checks, 0 failures** (`mid max_abs 4.76e-07 IQ2, 2.38e-07 IQ3, q8_mismatch 0/240` nos dois).
- `DS4_VK_QWEN_GDN_ONLY=1`: **16 checks, 0 failures**.
- `DS4_VK_QWEN_GDN_PREFILL_ONLY=1`: **44 checks, 0 failures**.
- Estado térmico: `thermal_zone0=16.8 C`, host `ai-terminator` 7.1.2-3-cachyos, RADV PHOENIX 0x15bf Vulkan 1.4.350/1.4.348 Mesa 26.1.3-arch3.1, BTRFS `corrupt 103` (histórico, sem novo `DEVICE_LOST`/GPUVM/fence).

**Smoke real `Hello` `--raw -c 32 -n 8` (sem `DS4_DESKTOP_FRIENDLY`):** `I have a problem with the` `exit 0` `10.03 t/s` (vs 10,68 t/s anterior, variação <6%);
**Profile `DS4_DESKTOP_FRIENDLY=0 --raw -c 32 -p Hello -n 4`:** MoE **37,99 ms**/768 disp (vs 38,00 antes), GDN **30,74 ms**/359 disp (vs 30,88, −0,14 ms; recurrence 7,21→7,06 ms, −0,15 ms), prefill `6,22 t/s` generation **11,78 t/s** (vs 11,34 t/s antes, +3,9% com GDN norm-once). Com fused decode experimental `=0/=0` off, MoE voltou a 38 ms; com `=1/=1` fused, MoE 47,30 ms/624 disp (regressão confirmada, por isso quarentena).
**ENSO `DS4_DESKTOP_FRIENDLY=0 -c 32768 -n 48`:** `prefill 12,02 t/s` (`12,00` com fused pré-quarentena) `generation 10,08 t/s` (vs 10,16 baseline segunda onda, −0,8%); saída PT coerente `ENSO como fenômeno...` `exit 0` sem `DEVICE_LOST`.

**Decisão:** manter fused decode quarentenado até retunar para N=1 ganhar A/B por shape (meta P1 ≤25 ms → ≤22 ms MoE). GDN norm-once promovido (ganho pequeno mas seguro, sem divergência). Próximos: P2.2 tile LDS 128×32 + álgebra `q^T S'` (7,06→4 ms), P1 grouped MoE prefill e QSA batched, cada um com A/B `p50/p95` e `selected_path_id` (P0) antes de promoção.

**Artefatos desta etapa (antes de qualquer novo dispatch que possa falhar):** logs parity e smoke em `/tmp/qwen-smoke-p1-fused-raw.log`, `/tmp/qwen-smoke-p1-fused-iq2-test.log`, `/tmp/qwen-profile-fused.log`, `/tmp/qwen-enso-fused.log`, `/tmp/qwen-enso-after-gdn.log` (SHA a registrar na próxima baseline `docs/measurements/`). Próximo teste GPU será após atualizar `plan_qwen.md` §142 (este handoff) — regra de documentação antes de GPU preservada.

## Sessão seguinte — continuação P0/P2.2/P2.3/P1.1-v2 (02/09/2026, documentação antes de testes GPU)

**Estado verificado no início da sessão:** worktree preservado; shaders `vk_gdn_recurrence_decode/prefill.comp` com P2.1 (norm once) + P2.2a (álgebra `q^T S'`); infraestrutura P0 parcial (enum `ds4_vk_path_result`, contadores por família, tabela pós-1º token, `path_id` no histograma `vk ts`); `g_last_submit_end_ms` morto; log `qwen-bench-128-1024-after-gdn-batch.log` mostra tentativa anterior de batch GDN que falhou em layer 0 (loop por token continua sendo o estado seguro). Ver `plan_qwen.md` §142.13 para o plano detalhado.

**Plano registrado (antes de qualquer teste GPU):** (1) P0 — causas reais nos wrappers fused MoE + gap de submissão + baseline controlada p50/p95 5× em `docs/measurements/`; (2) P2.2 — shaders GDN v3 com tile LDS 128×32 Wave32 + RMS em segundo dispatch, bit-exact; (3) P2.3 — rota default n_tokens>1 do prefill GDN batched (1 dispatch/layer + `ssm_out` batched) com gate de equivalência por layer; (4) P1.1-v2 — retune do fused IQ2 com offsets 32-bit relativos e sem LDS por linha, A/B decode; (5) P3/P4/P5 conforme viabilidade com A/B e gates. Risco registrado: integração P2.3 nunca default direto sem equivalência por layer; escape temporário `DS4_QWEN_EXPERIMENTAL_GDN_PREFILL_BATCH=0`.

Resultados e hashes desta sessão serão anexados ao final desta seção.

## Sessão concluída — P0/P2.2/P2.3/P1 decidido, baseline final (02/09/2026)

**Entregas e resultados medidos (detalhes em `plan_qwen.md` §142.14–142.16):**

1. **P0 fechado:** enum `ds4_vk_path_result` com causas reais nos wrappers fused MoE; submit-gap (`ds4: vk submit gaps:`) com `DS4_VK_TS=1`; baseline controlada 5× com p50/p95 em `docs/measurements/`.
2. **P2.2 (GDN v3):** tile LDS 128×32 testado e DESCARTADO por regressão de ocupação (243 vs 145 µs/layer); final = decay em registrador + K/Q shared + álgebra (2R+1W): recurrence **103–111 µs/layer (−23–28%)**; parity 16/0 + 44/0.
3. **P2.3 (prefill batched):** 1 dispatch/layer (36 total) + `ssm_out` batched; tabela de paths `gdn_prefill_batch 36/36 SELECTED`; stream idêntico; GDN batch 14.075→359 dispatches; fronteira 128: prefill 12,71→14,05 t/s.
4. **P1 decidido:** fused v1/v2 perderam em TODAS as formas (decode 20,76 vs 15,85; batch 3.182 vs 2.650 ms) → default do batch invertido para separado; fused resta atrás de `DS4_QWEN_EXPERIMENTAL_*`.
5. **Baseline final limpa:** prefill p50 **13,91** (P0 12,26), geração p50 **10,39** (10,26); +13,5%/+1,3% na sessão; vs auditoria 8700G: prefill +30%, geração +2,3%. Gates 15480/0, 16/0, 44/0; 0 eventos dmesg; smoke coerente. Binário final `d286a41f42c0f5ed...`.
6. **P5/P3/P4/P6/P7:** análise quantificada registrada (P3: grouped MoE = próximo alvo de prefill, ~15% estimado; P5: fusões HC adiadas com risco de bit-exact registrado; P4: QSA batch pendente; P6 sidecar pendente; P7 gap medido, CB-replay pendente).

Registro de mudança de stream: `Hello -n 8` mudou (fused→separado no batch não é bit-idêntico em prefill de 1 token); ENSO com prefill longo manteve stream idêntico; ambas as rotas passam os gates.

## Sessão seguinte — auditoria llama.cpp: F1a medido/revertido + F3 GDN column-shard (02/09/2026)

**F1a** (matvec decode sem LDS/barreiras, base hoisted, bit-idêntico): A/B medido e **revertido** (IQ2 187,7 vs 168 µs; IQ4 285,8 vs ~281 — staging LDS coalescido vence na 780M). F1b (4 rows/lane) fica para a próxima onda.

**F3 entregue** (ver `plan_qwen.md` §142.18): estado GDN transposto no GPU + shards de coluna em VGPRs (32 lanes/coluna × 4 rows/lane), prepass de normalização, epílogo RMS separado; 1R+1W de estado total no loop de tokens. Gates **GDN 17/0, prefill 45/0, MoE 15480/0**; stream greedy **idêntico** ao default pré-F3; recorrência decode **62–68 µs/layer** (paridade com llama 69), prefill 75 tok **288→113,5 ms (−61%)**; baseline final **prefill p50 14,36 / geração 10,36** (binário `11fca382...`). Gap residual de prefill vs llama (42 vs ~5 µs/token×layer) analisado e documentado com as alavancas seguintes (2 colunas/WG, vec4, unroll, shards (head,seq)).

---

## Pós-reboot 23:25 — retomada do freeze do F1c (02/09/2026)

A máquina travou (hard reset às ~23:25) logo após compilar o **F1c** — variante F32 vec4 estilo `mul_mat_vec` do llama no kernel IQ2 rows4 (`vk_matvec_iq2_xs_q8_k_selected_rows4.comp`) — sem nenhuma validação; `/tmp` (tmpfs) perdido. Retomada feita: v1 reconstruída (staging + OpSDot; a original não sobreviveu ao overwrite — reconstrução int-exact validada pela assinatura de parity `mid max_abs 4.768372e-07`, idêntica à registrada), F1c preservado verbatim em `..._rows4_f32.comp` atrás de `DS4_QWEN_EXPERIMENTAL_IQ2_MULMATVEC_F32=1` (default OFF). A/B no mesmo binário: parity **15480/0 nas duas**, stream greedy idêntico, **F1c 214,5 µs vs v1 95,7 µs/disp (−2,24×)** → **F1c revertido/quarentenado**, família F1 encerrada (F1a 188/F1b 215/F1c 214 vs v1 168–96 µs). Detalhes e hashes: `plan_qwen.md` §142.21/§142.22. **Próximo: F2 grouped MoE prefill (§142.20)** — workgroup 4 linhas × 1 expert, pesos staged 1× (≈23 KB), loop de entradas com reuso, `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=1`, gates parity 15480/0 + stream + prefill bench (meta IQ2+IQ3+IQ4 ≤16 ms/token chunk 42, ≤18 chunk 75).

## F2 grouped MoE — FEITO e promovido (02/09/2026, pós-retomada)

- **v1 (entry-major) rejeitado com evidência** (LDS 13,6 KB → ocupação 4 WGs/CU; `batch_moe` 3893 vs 2119 ms) — §142.23.
- **v2 (block-major) PROMOVIDO a default**: pesos de 1 bloco staged por iteração, entradas no loop interno, ativação lida direto (sem LDS/barreiras por entrada), LDS ~2 KB. `batch_moe` 75 tok **1685,7 vs 2119,4 ms (−20,5%)**, down IQ4 −44,6%, gate+up −13,3%, prefill limpo **17,60 vs 15,98 t/s (+10,1%)**, decode −3,3%, parity 15480/0 com assinatura bit-idêntica, streams idênticos. Escape A/B: `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=0`. Binário `cbf91e11...`. Detalhes e hashes: `plan_qwen.md` §142.24. Próximo: refinamento F2 (tiles M×K + microbench MMVQ) ou P3 (QSA batched).
