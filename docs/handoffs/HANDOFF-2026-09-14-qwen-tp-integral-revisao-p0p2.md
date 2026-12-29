# HANDOFF — 2026-09-14/15 — TP-integral: revisão P0–P2 executada + engine TP-expert + ilhas (DeepSeek intacto)

Status: **correções R01–R12 aplicadas; path TP-expert integrado no engine
atrás de `DS4_QWEN_EXPERT_MODE=tp`; EP bit a bit preservado como controle.
9 ilhas verdes, `make vulkan` OK, grep DeepSeek vazio. Nenhum par/single
pesado rodado; binário local `9f376065f9162130` NÃO sincronizado com o
worker.** Continua `AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md` e
plan_qwen.md §143.49.

## 0. Garantia DeepSeek e escopo

- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E
  "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → **vazio**
  a cada rodada (verificado de novo no fim).
- Bit novo de hello não existe; bits Qwen já negociados seguem. EP jamais
  consulta o loader/pack (globals só existem após bind expert_tp).
- `make ds4` (non-Vulkan) segue quebrado pré-sessão (achado registrado);
  `make vulkan` é o build real e passou.

## 1. Correções da revisão (R01–R12)

| # | Correção | Onde | Ilha |
|---|---|---|---|
| R01 | harness sem falso PASS: retorno propagado, waitpid só EINTR, 2 casos negativos forçados | `tests/test_iq4_kslice.c` | iq4-kslice 12/12 + neg |
| R02 | `strip_nl` seguro (LF/CRLF vazio) | `ds4_qwen_pack.c` | manifest (linha vazia) |
| R03 | parser estrito: `[entryN]` exato, u32 range, dup keys, campos obrigatórios, linha >511 B | `ds4_qwen_pack.c` | manifest (overflow/seção/dup/ausente/legado) |
| R04 | validação de aplicação + `loader_open_ex`; overrides por camada p/ modelo MISTO (740/980 B, IQ2/IQ3) | `ds4_qwen_pack.[hc]`, engine `qwen_tp_pack_bind` | manifest (misto), chain (real) |
| R05 | geração imutável `--gen` + ponteiro `.current` atômico + `resolve_current` | `tools/qwen_tp_pack.c`, `ds4_qwen_pack.c` | pack-tool (gen + verify-current) |
| R06 | `type` por entrada + `origin_id`/`--origin-file`; engine confere sidecar | ambos | pack-tool, manifest |
| R07 | linha `ds4: Qwen TP effective:` pós-bind (config resolvida; wrapper→`requested_*` fica p/ o script do nó) | `ds4.c` | — (par) |
| R08 | descriptor denso com identidade real; contagem de fragmentos agora byte-aware (teto 1 MiB) | `ds4.c`, `ds4_tp.c` | — |
| R11 | cadeia de features sem a duplicação VUID-06532 (subgroup control via core 1.3) | `vulkan/vk_setup.c` | build |
| R12 | getter por tamanho de subgroup; kslice pede 32 (antes 64) e registra o request | `vulkan/vk_pipeline.[ch]`, `ds4_vulkan.c` | iq4-kslice |

## 2. P01 — operador Q8_0 strided (candidato de produção)

- `vk_matvec_iq4_nl_q8_0_selected_kslice_wave32.comp` +
  `ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor`: mid local Q8_0
  (320 = dez blocos completos de 32), linhas do pack com
  `row_stride_bytes` real (192 B; nunca dividir por 18), janela densa na
  cabeça da linha; aritmética bit-idêntica ao
  `vk_matvec_iq4_nl_q8_0_selected` de produção.
- `tests/test_iq4_kslice_q8` PASS: full-window vs CPU, metades compactas
  (soma = full, reassociação), determinismo bit-exato, geometrias
  agrupadas, out/K ímpares, negativos de shape/offset. O kslice F32
  (`tests/test_iq4_kslice`) segue veículo de ilha separado.

## 3. P02–P05 — integração no engine (atrás de `DS4_QWEN_EXPERT_MODE=tp`)

1. **Bind:** `qwen_tp_pack_bind` abre `pack.r<rank>`/`.current` via loader
   com validação de aplicação (overrides por camada preenchidos dos
   tensores reais), confere `origin.sha256` quando o manifesto tem
   `origin_id`, e registra os blobs na arena Vulkan. Falha = abort
   simétrico; single-node com `EXPERT_MODE=tp` aborta no engine open.
2. **P04 orçamento:** a arena do GGUF **exclui** os experts roteados em
   modo TP (`qwen4exp_model_map_sharded_spans(..., expert_tp=true)`);
   o pack entra via `ds4_gpu_qwen_pack_arena_import` — cópia para a
   arena driver-allocated (RADV não pina mmap de arquivo; userptr é
   impossível). Pico substituto ≈ denso/shared + pack, não a soma EP.
   Bind avisa se `MemAvailable < pack + 4 GiB`.
3. **Cadeia TP (P02/P03):** router F32 device + `qwen_router_select`
   full-set (sem filtro de ownership; top-10 global idêntico nos dois
   ranks) → Q8_K → gate/up metades do pack (out_dim=320; IQ2/IQ3) →
   SwiGLU → Q8_0 local → down kslice strided → weighted partial →
   `qwen_vulkan_moe_tp_exchange{,_batch}` existente (shared split entra
   no MESMO parcial antes do gate). Decode M=1 e grouped usam a mesma
   função; EP intocado.
4. **Readiness:** hello negocia o modo; cada rank abre/valida/registra o
   SEU pack no bind e falha alto (sem fallback). Um pack ausente/inválido
   de um lado aborta aquele processo; o par encerra pelo primeiro
   gate/poison dentro do prazo do transporte. **Troca explícita de
   readiness pós-bind (origin_id cross-rank) ainda é P1/R09** — os dois
   ranks validam o próprio sidecar, mas não comparam a identidade entre
   si antes do primeiro MoE.

## 4. Ilha de cadeia completa (o entregável pedido antes do par)

`tests/test_tp_expert_chain`:
- **Sintético** (`/tmp/qwen_tp_chain_packs`, K=256, 2 camadas, 512 experts,
  74 B): EP full-row (arena montada das DUAS metades) vs soma rank0+rank1
  TP (arena do pack importada por rank, um de cada vez; spans liberados):
  PASS; reassociação ≤1.84e-4 (documentada), determinismo bit-exato.
- **Packs REAIS** (K=2560, 740 B, 48 camadas mistas, 22.16 GiB/rank):
  PASS; erro relativo ≤6.9e-8, rank1 determinístico, zero não-finitos.
  **Achou e corrigiu um bug real:** a arena era dimensionada antes de
  `g_row_b` (74 vs 740) e corrompia linhas — o modo sintético não pegava.
- Modo adaptativo: mesmo binário roda os dois (74/740; tipos por camada).

## 5. Validação da rodada

- 9 ilhas PASS: `test_iq4_kslice` (12/12+neg), `test_iq4_kslice_q8`,
  `test_qwen_pack_manifest` (novos negativos R02/R03/R04 + misto),
  `test_qwen_pack_tool` (gen/current/verify-current), `test_qwen_pack_loader`,
  `test_qwen_heads_partition`, `test_q5_kslice`, `test_q6_kslice`,
  `test_tp_expert_chain` (sintético + real).
- `make vulkan` OK; `ds4` local `9f376065f9162130`; guarda DeepSeek vazia.
- Sem GPU pesada além das ilhas; sem par.

## 6. Próximos (ordem)

1. **Packs no worker:** o default é `/home/terminator/...` (líder); o
   worker usa `/home/giancarlo/ds4`. Antes do par: gerar/copiar
   `pack.r0/r1` + manifests (+ `origin.sha256` se regenerar com `--gen`)
   para o diretório do modelo no worker e exportar
   `DS4_QWEN_PACK_DIR` explicitamente nos dois nós (o bind imprime o
   path resolvido). 22.16 GiB por rank, uma vez.
2. Sincronizar o binário (backup + sha igual nos 2 ranks, snapshot
   pré-voo, manifests, dmesg).
3. Atualizar `run_with_monitor.sh` no nó: registrar a linha
   `ds4: Qwen TP effective:` e renomear os campos do wrapper para
   `requested_*` (R07 ficou só do lado do engine).
4. Matriz causal 5× intercalada EP vs TP (mesmo denso/schedule, story2k)
   com a meta final **≥1,5× single-node** no decode (p95, prefill, TTFT
   reportados). Opcional: regenerar packs com `--gen` + `origin.sha256`.
5. P3 GDN-24 (particionador pronto; 24 values contíguos + Q/K replicado;
   metades [0,24)/[24,48), nunca Q/K em metades contíguas).
6. **Pendência registrada (P1/R09):** troca explícita de readiness/origem
   cross-rank pós-bind (hoje: validação local + hello do modo + abort no
   primeiro gate). Não bloqueia a matriz; registrar no manifesto da run.
7. Não reabrir: `make ds4` non-Vulkan; nativo F32 rows4 suspeito;
   pronúncia de defaults.

Arquivos: `ds4.c`, `ds4_tp.c/.h` (fragmentos R08), `ds4_qwen_pack.c/.h`,
`ds4_gpu.h`, `ds4_vulkan.c`, `vulkan/vk_setup.c`, `vulkan/vk_pipeline.c/.h`,
`vulkan/shaders/vk_matvec_iq4_nl_q8_0_selected_kslice_wave32.comp` (+ spv/h),
`tests/test_iq4_kslice.c`, `tests/test_iq4_kslice_q8.c`,
`tests/test_qwen_pack_manifest.c`, `tests/test_qwen_pack_tool.c`,
`tests/test_tp_expert_chain.c`, `tools/qwen_tp_pack.c`, `Makefile`,
`plan_qwen.md` §143.49, `docs/AGENT.md`, este handoff.
