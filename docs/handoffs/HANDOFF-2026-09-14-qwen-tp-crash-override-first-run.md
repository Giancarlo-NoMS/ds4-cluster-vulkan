# HANDOFF — 2026-09-14/15 — Crash v20, override GTT-only, 2 bugs TP corrigidos e primeira rodada TP completa

Status: **sessão retomada após o crash de driver do v20; override opt-in
GTT-only implementado e validado; dois bugs reais da cadeia TP corrigidos;
primeira execução TP-expert ponta-a-ponta no par com `rc=0` (prefill 17,08,
generation 10,68 t/s); EP controle no mesmo override 44,22/14,25. EP
intocado, DeepSeek intocado, defaults inalterados. Binário final
`5d15e19e8cb74965448d3b512ddf5bca4e71730ec5927d302d0412df76b9cc3a`
sincronizado nos dois ranks (backups no worker). Matriz causal 5× ainda
NÃO rodada.**

## 0. Garantia DeepSeek e escopo

- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E
  "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.
- Nenhum default novo: `DS4_VK_MEM_NO_DEVICE_LOCAL` é opt-in; EP segue o
  caminho de produção; TP só com `DS4_QWEN_EXPERT_MODE=tp`.
- `make ds4` non-Vulkan continua quebrado pré-sessão (não reaberto).

## 1. Incidente v20 (crash do driver)

- Auditoria: `docs/audits/AUDIT-2026-09-14-v20-driver-crash-arena-copy.md`.
- Resumo: par EP `9f376065` às 19:50; kernel às 19:52:01
  `amdgpu 0000:0f:00.0: [drm] *ERROR* Not enough memory for command
  submission!` (2×) + `VM memory stats ... non-zero when fini` para
  xfwm4/Xorg/ds4; X reiniciou, sem reboot.
- Causa: carveout de VRAM de 2 GiB saturado (`mem_info_vram_used` 2,13 GiB
  no pico; v19 também rodou a 99,7% e sobreviveu). GTT 25/88 GiB e RAM
  67 GiB disponíveis no pico — o domínio do fault é o carveout.
- O snapshot pré-voo do protocolo EXISTE (`v20-snap-before-leader.txt`,
  19:48) e o pós-crash foi feito às 19:58 (script
  `scripts/vk-session-snapshot.sh`).

## 2. Override GTT-only (mitigação)

- `vulkan/vk_setup.c`: com `DS4_VK_MEM_NO_DEVICE_LOCAL=1`, a seleção de
  `driver_mem_type` exclui os tipos `DEVICE_LOCAL` e escolhe o
  `HOST_VISIBLE|HOST_COHERENT` do heap sem carveout (tipo 2 neste RADV).
  Loga a escolha. Sem a env, o comportamento é bit-a-bit o anterior.
- Validação (`docs/handoffs/artifacts/qwen-tp-integral-p0/v21-islands/`):
  - todas as ilhas CPU/GPU PASS (incl. `test_iq4_kslice` default e
    override, `test_iq4_kslice_q8`, `test_q5/q6_kslice`);
  - `test_tp_expert_chain` com packs reais (arena 22,16 GiB): pico de
    VRAM 350 MB (antes 2,13 GiB), `RESULT=PASS`, sem faults;
    log: `DS4_VK_MEM_NO_DEVICE_LOCAL=1: driver spans in host-visible GTT
    memory type 2 (VRAM carveout reserved for the display)`.
- Custo: par EP com override 44,22/14,25 vs v19 sem override 47,91/14,93
  (~5-8%, dentro da variação; o bulk da arena do v19 já estava em GTT).
- Nota operacional: o pool TTM (`GPUReclaim` no /proc/meminfo) do worker
  fica retido após cada par e NÃO drena sozinho; antes de rodada pesada,
  forçar reclaim com pressão controlada (alocar ~26-28 GiB em Python e
  liberar) até `GPUReclaim: 0`. O piso de memória do harness
  (`wait_mem 10.10.10.2 38000`) protege, mas não distingue pool de uso.

## 3. Bugs da cadeia TP corrigidos (ds4.c)

1. **Pre-pass do batch** (achado no smoke v21): em TP a arena do GGUF
   exclui os experts roteados (P04), então `qwen_vulkan_moe_prepare_layer`
   falhava no layer 0 ao montar as tabelas BDA do GGUF. Correção: com
   `qwen_vulkan_tp_expert_mode_enabled()`, marca `moe_bases_ready` e
   retorna (a cadeia TP lê as bases do pack).
2. **Contrato de workspace da cadeia TP** (achado no smoke v22; erro
   `batch routed MoE failed at layer 0`): `batch_moe_out_gpu` era checado
   com `slot_count*n_embd` (correto: `n_tokens*n_embd`) e
   `batch_moe_logits_gpu` com `n_expert*n_embd*4` (correto:
   `n_tokens*n_expert*4`). As checagens tinham sido escritas contra os
   tensores da ilha, não do batch workspace.

## 4. Resultado do smoke TP (v23)

- Comando (resumo): par com `PCT=50 CTX=4096 N=8`, story2k,
  `TPENV="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=tp"`,
  `TPENV_WORKER` com `DS4_QWEN_PACK_DIR=/home/giancarlo/ai_models/Qwen3.8-Flash-Next/packs`.
- `leader rc=0 wall=144s`; `prefill: 17.08 t/s, generation: 10.68 t/s`;
  `generation stop reason=limit token=none generated=8`.
- Bind OK nos dois ranks: `Qwen TP expert pack active rank=0/1
  gen=legacy bytes=23797432320 entries=144`;
  `arena_substitutes_experts=1`; VRAM pico 352 MB (override ativo);
  worker com ~18,1 GiB MemAvailable durante a rodada (46 GiB totais).
- Saída (8 tokens): `, and\npaper flowers. Jonas barg` — divergiu do EP no
  5º token (EP: `Nadia`). Esperado pela reassociação do down kslice
  (ilha real ≤6,9e-8); documentar em qualquer comparação de tokens.
- Controle EP v24 (mesmo override, N=32): `prefill 44,22 / generation
  14,25`; saída de 32 tokens **idêntica** ao v19 (124 B).

## 5. Gap de desempenho aberto (próximo alvo)

- TP 17,08/10,68 vs EP 44,22/14,25 no mesmo par/override: TP ~2,6× mais
  lento no prefill e ~1,25× no decode; meta do plano é ≥1,5× single-node.
- Hipótese principal: a cadeia TP usa os matvecs genéricos
  `ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor` /
  `...iq3_xxs...` (e o kslice IQ4×Q8_0 novo no down), enquanto o EP usa
  o caminho rowlist/rows4 packed-activation. Verificar se existe
  variante rows4/rowlist com bases BDA reutilizável para o pack antes de
  escrever kernel novo.

## 6. Infra e artefatos

- Harness: `run_tp_rep3_v2s.sh` agora usa `TPENV_WORKER` (fallback
  `TPENV`) na linha de comando do worker; `run_with_monitor.sh` grava
  `requested_*` + `tpenv_worker` e anexa a linha
  `ds4: Qwen TP effective:` (R07) ao manifest. Invocar o wrapper da raiz
  do repo (o harness usa `./ds4`).
- Packs: copiados para o worker (`/home/giancarlo/ai_models/Qwen3.8-Flash-Next/packs`)
  e sha256 conferido nos dois nós: `pack.r0 5edcf815...`,
  `pack.r1 c74124f1...`; manifests `7a53aabcd1b48107...` /
  `d9d981902d8f3448...`.
- Binários: `9f376065` → `cf516126` (override) → `a60dd7be` (fix pre-pass)
  → `5d15e19e` (fix workspace). Backups no worker:
  `ds4.0e097ca1.bak`, `ds4.9f376065.bak`, `ds4.cf516126.bak`,
  `ds4.a60dd7be.bak`; no líder `ds4.9f376065.bak` (o `cf516126`/`a60dd7be`
  não foram guardados como `.bak` locais — os fontes permitem rebuild).
- Runs: `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`:
  `v21-tp-smoke*`, `v22-tp-smoke2*`, `v23-tp-smoke3*` (+snapshots),
  `v24-ep-control*` (+snapshots); ilhas em
  `docs/handoffs/artifacts/qwen-tp-integral-p0/v21-islands/`.
- Snapshots pré-voo obrigatórios usados em todas as rodadas Vulkan desta
  sessão (v21/v22/v23/v24) e pós-crash do v20.

## 7. Próximos (ordem)

1. **Matriz causal 5× intercalada EP vs TP** (mesmo denso/schedule,
   story2k, PCT=50, CTX=4096, N=32) com prefill/generation/VRAM por
   rodada; drenar o pool do worker entre rodadas; usar o override nos
   dois ranks.
2. **Otimizar a cadeia TP** com o perfil da matriz: rowlist/rows4
   packed-activation sobre as bases do pack para gate/up; revisar o
   kslice do down; mirar ≥1,5× single no decode.
3. Depois P3 GDN-24 (particionador pronto, §143.40), P4 QSA-heads,
   P5 HC condicional, P6 gates.
4. Opcional: regenerar packs com `--gen` + `origin.sha256` e publicar
   `.current` nos dois nós.
5. Não reabrir: `make ds4` non-Vulkan; nativo F32 rows4 suspeito;
   defaults.

## 8. Atualização pós-handoff: kslice rows4 + matriz final v33

- **Causa do gap de desempenho (perfil GPU por estágio):** no decode EP o
  down full-K de 10 experts custa 6,17 ms/token; o kslice TP half-K custava
  34,2 ms (~11× menos eficiente). Kernel novo
  `vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed.comp` (geometria
  rows4 PACKED-LDS de produção adaptada para stride de linha em BYTES e
  janela k_cnt_blocks) com rollback `DS4_QWEN_IQ4_KSLICE_ROWS4=0`.
- Ilha `test_iq4_kslice_q8` PASS, agora incluindo a geometria exata do
  engine (K=640/out=2560/4 experts/10 slots/64 tokens); `test_tp_expert_chain`
  real PASS com worst_rel 4,85e-8/5,13e-8 e VRAM 348 MB.
- Par TP rows4 + fast 64/4: 37,4–37,7 prefill / 14,68–14,81 generation
  (antes 17,1/9,4 na matriz escalar). Saída determinística 5/5; EP fast
  64/4 divergiu 2/5 (flake pré-existente do EP). A trajetória TP diverge do
  EP no 5º token e entra em repetição — chute do greedy sob a reassociação
  bounded, não erro de kernel.
- **Matriz v33 (10/10 rc=0, zero faults):** EP 44,86/14,44; TP 37,54/14,76
  — TP supera o EP no decode e fica a 84% no prefill. Meta 1,5× single
  segue aberta (exchange por camada ~18 ms/token + banda UMA).
- Infra: `drain_local.sh` novo; `GPUReclaim` do meminfo está em kB (um
  valor de 46502080 confundiu: era 44 GiB, não 44 MB). Toda rodada Vulkan
  desta sessão com snapshot pré-voo.
- Binário final `495a6b1f69c87e98` nos dois ranks; backups no worker até
  `ds4.5d15e19e.bak`. Artefatos: `v31-tp-rows4*`, `v32-tp-rows4-{a,b}*`,
  `v33-matrix-*` (matriz, manifests, snapshots, dmesg).

## 9. Fechamento: router toktile + QSA batched promovido (matriz v41)

- Router F32: cadeia TP passou a usar `ds4_gpu_matmul_f32_rows4_tensor`
  (toktile) — TP prefill 37,5 → 40,5 t/s.
- QSA batched requalificado no cap 64 (TP 5/5, EP 2/2, saída
  byte-idêntica, sem desync) e **promovido como default em sessão TP**
  (rollbacks `DS4_QWEN_QSA_BATCHED=0`,
  `DS4_QWEN_TP_QSA_BATCHED_ALLOW=0`). TP prefill → 51,3; EP → 58,4.
- **Matriz v41 (10/10 rc=0, zero faults, 5/5 determinístico nos 2 modos):**
  EP 58,35/14,34; TP 51,29/14,42; single 52,42/15,11. O par EP supera o
  single no prefill (+11,3%); decode ainda ~5% abaixo (GDN/QSA/HC
  replicados).
- Binário `8f0756bb4149e7a9` nos 2 ranks (backup no worker
  `ds4.52e87818.bak`); artefatos `v36`–`v41-*`.
- Próximo: **P3 GDN-24** (particionar o GDN do decode; particionador e
  kslice ssm_out já existem) para passar o single também no decode.

## 10. EP pair × TP pair — distinção (para consulta)

- **EP pair** (`DS4_QWEN_EXPERT_MODE=ep`, DEFAULT de produção): cada rank
  guarda estaticamente **metade dos experts** (rank0 = experts 1..256,
  rank1 = 257..512) e carrega os tensores normais do GGUF (~25,16 GiB de
  arena por rank). Para cada token, o roteador escolhe os 10 experts
  globais; cada rank calcula apenas os experts que possui entre os 10 e a
  soma dos parciais FFN atravessa a rede uma vez por camada. Não usa
  packs.
- **TP pair** (`DS4_QWEN_EXPERT_MODE=tp`, OPT-IN): cada rank guarda
  **metade de cada expert** num pack próprio (`pack.r0`/`pack.r1`,
  22,16 GiB): gate/up cortados por linhas do miolo e down cortado por
  blocos de K. Para cada expert selecionado, os DOIS ranks calculam a sua
  metade e somam (o roteador top-10 é o mesmo/global nos dois). Exige
  `DS4_QWEN_PACK_DIR` nos dois nós.
- **Uso normal:** sem `DS4_QWEN_EXPERT_MODE=tp`, roda **EP**. O TP existe
  para quando a memória por nó for o limite; hoje o EP é mais rápido
  (prefill 58,4 vs 51,3; decode 14,34 vs 14,42).
- Defaults promovidos (§143.52) valem para os DOIS modos: QSA batched,
  router toktile, kslice down rows4, fast-gate 64/4 e o override
  `DS4_VK_MEM_NO_DEVICE_LOCAL=1`.

Retomada em 2026-09-15: `docs/handoffs/PROMPT-2026-09-15-retomada-qwen-tp-p3-gdn.md`
(próxima tarefa P3 GDN-24 no decode).
