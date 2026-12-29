# HANDOFF — 2026-09-13 — Qwen TP-EP v2: split do attn_output do QSA

Status: **implementado; a auditoria de retomada foi aplicada (§6 abaixo).**
O caminho F32 original (seções 1–4) foi substituído pelo operador de
produção Q5_K × Q8_K com redução ATTN única por camada e chunk: o prefill do
story2k voltou à paridade (47,5–47,6 t/s vs 47,1 do base) e o estágio
`batch_qsa_out` caiu 46%. Opt-in `DS4_QWEN_TP_ATTN_SPLIT=1` (default 0). A
divergência run-a-run caiu para ~1/8 (sem trace) mas **segue aberta** e bloqueia a
promoção; o trace por gate (`DS4_QWEN_TP_ATTN_TRACE`) está pronto para a
bissecção.

Binário final local+worker: `87a93068aba9fa77cbbead2dbe41fff165afb338bcfe38433b2162a7e7edb789`
(worker com backups `ds4.4fb71cb6.bak`, `ds4.5d57a103.bak`,
`ds4.493efcd5.bak`, `ds4.f1538d53.bak`, `ds4.9d12a3b5.bak`).

## 1. Implementação

- Flag `DS4_QWEN_TP_ATTN_SPLIT=1` (default 0, simétrica nos 2 ranks;
  inerte sem TP ativo), helper `qwen_vulkan_tp_attn_split_enabled()`.
- Em `qwen_vulkan_full_attention_device` (~64779), o matvec Q5_K cheio
  `qwen_vulkan_gdn_matvec_tensor(x->qwen_block_gpu, …, l->attn_output,
  x->attn_gated_gpu, 1, x)` vira:
  - rank0: `ds4_gpu_matmul_q5_k_kslice_tensor(..., k_off=0, k_cnt=3072,
    x_elem_off=0)`;
  - rank1: `ds4_gpu_matmul_q5_k_kslice_tensor(..., k_off=3072,
    k_cnt=3072, x_elem_off=3072)`;
  - parcial direto em `x->qwen_block_gpu` (`attn_output` é
    Q5_K [6144→2560]; `k_cnt` múltiplo de 256).
- Redução combinada: `qwen_vulkan_attn_output_tp_exchange()` espelha
  `qwen_vulkan_moe_tp_exchange_batch` no gate `DS4_TP_GATE_ATTN`:
  `ds4_gpu_tp_big_gate_encode_ex` (kick), `ds4_gpu_begin_commands()`,
  `ds4_gpu_add_tensor(parcial, parcial, peer)`, merge async default
  (`DS4_QWEN_ASYNC_MERGE=0` rollback). Buffer novo `atn_partials_gpu`
  (10 KB) no scratch com alloc/free/check.
- Só o caminho token-wise foi tocado; o QSA batched já é desligado pelo
  B10 no TP.

## 2. Restrição de transporte (crítica)

O **Qwen fast-gate ring só tolera uma classe de payload por sessão**. Com o
split ligado, o gate ATTN (1 row) intercala com o gate FFN do prefill (64
rows no cap promovido). O primeiro run do split morreu em `seq 25`
(`timeout waiting for bulk RDMA round (7/14 recvs, send=1)` → TCP fallback →
`gate 0 seq 29` timeout): os recvs do ring fast postados à frente interceptam
o round bulk do FFN. Duas configurações uniformes funcionam:

| config | env (nos 2 ranks) | decode ENSO |
|---|---|---|
| all-fast | `DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4` | 14,4 t/s |
| uniform legacy | `DS4_QWEN_RDMA_FAST_GATE=0` | 11,1 t/s |

O guard em `qwen_vulkan_tp_attn_split_enabled()` checa a config (default
`FAST_MAX_ROWS=16` < cap 64) e **cai no matvec replicado com aviso one-time**
quando ela é insegura; validado: `DS4_QWEN_TP_ATTN_SPLIT=1` sozinho →
`fe531f40…`, gen 15,46, aviso no log. O default sem a flag não mudou
(ENSO `fe531f40…`, story2k `956b2bb2…`).

## 3. Evidência

| teste | resultado |
|---|---|
| `tests/test_q5_kslice` | verde `full0=5568.70508 win0=5568.70508 a0+b0=5568.70557` |
| microbench do próprio teste (adicionado, env `TEST_Q5_IN/OUT`) | 2048→512: full 0,0351 ms, kslice-half 0,0187; 6144→2560: full 0,4375 ms, kslice-half 0,2271 (2×half ≈ full) → shader não é o gargalo |
| ENSO N=32 all-fast | base `fe531f40…`; split `fe531f40…` byte-idêntico; “split active” nos 2 ranks (rank0 0..3072, rank1 3072..6144) |
| story2k all-fast base | `956b2bb2…`, prefill 49,25 t/s, gen 15,60 t/s |
| story2k all-fast split | `510ab98e…` 3/3 non-profile, prefill 35,7 t/s, gen 14,7 t/s |
| story2k all-fast split + perfil | `510ab98e…` em 1/2; **1/5 divergente** (`94a2c865…`, `!`×16 com repeat-guard no 1º token) |
| ENSO guard | split sem envs de transporte → aviso + replicado, `fe531f40…`, gen 15,46 |

Perfil GPU (`DS4_QWEN_GPU_PROFILE=1`, soma de 10 janelas de resumo,
base → split):

| estágio GPU | base (ms) | split (ms) |
|---|---:|---:|
| `batch_qsa_out` (sigmoid+projeção+gate) | 805,5 | **5066,4** |
| `batch_attn_qsa` (QSA inteiro) | 4045,6 | 8308,2 |
| `batch_qsa_proj` | 2610,2 | 2637,1 |
| `batch_attn_gdn` | 2619,8 | 2620,2 |
| `batch_moe` | 5088,2 | 5049,7 |

Leitura: o compute do split é ~2× mais rápido por rank (2×half ≈ full), mas o
gate ATTN entra na critical path (~0,18 ms × 24.144 gates no prefill de 2012
tokens × 12 camadas QSA) e cancela o ganho. O agravante é a corrida run-a-run
1/5 com a mesma assinatura da corrida do vocab split (§143.32): estado/entrada
errada antes do primeiro token gerado, não readback.

## 4. Próximos passos (decisão pendente)

1. **Esconder a redução antes de GDN/HC** (regra do §14/§143.31):
   - prefill: ring de parciais por token e merge adiado (o merge do token t
     pode executar depois do QSA do token t+1; hoje o buffer único força a
     serialização);
   - decode: ou o release timeline já chega antes do submit do merge batch
     (checar `DS4_QWEN_ASYNC_MERGE`/timeline), ou o gate precisa sair da
     critical path com trabalho independente.
2. **Corrida run-a-run (1/5):** trace por camada/gate (checksum do parcial
   local+peer) para achar a primeira divergência; mesma caça do §143.32.
3. Só depois portar o padrão para GDN (`ssm_out` Q6_K → kslice Q6_K) e HC.
4. Avaliar promover `DS4_QWEN_RDMA_FAST_MAX_ROWS=64`+`RING=4` como default do
   modo split (elimina a exigência de env), com A/B no gate off.

## 5. Arquivos tocados

- `ds4.c`: flag+guard+exchange helper, chamada no token path, scratch
  `atn_partials_gpu`.
- `tests/test_q5_kslice.c`: microbench opcional (`TEST_Q5_IN/OUT`).
- `plan_qwen.md`: §143.34.
- Artefatos (todos em `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`):
  `v6-attn-base-enso-*`, `v6-attn-split-enso-r2*`, `v6-attn-split-enso-r3-legacy*`,
  `v6-attn-split-enso-r4*`, `v6-attn-split-enso-r5-guard*`,
  `v6-attn-base-story2k-r1*`, `v6-attn-split-story2k-r1/r2/r3*`,
  `v6-attn-base-story2k-prof*`, `v6-attn-split-story2k-prof{,2}*`.

## 6. Atualização pós-auditoria (13/09/2026, noite)

A [AUDIT-2026-09-13-qwen-tp-retomada](../audits/AUDIT-2026-09-13-qwen-tp-retomada.md)
foi implementada nas etapas 0, 1 e 3 (mais a instrumentação da etapa 2). Isto
substitui as conclusões das seções 2–4 acima:

- **A1**: o split agora usa **Q5_K × Q8_K** (ativação completa quantizada
  igual nos 2 ranks + janela de blocos de 256), com kslice escalar e o
  espelho do kernel promovido rows4 packed-act q5w
  (`ds4_gpu_matmul_q5_k_q8_k_kslice_tensor`). A janela cheia é bit-idêntica
  ao operador promovido; o bench mostra full 0,108 ms vs kslice-half
  0,0574 ms.
- **A2**: `tests/test_q5_kslice` virou gate real (6 geometrias, referência
  CPU double, tolerância por magnitude, NaN/Inf, retornos, janela exata e
  partição) — PASS.
- **A4**: profiler com reset válido, 256K pares e reciclagem; sem
  truncamento por capacidade.
- **A5/A6**: guard de capacidade do fast gate; role ATTN no header via
  `proposal_id`; bit novo no hello rejeita config assimétrica.
- **A8**: allowlist/mensagens e manifest por run no `run_with_monitor.sh`.
- **Etapa 3**: redução ATTN única por camada e chunk (defer + `rows=n_tokens`
  + `batch_atn_partials_gpu`): 384 gates no prefill do story2k em vez de
  24.144.
- **Etapa 2**: trace `DS4_QWEN_TP_ATTN_TRACE` com FNVs local/peer por gate;
  756/756 conferem entre ranks e entre runs traçados (32 chunks de prefill +
  31 tokens de decode ×12 camadas). O FNV lê o buffer do produtor na memória
  host e deixa o run traçado ~2× mais lento; 10/10 runs traçados deram
  `aca76e55…` (a instrumentação atual mascara a corrida).

**Medições novas (story2k all-fast):** base `956b2bb2…` 47,14–47,16 t/s
prefill / 15,24–15,26 gen; split `aca76e55…` 47,50–47,64 / 14,98–15,19
(paridade, sem a regressão de 27% do caminho F32). Perfil GPU:
`batch_qsa_out` 807,6 → 435,7 ms (−46%). ENSO split `fe531f40…` idêntico.

**Ainda aberto:** divergência run-a-run ~1/8 sem trace (`17cac00f…` vs
`aca76e55…`, meio da geração, sem erro de gate) e 0/10 com trace — a
primeira divergência ainda não foi capturada; a bissecção precisa de
checksum GPU in-stream (Etapa 2 restante) antes de promover. Binário final
`87a93068…` nos 2 nós.
