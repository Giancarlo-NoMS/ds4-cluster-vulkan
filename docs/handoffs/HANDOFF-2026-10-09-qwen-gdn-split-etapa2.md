# HANDOFF — Qwen #3 etapa 2: row-split QKV/control/conv por heads (2026-10-09)

Campanha #3 (etapa 2) do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8; continuação da etapa 1
([stage1.txt](../audits/artifacts/qwen-gdn-split-20261008/stage1.txt)).
Plano: [PLAN-2026-10-08-qwen-heads-split.md](PLAN-2026-10-08-qwen-heads-split.md).

**Artefato principal**: [stage2.txt](../audits/artifacts/qwen-gdn-split2-20261009/stage2.txt)
(runs em `docs/audits/artifacts/qwen-gdn-split2-20261009/`).

## Implementado

**Decode (M=1) — PROMOVIDO a default.**  `qwen_vulkan_gdn_frontend`
passou a computar só a janela contígua dos 24/48 value heads do rank:

- **QKV** (`attn_qkv` Q8_0 [2560→10240]): Q/K replicados (as 24 value
  heads de cada rank cobrem os 16 Q/K heads pelo `v % 16`), V em
  row-split `[4096 + off*128, +3072)`.
- **Control** (`attn_gate` z, `ssm_alpha`, `ssm_beta`): janela de 24
  heads.
- **Conv** (`ssm_conv1d`): novo
  `ds4_gpu_qwen_gdn_conv_window_tensor` (`channel_offset`/
  `channel_count` nos shaders wide e narrow); Q/K replicados + V do rank,
  cada rank commita só o histórico que consome.
- **Coefficients**: `n_heads=24` com `a_log`/`dt_bias` deslocados.
- Row-window genérico `qwen_vulkan_gdn_project_rows` (cópia do
  `ds4_tensor` com `abs_offset += row_offset*row_bytes`; matvec por linha
  bit-idêntico).

**Prefill (batch) — implementado, OPT-IN.**  Shaders de recorrência
ganharam `head_base`/`head_stride`/`qk_head_base` (decode/prefill/col4 +
common GLSL; snap de MTP fora via `DS4_GDN_NO_HEAD_WINDOW`), RMS com
`head_base`/`head_stride`; `qwen_vulkan_gdn_recurrence_batch` avança só a
janela do rank direto nos buffers full-width; `ssm_out` batched usa o
K-slice Q8_0 (`ds4_gpu_matmul_q8_0_kslice_batch_tensor`) + gate ATTN por
camada/chunk.  O **front-end batch segue replicado** (o row-split lá
exige layout compacto por rank — próximo passo).  Env
`DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=1`.

## Resultados

- **Decode A/B no par** (gen 32, 2 runs/braço, binário
  `e4bd0af31ff2f9eb`): **5,665 → 6,175 t/s (+8,8%)**, prefill neutro;
  `stdout md5 146a0663…` **idêntico nos 4 runs**; ON×ON drift 0,000,
  OFF×ON 16/16 top8 8/8 drift 0,174.  Perfil longo +13,2% de geração.
- **Promoção**: binário `2755648da75c6f44`, kill switch
  `DS4_QWEN_DENSE_GDN_SPLIT=0`; aceite pós-promoção 6,08/6,12 vs
  5,70/5,65 e 6,15 vs 5,61 no binário final.
- **Gates novos**: `test_qwen_gdn_conv` com janelas wide+narrow (44/0) e
  `test_qwen_gdn_split_window` (full vs as duas janelas nos kernels
  persistente e col4; **36/0**, `max_abs_err<1e-6`).
- **Prefill E2E**: 0/3 OK com o split ON vs 2/2 OFF — todas as falhas na
  flake COMMON-RISK do fast-RDMA (digest de rota MoE divergente, §6).
  Mantido opt-in.
- MTP `direct_banks` fica replicado e falha alto com o split ativo.

## Binários / backups

| estágio | hash `ds4` (L+W) |
|---|---|
| A/B decode (opt-in) | `e4bd0af31ff2f9eb` |
| promoção decode | `2755648da75c6f44` |
| prefill opt-in + gates | `16adcf4fe0f4a745` |

Backups: `ds4.pre-gdn-split2`=`db491c703bfa409c` (worker),
`ds4.pre-gdn2`=`e4bd0af31ff2f9eb`, `ds4.pre-gdn2pf`=`2755648da75c6f44`.
**Nada commitado.**

## Pendências

1. Requalificar o prefill após a flake de digest (§6) e promover
   (`DS4_QWEN_DENSE_GDN_SPLIT_PREFILL`).
2. Front-end batch row-split (layout compacto por rank).
3. Etapa 3 (QSA): ver
   [HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md](HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md).
