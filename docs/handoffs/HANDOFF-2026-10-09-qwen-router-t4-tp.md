# HANDOFF — Qwen #6: router F32 token-tile no bridge TP-EP (2026-10-09)

Campanha #6 do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8.  O mecanismo (GEMM F32 token-tiled `vk_matvec_f32_toktile.comp`,
TM=8/16, R=4, tile de ativação em LDS, island `max_diff=0`) já estava
qualificado/promovido no single-node desde 2026-09-12
([HANDOFF-2026-09-12-qwen-router-f32-toktile.md](HANDOFF-2026-09-12-qwen-router-f32-toktile.md));
esta campanha integrou-o no bridge TP-EP.

**Artefato principal**: [t4.txt](../audits/artifacts/qwen-router-t4-20261009/t4.txt)
(runs em `docs/audits/artifacts/qwen-router-t4-20261009/`).

## Mudança

Em `qwen_vulkan_moe_batch_tp` (`ds4.c`), a projeção do router
`ffn_gate_inp` F32 [2560→512] deixou o matvec genérico
(`ds4_gpu_matmul_f32_tensor`, peso relido por token) e passou a usar
**`ds4_gpu_matmul_f32_rows4_tensor`** — que para `n_tok >= 16` seleciona
o **GEMM F32 token-tiled** (mesma ordem por lane e mesma árvore
`subgroupAdd(32)` do rows4 ⇒ **bit-exato**); abaixo disso cai no rows4
baseline, também de mesma aritmética por (linha, token).  A fronteira
host (readback dos logits, top-k CPU, remap local, digest de rota e
gate) **não muda**.

## Resultados (par 50/50, prompt 979 tok, gen 8)

| braço | prefill | geração | `batch_moe` líder |
|---|---:|---:|---:|
| off (`433be7a48fb4d7dd`) | 14,16 / 14,28 t/s | 6,99 / 6,90 t/s | 3921,97 / 3925,05 ms |
| on (`8f14011e7f4f419a`) | **14,50 / 14,76 t/s** | 7,00 / 7,25 t/s | **3750,58 / 3701,41 / 3800,44 / 3725,31 ms** |

- **Prefill +2,9%** (14,22 → 14,63 t/s); estágio `batch_moe` do líder cai
  **~180 ms por chunk M64** (3923 → 3744), consistente com o alvo do
  audit (router ~139 ms/M64 L → ~40).
- Geração neutra; kill switch
  `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0` (rows4 baseline).
- Caveat: a flake COMMON-RISK do fast-RDMA (§6) derrubou 3 de 6 runs; o
  A/B usa os válidos.  Como o kernel é bit-exato por construção e a
  fronteira host não muda, o risco de ties/digest é do transporte, não
  da mudança.

## Binário

`8f14011e7f4f419a` L+W (T1 + T5 words + T4); controle sem T4
`433be7a48fb4d7dd`.  **Nada commitado.**
