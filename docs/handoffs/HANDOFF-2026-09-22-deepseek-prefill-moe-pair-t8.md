# HANDOFF — DeepSeek V4 prefill: Campanha F (par MoE TILE_M=8)

Data: 2026-09-22 (-03). Complemento da campanha E (rank 2 do audit).
Artefatos: `docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-f/`, `e2-dumps-*`).

> Nota: o binário desta campanha foi reconstruído pela campanha G (atenção
> tiled); os hashes abaixo são os do build da época.  Estado atual no
> `RESUME.md` / handoff da campanha G.

## 1. Resultado

O par gate/up IQ2_XXS×Q8_K passou de TILE_M=4 (NR0=8, 16 rows/WG) para
**TILE_M=8 (NR0=4, 8 rows/WG)**: a decodificação IQ2 é amortizada em 8
tokens em vez de 4. O down tile continua com os descritores TILE_M=4 (o
par usa um segundo conjunto de descritores, `g_moe_tile8_*`).

| Métrica (F1024) | T=4 | T=8 | ganho |
|---|---|---|---|
| kernel pair (43 camadas) | 6 341,8 ms | **5 919,2 ms** | 1,071× |
| soma dos histogramas TS | 29 556,9 ms | 29 024,2 ms | −533 ms |
| **E2E (2 reps)** | 34,72 / 34,69 t/s | **35,14 / 35,14 t/s** | +1,3% |

Bit-exato: M14 `T=8 vs T=4` **diff=0**; dumps de fronteira F1024 T8 e T4
byte-idênticos (`6f808a9653b9508a`, que já é o resultado do tile E).
Parity 2002/0 + MOE 96/0. Kill switch `DS4_VK_MOE_PAIR_T8=0`.

Acumulado do dia (single-node F1024): baseline 31,5 → **35,14 t/s (+11,6%)**,
com o down tile (E, +8,3%) e o par T8 (F, +1,3%).

## 2. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `b50676b241f960ef` |
| `ds4-bench` | `b12d2bf4a9128fd5` |
| `ds4_vulkan.c` | `47d48dbb25db69e0` |
| `vk_moe_pair_swiglu_ot3_tile_q8k_t8.comp` | `a110291040ee5b71` |
| `vk_moe_pair_swiglu_ot3_tile_q8k_t8.spv` | `6731244af3da3260` |
| `tests/test_vulkan_parity` | `c337feff6d5ace83` |
| `tests/test_vk_microbench` | `4904e0f87bc20b0c` |

Kill switches: `DS4_VK_MOE_PAIR_T8=0` (par T=4),
`DS4_VK_MOE_Q8K_DOWN_TILE=0` (down denso), `DS4_VK_MOE_Q8K=0` (par FP32).

## 3. O que ficou aberto

- T=16 no par: `xw[16][8]` estoura registradores; T=8 é o teto prático.
- Down tile T=8: `acc/qys[8][4]` + `xa/xb[8][4]` também estouram; T=4 fica.
- F4096 headless (`queue-*-headless.queue`).
- TP-EP com o binário novo (sweep no cluster): 65/35 F1024 Q8K = **52,31 t/s**
  (melhor que 70/30 = 51,66, −1,3%); F2048 65/35 = 48,65 t/s. O split
  ótimo da qualificação segue valendo com os kernels novos.
