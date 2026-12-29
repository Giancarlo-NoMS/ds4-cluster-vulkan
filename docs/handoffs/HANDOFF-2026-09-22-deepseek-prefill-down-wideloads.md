# HANDOFF — DeepSeek V4 prefill: rank 12 (wider loads no down Q2_K)

Data: 2026-09-22 (-03). Audit: `AUDIT-deepseek-v4-prefill-vulkan.md`
§8/rank 12. Artefatos: `docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-h/`, `h-dumps-def/`, `h-tim-def-f1024-r1.csv`).

## 1. Resultado

O kernel do down agrupado (`vk_moe_down_tile_q8k.comp`) trocou os loads
escalares do bloco Q2_K por loads mais largos, seguros pelo alinhamento de
84 B do bloco:

- 4× `u16` de `qs` → **2× `u32`** (8 bytes contíguos em offset 4-alinhado);
- 4× `u8` de `scales` → **2× `u32`** (janela de 8 bytes em `+8*iq`,
  extração por byte);
- 2× `u16` de `d`/`dmin` → **1× `u32`** (par f16 em `+80`).

Mesmos bytes lidos → o dot inteiro e a correção afim são **bit-exatos**
(dump F1024 `6f808a9653b9508a` idêntico).

| Métrica (F1024) | antes | depois | ganho |
|---|---|---|---|
| kernel `vk_moe_down_tile_q8k` (43 camadas) | 4 185,6 ms | **3 938,5 ms** | 1,063× (−5,9%) |
| E2E (1 run, guard 80 GiB/5,7 GiB) | 36,18 t/s | **36,54 t/s** | +1,0% |

Parity MOE 96/0. **Acumulado do dia no F1024: 31,5 → 36,54 t/s (+16%)**.

O par gate/up IQ2_XXS não recebeu a mesma mudança: o bloco IQ2 tem 66 B, e o
chunk de grid em `gb+2+8g` fica 2 mod 4 para blocos pares — um load `u32`
seria desalinhado. Fica documentado como bloqueado pelo layout (o audit §12
já avisava).

## 2. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `e385bc6a957bc142` |
| `ds4-bench` | `a22c041fd3d3417e` |
| `vk_moe_down_tile_q8k.comp` | `25ecee76e08dec36` |
| `vk_moe_down_tile_q8k.spv` | `df68de1ed69f9a2c` |
| `tests/test_vulkan_parity` | `e7a9625e5483000c` |
| `tests/test_vk_microbench` | `e036eeab253ee2fa` |

Binário sincronizado no worker (`e385bc6a957bc142`). TP-EP 65/35 F1024
Q8K com este binário: **55,14 t/s** (binário G: 54,76; qualificação
original: 47,21).
