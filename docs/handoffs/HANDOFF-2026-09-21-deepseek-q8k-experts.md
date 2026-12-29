# HANDOFF — DeepSeek V4 prefill: experts Q8_K + integer dot (campanha 5, 2026-09-21)

Status: **single-node PROMOVIDO a default** (2026-09-21). TP-EP ainda pendente
(qualificar só depois, com autorização do usuário). Documento final; a versão
interina (escrita antes do F8192, como seguro contra o crash de X) foi substituída.

## 1. O que foi feito

Integração e promoção do caminho Q8_K + integer dot nos experts roteados
(executa a recomendação 1 do §12 do handoff anterior):

- `vulkan/shaders/vk_q8_k_quantize_exact.comp` — quantizador Q8_K DeepSeek-specific
  com divisão/produto em fp64, **bit-idêntico** ao `ds4_quantize_row_q8_K` da CPU
  (`diff=0`; o `vk_qwen_q8_k_quantize` divergia em empates `prod=±63.5`).
  Habilitar fp64 no backend não alterou o Qwen (feature global já encadeada).
- `vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp` — pair gate/up IQ2_XXS ×
  Q8_K com `dotPacked4x8EXT`, TILE_M=4 (NR0=8).
- `vulkan/shaders/vk_moe_sum6_q8k.comp` — down Q2_K × Q8_K + addend, consumindo o
  Q8_K do mid por (token, slot).
- Integração no `ds4_vulkan.c`: quantiza x → pair Q8K T4 → quantiza mid →
  sum6 Q8K, com scratch `g_moe_q8k_xq` / `g_moe_q8k_midq` (crescimento sob demanda).
  Força o caminho gathered/tile; rowlist legado e LDS são ignorados.
- **Default desde a promoção**: ativo para `n_tokens >= 2` / `n_owned <= 256`
  (DeepSeek-only, tipos IQ2_XXS/Q2_K; Qwen não usa esse entry point) e
  **single-node** (`n_bind_expert == n_total_expert`). O TP-EP permanece no par
  FP32 até a qualificação; `DS4_VK_MOE_Q8K=1` força o caminho Q8_K também no
  shard, e `DS4_VK_MOE_Q8K=0` restaura o FP32 em qualquer caso.
- Teste integrado na parity (`test_moe_q8k_batch`) + M14 no microbench
  (`DS4_MB_M14_ONLY=1`, `DS4_MB_NT=`). O harness da parity fixa
  `DS4_VK_MOE_Q8K=0` no `main` para os testes de referência FP32; o teste Q8_K
  liga o flag explicitamente e o restaura para 0.

### Bugs corrigidos durante a integração (todos com regressão de teste)

1. Quantizador: empate de arredondamento (`lrintf` even vs GPU odd) → shader exato fp64.
2. `vk_moe_sum6_q8k`: stride do chunk de 8 bytes era `2u*k` (8 B) em vez de `8u*k` (32 B).
3. `vk_moe_sum6_q8k`: `qys[]` somava os 2-bit do Q2 (`pa`/`pb`) em vez do q8 (`xa`/`xb`).
4. `vk_moe_sum6_q8k`: packing even/odd copiava o chunk verbatim em vez de separar
   bytes pares/ímpares (`xa=u0`, `xb=u1` → `xa=pares`, `xb=ímpares`).
5. **Contrato down**: `/4^k` era aplicado depois de extrair os bits deslocados
   (o FP32 usa bits não-deslocados e a divisão compensa); no Q8_K isso escalava o
   termo principal. Sintoma: layer 0 GPU Q8K divergia 0.37 do oráculo CPU canônico
   e a trajetória degenerava. Após o fix: **GPU == canônico CPU em 6.8e-08** na
   layer 0 real.

## 2. Estado a confiar (fim da campanha, pós-promoção)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4.c` | `7084bac9d767c8f0` (inalterado) |
| `ds4_vulkan.c` | `fd0d94875db840e2` (default Q8K single-node) |
| `tests/test_vulkan_parity.c` | `9cd2505b36335826` (pin FP32 + restore) |
| `tests/test_vk_microbench.c` | `3c1ecc2f4be65a64` (inalterado desde o M14) |
| `vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k.comp` | `a7e06a4112845b44` |
| `vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp` | `bba5bdf6f32633f9` |
| `vulkan/shaders/vk_moe_sum6_q8k.comp` | `6187156394b467e2` |
| `vulkan/shaders/vk_q8_k_quantize_exact.comp` | `c31673ac8098d115` |
| `ds4-bench` | `ceee186b21cae954` |
| `tests/test_vulkan_parity` | `63980989e7d7b857` |
| `tests/test_vk_microbench` | `c4a6508bef82a8aa` |

Qwen intocado (`ds4_qwen*`, shaders Qwen e o quantizador compartilhado não foram
alterados; a parity completa 1983/0 cobre o Qwen).

## 3. Validação single-node

| Gate | Resultado |
|---|---|
| `DS4_VK_MOE_ONLY=1` parity | **77/0** (mid 3.5e-07, out 1.27e-06) |
| `DS4_VK_ALLOW_FULL_PARITY=1` parity completa | **1983/0** (antes e depois da promoção) |
| M14 NT=1024: x quantize vs CPU | `diff=0` |
| M14 NT=1024: pair gate/up vs oráculo | exato (mid 8.2e-07) |
| M14 NT=1024: T=4 vs T=2 | `diff=0` |
| M14 NT=1024: sum6 vs CPU | max_rel 1.8e-04 (associação float) |
| Layer 0 real (GGUF, token 0): GPU Q8K vs canônico CPU | **6.8e-08** |
| Rotas layer 0 (`ffn_moe_topk`/`ffn_moe_weights_scaled`) off vs on | **bit-idênticas** |
| Rotas layers >0 (F128) | drift crescente: layer 1 topk idêntico; ~80% overlap no layer 42 |
| Frontier logits F1024 off vs on | argmax **7117 idêntico**; top8 8/8, top32 31/32, top512 475/512; max\|diff\|=2.1 (pré-fix: argmax diferente, max\|diff\|=43.95, top32 0/32) |
| Trajetória greedy `ds4 -n 96 --temp 0` | coerente; prefixo comum 47 palavras com o FP32, depois diverge (contrato Q8_K); **Q8K determinístico (2 runs byte-idênticos)**; default == flag explícita byte-idêntico |
| Sampling `--temp 0.8 --seed 42` | coerente, sem NaN |
| Smoke pós-promoção F1024 | default **31.56 t/s** com a linha Q8K; `DS4_VK_MOE_Q8K=0` **27.89 t/s** sem a linha (kill switch ok); rebuild final (default single-node) **31.54 t/s** |

### E2E real (IQ2_XXS, prefill fresco 1 chunk, `--gen-tokens 0`)

| Frontier | FP32 | Q8_K (default) | Ganho |
|---:|---:|---:|---:|
| 1024 | 27.81 t/s | **31.53 t/s** | **+13.4%** |
| 4096 | 22.47 t/s | **24.86 t/s** | **+10.6%** |
| 8192 | 22.02 t/s | **24.23 t/s** | **+10.0%** |
| 1024 (com dump de logits) | 27.89 | **31.55** | +13.1% |

M14 kernels (NT=1024): pair 234.4 → 139.7 ms (T4, 1.68×); sum6 174.1 → 165.3 ms;
pair FP32+sum6 = 408.5 ms vs Q8K T4 completo 307.1 ms (1.33×); quantizers ~2.1 ms.

## 4. Pendência

1. ~~Qualificação TP-EP~~ **FECHADA (2026-09-21, mesma data)**: par 65/35
   RDMA qualificado com Q8_K — parity TP-split 96/0 (soma dos ranks
   6.6e-07), determinístico, argmax estável; prefill no par F1024 47,21 t/s
   (vs 31,53 single, 1,48×; +13,3% sobre o FP32 do par), F4096 40,25 t/s
   (1,62×; +11,2%). F8192 exige `--prefill-chunk 2048` (o chunk default 4096
   trava o par no segundo chunk, FP32 também). Ver
   `HANDOFF-2026-09-21-deepseek-tp-q8k-qualification.md`.

## 5. Reprodução

```sh
# build
vulkan/shaders/gen_spv.sh && make -j16 tests/test_vulkan_parity tests/test_vk_microbench

# gates
DS4_VK_MOE_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_ALLOW_FULL_PARITY=1 ./tests/test_vulkan_parity
DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 ./tests/test_vk_microbench

# E2E default (rodar sempre sob o guard, que salva o snapshot de sessão)
GTT_LIMIT_GIB=95 MEM_FLOOR_MIB=1200 scripts/vk-test-guard.sh /tmp/report.txt "label" -- \
  env DS4_VK_SKIP_MEM_GATE=1 ./ds4-bench -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 1024 --ctx-max 1024 --step-incr 1 --gen-tokens 0

# kill switch FP32
env DS4_VK_SKIP_MEM_GATE=1 DS4_VK_MOE_Q8K=0 <comando acima>
```

## 6. Nota de ambiente (importante)

Os runs de F4096/F8192 chegam a `MemAvailable` ~4–5 MiB com GTT 83–90 GiB
(o gate de admissão do working tree recusa DeepSeek residente nesta máquina;
tudo usa `DS4_VK_SKIP_MEM_GATE=1`). Foi nessa pressão que o X/sessão caiu em
2026-09-21 13:09 (sem fault de GPU no dmesg; a mensagem `VM memory stats ...
non-zero when fini` do amdgpu é do exit normal do processo). O engine tem
`oom_score_adj=1000`, mas o desktop ainda sofre. Rodar um teste por vez, com
o guard, e evitar contexto maior sem necessidade.
