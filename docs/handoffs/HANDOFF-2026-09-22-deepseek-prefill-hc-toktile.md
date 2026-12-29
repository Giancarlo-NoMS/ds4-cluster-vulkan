# HANDOFF — DeepSeek V4 prefill: Campanha C (HC FP16 token-tiled)

Data: 2026-09-22 (-03). Prompt de origem:
`docs/handoffs/PROMPT-2026-09-22-deepseek-prefill-next-phase.md` (§6, rank 4).
Escopo: single-node Vulkan. Artefatos:
`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-c/`, `state-c-ts/`, `c-dumps-*`, `route-hist-f1024*.{csv,txt}`).

## 1. Resultado

O fold HC FP16×FP16 (`ds4_gpu_matmul_f16_rms_fold_tensor`, 86 chamadas/chunk)
deixou de rodar 1 linha × 1 token por workgroup (grid `(24,B)`, 32 threads) e
passou a usar um tile de registradores **4 linhas × 8 tokens** com os mesmos
spec constants (TR/RR) e a mesma aritmética por (row, tok). Bit-exato.

| Métrica | 1x1 (kill switch) | token-tiled (default) | Ganho |
|---|---|---|---|
| kernel `vk_matvec_f16x16*` (86 dispatch) | 156,76 ms | **87,71 ms** | **1,79×** |
| soma dos histogramas TS F1024 | 32 507,1 ms | 32 405,7 ms | −101,4 ms (−0,31%) |
| E2E F1024 (2 reps) | 31,57 / 31,58 t/s | **31,64 / 31,60 t/s** | +0,1–0,2% |

O estágio é só ~0,5% do wall, então o ganho E2E é pequeno mas consistente
(as duas reps do default são ≥ as duas do kill switch; o baseline da
campanha A no mesmo recorte é 31,52–31,59). Sem regressão.

## 2. Implementação

- `vulkan/shaders/vk_matvec_f16x16_toktile.comp` (novo): mesma estrutura do
  `vk_matvec_f16x16.comp` (lane → 4 halfs via `uint64`, iteração de 128 K,
  `dot` + `subgroupAdd(32)`), com `acc[RR][TR]`; grid
  `(ceil(out_dim/RR), ceil(n_tok/TR))`, 32 threads, spec constants 0=TR,
  1=RR. Produção: TR=8, RR=4 (tile 4x8).
- `ds4_vulkan.c`: `ds4_vk_f16_fold_toktile_enabled()` (kill
  `DS4_VK_F16_FOLD_TOKTILE=0`) + `f16x16_toktile_pipeline(tr, rr)`; o
  impl usa o tile quando `n_tok >= 8 && out_dim >= 4`, senão cai no 1x1.
- `Makefile`: shader na lista `VULKAN_REQUIRED_SHADER_{SRCS,HEADERS}`.

## 3. Gates

| Gate (fila `state-c`, 11/11 rc=0) | Resultado |
|---|---|
| `DS4_VK_ALLOW_FULL_PARITY=1 tests/test_vulkan_parity` (default ON) | 2002 checks, 0 falhas |
| full parity com `DS4_VK_F16_FOLD_TOKTILE=0` | 2002 checks, 0 falhas |
| `DS4_VK_MOE_ONLY=1 tests/test_vulkan_parity` | 96 checks, 0 falhas |
| `DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 tests/test_vk_microbench` | pair Q8K 1,12×; T4 1,65×; sum6 1,05×; coopmat checksum ok |

Dumps de fronteira F1024 (byte-idênticos):

| Braço | SHA-256(16) |
|---|---|
| default (toktile ON) | `0bf887aa059163a9` |
| `DS4_VK_F16_FOLD_TOKTILE=0` | `0bf887aa059163a9` |
| baseline campanha A | `0bf887aa059163a9` |

Guard desktop durante a fila: pico 80 GiB de GTT, MemAvailable mín.
6 288 MiB — envelope seguro (ver `HANDOFF-...shared-fusion.md` §6).

## 4. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `f1d28bd41620a83a` |
| `ds4-bench` | `0c7cd44c8af1775c` |
| `ds4.c` | `66fdfea9b8ad642a` |
| `ds4_vulkan.c` | `c307396c957280f2` |
| `vulkan/shaders/vk_matvec_f16x16_toktile.comp` | `51bc38114aeab8fc` |
| `vulkan/shaders/spv/vk_matvec_f16x16_toktile.spv` | `19bb05632fd8fc71` |
| `tests/test_vulkan_parity` | `70ce110b601adc38` |
| `tests/test_vk_microbench` | `e9c0cac346d1f659` |

Kill switch: `DS4_VK_F16_FOLD_TOKTILE=0` (validado em parity e logits).

## 5. F4096 e geometria

- F4096 (timings + dumps A/B) ficou em `queue-c-headless.queue`: pico
  ~83,7 GiB derruba o Xorg; rodar com o X parado (ver §6 do handoff de B).
- A geometria TR=8/RR=4 não foi varrida; o ganho de kernel já é 1,79× e o
  estágio é pequeno. Se um dia valer, os spec constants já permitem
  `f16x16_toktile_pipeline(tr, rr)` sem tocar no shader.
- Dense retune (shapes reais de Q8/grouped/FP16) segue aberto — o audit
  pede medição antes; o perfil TS desta campanha (`state-c-ts/`) é a linha
  de base (`vk_matvec_f16_tiled_spv` 4,8%, sum6 22%, Q8 dense etc.).

## 6. Campanha D — medição obrigatória entregue

`c-route-hist-f1024` (env `DS4_VK_ROUTE_HIST=1`, readback por camada)
gerou `route-hist-f1024.csv` (8 519 linhas) + resumo
`route-hist-f1024-summary.txt`. F1024 fresco, 43 camadas, top-6
(6 144 linhas/camada, 256 experts/camada):

| Faixa m_e | Experts-camada | Linhas cobertas |
|---|---|---|
| m0 (sem rota) | 2 490 (22,6%) | 0 |
| m1 | 1 175 (10,7%) | 1 175 |
| m2-3 | 1 402 (12,7%) | 3 366 |
| m4-7 | 1 456 (13,2%) | 7 658 |
| m8-15 | 1 360 (12,4%) | 15 062 |
| m16-31 | 1 481 (13,5%) | 33 097 |
| m32-63 | 915 (8,3%) | 40 288 |
| m64+ | 729 (6,6%) | **163 546 (62%)** |

Leitura: ~23% dos experts-camada ficam ociosos (puláveis); 6,6% concentram
62% das linhas (tile cheio); o miolo 4-31 (39%) pede tile compacto; m≤3
(23%) pede fallback tiny-row. Camada 0 é atípica (256 experts usados,
max_m 105, tudo em 8-31). O scheduler de reuse (D) tem dados para projetar.

## 7. O que ficou aberto

- F4096 de C (headless) e o route-hist em ctx maior.
- Scheduler D com histograma real (este handoff entrega a medição).
- Dense retune do audit §6.
