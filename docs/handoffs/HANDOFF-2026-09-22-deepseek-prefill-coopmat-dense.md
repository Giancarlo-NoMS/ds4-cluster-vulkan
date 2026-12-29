# HANDOFF — DeepSeek V4 prefill: Rank 13 (dense Q8 via cooperative matrix f16)

Data: 2026-09-22 (-03). Audit: `AUDIT-deepseek-v4-prefill-vulkan.md` §3/rank 13.
Artefatos: `docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-i/`, `state-j/`, `state-k/`, `i-dumps-cm/`, `j-logprobs-*`).

## 1. Resultado

O estágio dense Q8 (31% do wall, 645 dispatches/chunk decodificando Q8_0→float
no toktile) ganhou um caminho **cooperative matrix f16**:

1. **Prova (M15, microbench)**: GEMM coopmat f16 16x16x16 com tile **16 (out)
   × 64 (tokens)** por workgroup — a linha de peso A é carregada 1× por 64
   tokens. Nas shapes reais: q_a 7,02 → **2,21 ms (3,18×)**, q_b 51,85 →
   **15,63 ms (3,32×)**, out_b 51,28 → **33,93 ms (1,51×)**. O probe M10
   (hot em L1) media 3,8 TFLOP/s; o GEMM streaming atinge 1,4-4,4 TFLOP/s.
   O device expõe **sint8×sint8→int32** (além de f16×f16→f32); o caminho
   f16 foi o escolhido por simplicidade (sem escala por bloco).
2. **Integração** em `matvec_q8_0_common_ex` (opt-in → default): pesos Q8_0
   dequantizados para f16 em scratch por chamada (`vk_q8_0_to_f16`), x
   f32→f16 (`vk_qwen_f32_to_f16`), e o GEMM (`vk_matvec_q8_0_coopmat`).
   Overhead medido: 122 + 65 ms/chunk (0,8%).  Só layouts contíguos nesta
   primeira integração: q_a, kv, q_b, out_b e os três do shared.  O
   **output_a** (strides de grupo) segue no toktile (2 563 ms, 10,5%).
3. **Default por família**: `ds4_gpu_set_q8_coopmat()` é chamado no init do
   grafo com `family == DS4_MODEL_FAMILY_DEEPSEEK4` (Qwen/Metal/CUDA ficam
   no caminho antigo).  Kill switch `DS4_VK_Q8_COOPMAT=0`; `=1` força.

| Métrica (F1024) | toktile | coopmat | ganho |
|---|---|---|---|
| E2E sem output_a | 36,55 t/s | 41,83 / 41,82 t/s | +14,4% |
| **E2E com output_a** | 36,55 t/s | **44,64 / 44,76 t/s** | **+22,3%** |
| kernel coopmat (301+344 dispatches) | — | ~3,7 s | — |
| soma dos histogramas TS | 28 050 ms | ~21 500 ms | −6,5 s |

**Acumulado do dia no F1024: 31,5 → 44,7 t/s (+42%)** (campanhas A, B, C,
E, F, G, rank 12 e rank 13).

## 2. Contrato numérico medido

| Gate | Resultado |
|---|---|
| Full parity (default coopmat, com output_a) | 2002 checks, 0 falhas |
| MOE parity | 96 checks, 0 falhas |
| Dump F1024 coopmat+out_a | argmax idêntico (7117), top8 7/8; max_abs 5,65 / média 0,63 vs o coopmat sem out_a |
| M15b layout agrupado/strided | layout ok (0/512) — isola o shader |
| Rotas coopmat+out_a vs coopmat | 4 207 atribuições (mesma ordem das demais trocas aceitas) |
| Trajetória greedy 16 tokens (toktile vs coopmat+out_a) | **16/16 idênticos** |

O contrato muda de f32 para **f16 nos pesos dequantizados e nas ativações**
do dense; o acumulador coopmat é f32.  A deriva fica na mesma ordem das
mudanças numéricas já promovidas (Q8K, down tile) e a trajetória greedy é
idêntica.

## 3. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `f39059f47c981809` |
| `ds4-bench` | `efe35820efe6aabe` |
| `ds4.c` | `c3cf42a9d32c6268` |
| `ds4_vulkan.c` | `3286d36b82ef6150` |
| `vk_matvec_q8_0_coopmat.comp` | `6c1ea4a2c57c67f5` |
| `vk_q8_0_to_f16.comp` | `49c4aecac503c405` |
| `tests/test_vulkan_parity` | `6e58ac069ca87244` |
| `tests/test_vk_microbench` | `acade88bb3bbac3b` |

Kill switch: `DS4_VK_Q8_COOPMAT=0` (toktile).  Binário sincronizado no
worker (10.10.10.2).

## 3b. TP-EP: coopmat gateado FORA (incidente 2026-09-22)

O par 65/35 F1024 com o caminho coopmat ligado causou **ring reset
(`gfx_0.0.0`) no coordenador e no worker** (dmesg: "Starting gfx_0.0.0 ring
reset" / "device wedged"; Xorg sobreviveu).  O single-node funciona; o
addressing dos pesos dense no shard TP difere e o kernel não foi
qualificado ali.  A condição do coopmat passou a exigir
`!ds4_vk_tp_world_is_two()`; o par fica no toktile (como no binário H) até
uma qualificação dedicada.  O par revalidado pós-gate: **55,30 t/s**
(65/35 F1024 Q8K; sem hang, worker limpo).

## 4. O que ficou aberto

- **output_a**: FEITO (re-tentativa em 2026-09-22).  A chave foi o
  **retire no grow** do scratch (`ds4_vk_retire_tensor` em vez de free
  imediato): o free de um BO ainda referenciado por dispatches pendentes
  causava GPUVM fault de escrita + ring reset.  Com o retire, o ramo
  (conversão do heads inteiro + 8 GEMMs com `x_stride`/`dst_stride`,
  buffers dedicados) passa: **44,64/44,76 t/s (+6,8% sobre 41,8)**,
  parity 2002/0 + 96/0, trajetória 16/16, argmax idêntico.  O shader foi
  isolado antes no microbench (M15b, layout agrupado ok 0/512).
- **int8 coopmat** (sint8×sint8→int32): disponível no device, mas a
  escala por bloco de 32 não cabe em fragmentos coopmat opacos — exigiria
  staging por bloco (store/reload de 1 KB por bloco) cujo custo come o
  ganho.  Não perseguido; o caminho f16 já entrega 3,3× no GEMM.
- **Dequant no load**: pré-dequantizar os pesos Q8→f16 uma vez no init
  elimina os 122 ms/chunk do `vk_q8_0_to_f16` (~0,4% E2E), mas exige
  plumbing de registro dos tensores dense no backend; adiado.
- F4096/long-context do caminho novo (headless fora de escopo).
