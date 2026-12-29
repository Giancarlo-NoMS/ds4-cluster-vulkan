# Handoff — Qwen #2: protótipo expert-major T4 no selected Q8_0×F32 (2026-10-08)

Início da campanha #2 do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8 (Qwen batch selected): protótipo de **mecanismo** com oráculo, antes de
qualquer integração no caminho de produção.  Artefatos:
`docs/audits/artifacts/deepseek-batch-gate-20261008/qwen-t4-prototype.txt`.

## O que foi feito

Dois shaders novos (protótipo, ainda **não usados pela produção**):

- `vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4.comp` — gate+up fundidos com
  tiles expert-major de até 4 entradas (token,slot): lane = bloco de peso
  mod 32, 4 rows por WG (4 subgrupos), o `block_q8_0` de gate/up é carregado
  uma vez por lane e reusado nas 4 entradas; contrato idêntico ao
  `vk_matvec_q8_0_f32_selected` (Q8_0×F32, sem quantizar ativação, mesmo
  layout por (token,slot)).
- `vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4.comp` — down com mapeamento
  linha-por-lane (K=640 = 20 blocos, N=2560): cada lane percorre uma linha
  inteira com todos os 32 lanes ativos (o selected deixa 12/32 ociosos) e
  reusa o bloco de peso nas 4 entradas.

Bancada: `tests/test_qwen_vk_microbench.c`, seção
`DS4_QWEN_Q8_0_T4_BENCH_ONLY=1` (`bench_qwen_q8_0_selected_t4`), geometria
real do M64 (64 tokens × 10 slots, 640 pares, 64 experts, 192 tiles,
padding 1.20×), oráculo Q8_0×F32 local em 48 amostras.

## Resultado

| caminho | gate | up | down | total |
|---|---:|---:|---:|---:|
| selected (produção) | 11.14 ms | 11.12 ms | 10.49 ms | **32.76 ms** (102 GB/s lógicos) |
| T4 protótipo | pair 11.99 ms | (fundido) | 3.88 ms | **15.87 ms** (63 GB/s lógicos) |

**Speedup 2.02–2.07×** na cadeia selected local (bytes lógicos 3.33×
menores; o T4 não sustenta GB/s lógico igual porque as cargas F32 de x
passam a pesar).  Validação: gate 4.5e-6, up 2.5e-6, down 7.1e-7 de
`max_rel` vs o oráculo.

## Próximos passos (integração, não feita)

1. **Tile-build no device**: kernel para construir `tile_expert`/`tile_entry0`
   a partir de `offsets` (o gather `vk_qwen_moe_gather_rowlist` já existe;
   falta só a fase de tiles) + scratch persistente no estilo `g_moe_rl_*`.
2. **Wiring no batch do `ds4.c`**: no branch `q8_0_experts` do
   `qwen_vulkan_moe_batch`, trocar os 3 dispatches
   `ds4_gpu_matmul_q8_0_f32_selected_bases_tensor` (gate, up, down) por
   gather+tile+pair T4 e down T4, mantendo SwiGLU, weighted-sum e o
   intercâmbio EP iguais; flag `DS4_QWEN_MOE_Q8_T4=1` default OFF.
3. **EP/BDA**: bases por expert owned (o protótipo usa bases absolutas
   contíguas); sentinel continua filtrado pelo gather (`e < n_owned`).
4. **Qualificação**: paridade do T4 vs selected (o pair tende a bit-exato;
   o down muda a ordem de redução), digest/rota, trajetória greedy, e ABBA
   E2E no prefill M64 (pegar o novo `queue-profile` Qwen).
5. **Distribuição real**: a rotas reais (121,68 experts distintos em 640
   assignments) dão padding T4 de 1.3835× em vez de 1.20×; a bancada deve
   ser re-rodada com um rowlist mais realista ou o ganho E2E medido direto.

## Hashes e estado

- `vk_qwen_moe_pair_q8_0_f32_t4.comp`=`55b67b56514c0fe3`
- `vk_qwen_moe_down_q8_0_f32_t4.comp`=`86869524e36700e4`
- `tests/test_qwen_vk_microbench.c`=`9e30c15261ca34c7`
- `Makefile`: os dois shaders entraram em `VULKAN_REQUIRED_SHADER_SRCS`,
  `_HEADERS`, `_ARTIFACTS` e nas deps do `test_qwen_vk_microbench.o`.

Produção intocada (`ds4`=`afbf4e6308cf4a9c` L+W, M1 + escala inteira
promovidos).  Nada commitado.  Nada rodando; líder e worker drenados.
