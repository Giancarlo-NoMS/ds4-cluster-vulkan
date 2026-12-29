# Handoff — Q1: MoE Qwen Q8_0×F32 T4 com hoist + 2 linhas/wave

Data: 2026-10-10.  Implementa a campanha **Q1** do
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5 (etapas 1 e 2): cargas/reuso do T4 Q8_0×F32 do MoE Qwen.
Artefatos: [qwen-q1-hoist-20261010](../audits/artifacts/qwen-q1-hoist-20261010/)
(`RESULTADO.txt`, `isa/`, filas/estados, `runs/`, `runs2/`, `runs3/`, `runs4/`).

## Resultado

- **ISA**: o ACO **não** hoista `float(qs[i])`; a referência tem 256
  `v_cvt_f32_i32` no pair e 128 no down, um por (entrada do tile ×
  elemento).  Fecha a dúvida da etapa 1 do audit.
- **Shaders novos** `_t4_hoist` (pair e down) com spec constants `PK`
  (pacote de conversão) e `RROWS` (linhas por wave), bit-exatos vs a
  referência (memcmp diff=0).
- **Microbench M64**: pk8_r2 total 16,20 ms vs 20,85 ms da referência
  (**1,288×**; pair 12,14→10,02, down 8,71→6,14).  pk4_r1/pk8_r1/pk4_r2
  ganham menos; pk8_r2 venceu em 3 repetições.
- **Sweep de M** (gate do audit M16/32/64/128, bit-exato em todos):
  1,082× / 1,105× / 1,271× / 1,417×.
- **E2E no par** (ABBA 4+4, prompt 979 tok, gen16 ctx2048): **18,66 vs
  17,29 t/s = +7,9% prefill**, geração neutra, 8/8 `verdict=OK`, stdout
  md5 `8287c62a…` idêntico em todos os braços (bit-exato E2E).
- **Trajetória** gen32 OFF×ON: 32/32 tokens, top8 8/8, max|dlogit| 0,000.
- **Promoção**: default ON; kill switch `DS4_QWEN_MOE_Q8_T4_R2=0`
  (exercitado no E2E e na paridade).  Pós-promoção (default sem env)
  confirmado.

## Implementação

- `vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4_hoist.comp` e
  `vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4_hoist.comp`: mesmo contrato
  numérico do T4, com o loop de pesos reorganizado em pacotes `PK` e, com
  `RROWS=2`, duas linhas por wave compartilhando cada elemento de x.  A
  ordem por token continua i=0..31 e o epílogo `gd * dot` é único.
- `ds4_vulkan.c`: include dos novos `.spv.h`, spec `{PK=8, RROWS=2}`,
  seleção por `DS4_QWEN_MOE_Q8_T4_R2` (default ON), grids
  `ceil(n_ff/8)` / `ceil(n_embd/8)`, log `hoist=r2|off`.
- `ds4.c`: flag na allowlist do scanner.
- `Makefile`: fontes/artefatos dos shaders novos.
- `tests/test_qwen_vk_microbench.c`: braços pk4/pk8 × r1/r2, gate de
  bit-exatidão por memcmp e nomes de pipeline para o dump de ISA.

## Reprodução

```sh
make -j16 tests/test_qwen_vk_microbench
DS4_QWEN_Q8_0_T4_BENCH_ONLY=1 tests/test_qwen_vk_microbench
DS4_VK_QWEN_Q8_SELECTED_ONLY=1 tests/test_vulkan_parity
# E2E: queue-ab.queue e queue-post.queue em
# docs/audits/artifacts/qwen-q1-hoist-20261010/ via scripts/vk-queue.sh --detach
```

## Próximos passos do audit

Itens 3 (cargas compactas respeitando stride34) e 4 (T8 híbrido
condicional) do Q1 **não** foram feitos: o gate de ≥10% no corpo foi
fechado com pk8_r2 (1,288× no pair+down) e o E2E ficou em +7,9%.  Se
retomar, medir primeiro na ISA se as cargas de peso (17 por bloco por
matriz) e o dispatch indireto ainda têm teto.  Ordem do audit para o
próximo lote: **D1** (F16 batched DS), depois D2/Q2/Q3.

Binário final `7f30046fa73c9f08` L+W; backup do vigente `ds4.pre-q1hoist`
(`ba35171820dae879`).  Nada commitado.
