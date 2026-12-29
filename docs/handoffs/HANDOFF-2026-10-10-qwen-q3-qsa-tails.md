# Handoff — Q3: caudas QSA com M arbitrário

Data: 2026-10-10.  Implementa a campanha **Q3** do
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5.  Artefatos: [qwen-q3-qsa-tails-20261010](../audits/artifacts/qwen-q3-qsa-tails-20261010/)
(`RESULTADO.txt`, filas/estados, `runs/`..`runs4/`).

## Resultado

- `qwen_vulkan_qsa_batched_enabled`, o seletor ordered e o split de heads
  passam a aceitar M não múltiplo de 16 (16 ≤ M ≤ 128) com o tail ligado;
  M < 16 segue token-wise.  Default ON; kill `DS4_QWEN_QSA_TAIL_M=0`.
- Trajetória M19: ON×ON e OFF×OFF bit-exatos; ON×OFF 32/32 tokens, drift
  0,155; o controle tudo-token-wise diverge no token 19 — a cauda batched
  é mais próxima do token-wise que o próprio caminho alinhado.
- Throughput neutro (só a cauda muda) e md5 idêntico; cobertura
  M17/19/31/33/63/65.

Binário final `9a8c7a5450a82e7d` L+W.  Nada commitado.
