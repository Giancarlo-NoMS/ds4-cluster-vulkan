# Handoff — desempenho parcial Qwen Q8_0 — 2026-10-12

Leia o [audit](../audits/AUDIT-2026-10-12-desempenho-parcial-qwen-8700g-8500g.md)
e os [artefatos](../audits/artifacts/qwen-q8-current-8700g-8500g-20261012/README.md).

No par líder 8700G / worker 8500G, split 50/50, foram executados dois runs de
logprobs e seis de throughput. O candidato `9313b96d…` selecionou T8 lazy e
plano host-exact em M64 nos dois ranks; o controle `2bcdedde…` usou T4 lazy.
Os 32 tokens comparados tiveram logprobs idênticos (MD5
`7df3e2677b764f68f37669978e33a726`), e os oito runs passaram sem ring reset ou
falha de command submission.

Medianas: prefill 20,47 → 19,84 t/s (−3,08%); geração 6,71 → 6,68 t/s
(−0,45%, neutra). Não há ganho E2E demonstrado no hardware assimétrico atual.
O executável ativo do worker permaneceu `2bcdedde…`; a cópia candidata
temporária foi removida ao final. Repetir o A/B em 8700G/8700G antes da decisão
final sobre T8. Nenhum código-fonte foi alterado nesta medição e nenhum commit
foi criado.
