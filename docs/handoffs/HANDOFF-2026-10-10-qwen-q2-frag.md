# Handoff — Q2: batch128 Qwen com fragmentação do fast gate

Data: 2026-10-10.  Implementa a campanha **Q2** do
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5.  Artefatos: [qwen-q2-frag-20261010](../audits/artifacts/qwen-q2-frag-20261010/)
(`RESULTADO.txt`, filas/estados, `runs/`, `runs2/`, `runs3/`).

## Resultado

- Fast gate passou a enviar **2 mensagens por gate** (fragmento 0 = até 64
  linhas, fragmento 1 = resto/header-only), com `msg_base = seq*2`
  determinístico, ring em mensagens e hello negociando `qwen_fast_frags`.
- Auto-cap TP subiu para **128** quando há fragmentação (kill
  `DS4_QWEN_RDMA_FAST_FRAG=0` volta a 1 mensagem/cap 64).
- A/B 3 runs/braço: M64 18,66; M128 **20,26 t/s (+8,6%)**; frag on/off no
  M64 sem regressão; md5 `8287c62a…` idêntico nos 9 runs.
- Pós-promoção: default 20,61/20,63; killfrag 18,75/18,74; gate legado com
  M128 20,39 (geração cai para 4,42 — o fast gate é o ganho de decode).
- Smoke M128 OK; ring_delta 0/0; trajetória M128×M128 e M128×M64
  **bit-exatas (0,000)**.

## Implementação

- `ds4_tp.c` — exchange fragmentado + `ds4_tp_qwen_fast_fragments()` +
  `qwen_fast_frags` no hello.
- `ds4.c` — guard do transporte aceita cap até `2*fast_rows`;
  `tp_auto_cap` segue a fragmentação.

Binário final `9a8c7a5450a82e7d` L+W; backup `ds4.pre-q2q3-promo`
(`e54a342a9575a7d7`).  Nada commitado.
