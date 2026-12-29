# Handoff — D2: poda da travessia compressed no CM DeepSeek

Data: 2026-10-10.  Implementa a campanha **D2** do
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5.  Artefatos: [deepseek-d2-cm-20261010](../audits/artifacts/deepseek-d2-cm-20261010/)
(`RESULTADO.txt`, `m17-matrix-fix.txt`, `m17-nc512-vis64-fix.txt`,
`parity-cm-ab.log`, filas/estados, `runs4/`, `runs5/`).

## Resultado

- Shader CM publica a união de `comp_hi` das 16 linhas do workgroup e
  limita a travessia a `ceil(união/16)`; o wrapper converte só o prefixo
  F32→F16 visível `min(n_comp,(pos0+n_q)/ratio)` padded a 16, mantendo
  `n_comp` original na ABI.  Kill `DS4_VK_ATTN_PREFILL_CM_PRUNE=0`.
- Fixture da auditoria (NC512/vis64): CM+conversão **11,462 → 3,61 ms
  (−69%)**, igual ao controle NC64 (3,54); erros vs tiled idênticos.
- Matriz M17 completa (default/window/topk/cmask/tail) sem regressão;
  paridade CM 254/0.
- E2E no par (ABBA 4+4, 979 tok): 32,81 vs 32,66 t/s = **+0,5% (ruído)**
  — como a auditoria previu (o modelo passa prefixo limitado ao chunk).
  Trajetória 32/32, max|dlogit| **0,000** (bit-exato).
- **Achado**: `subgroupMax` dentro de `if (l==0)` é UB de fluxo
  divergente; encolhia a união e podava blocos visíveis (drift 0,636).
  Movido para fluxo uniforme; ON×OFF ficou bit-exato.  Trim sem prune lê
  além do buffer (ring reset) — as duas metades andam juntas.

## Implementação

- `vulkan/shaders/vk_attn_prefill_cm.comp` — `comp_union[4]`,
  `subgroupMax` uniforme, `n_comp_blk` pela união, flag 32 desliga.
- `ds4_vulkan.c` — `comp_vis`/`comp_rows` no caminho CM, flag 32 no kill.

## Reprodução

```sh
make -j16 tests/test_vk_microbench
DS4_MB_M17_ONLY=1 DS4_MB_M17_COMP_ONLY=1 DS4_MB_M17_COMP_F32=1 \
  DS4_MB_M17_NC=512 DS4_MB_M17_NQ=256 DS4_MB_M17_POS0=0 \
  DS4_MB_M17_FIRST_KPOS=0 DS4_MB_M17_RATIO=4 tests/test_vk_microbench
DS4_VK_ATTN_CM_AB_ONLY=1 tests/test_vulkan_parity
```

Binário final `e5ef0ba595161065` L+W; backup `ds4.pre-d2cm`
(`8838d43fe1ff6885`).  Nada commitado.
