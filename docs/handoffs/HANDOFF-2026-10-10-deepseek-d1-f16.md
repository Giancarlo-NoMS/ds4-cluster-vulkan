# Handoff — D1: GEMM F16 batched do DeepSeek com geometria por shape

Data: 2026-10-10.  Implementa a campanha **D1** do
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5.  Artefatos: [deepseek-d1-f16-20261010](../audits/artifacts/deepseek-d1-f16-20261010/)
(`RESULTADO.txt`, `f16t-m{64,128,512}.txt`, filas/estados, `runs/`, `runs2/`).

## Resultado

- Shader novo `vk_matvec_f16_tiled_rr.comp` (tile `RR×TR` com spec
  constants), bit-exato vs o 2×32 promovido em todas as 9 geometrias
  (memcmp integral, `diff=0`).
- Microbench: agregado elegível (compressor gate/kv, indexer q_b, router)
  **23,68 → 17,13 ms = 1,38× (−27,7%)**; melhor por shape 1,13–1,70×.
- E2E no par (ABBA 4+4, 979 tok): **32,62 vs 31,00 t/s = +5,2% prefill**,
  geração neutra, 8/8 OK e stdout md5 `fcc8bca2…` idêntico; trajetória
  32/32 max|dlogit| 0.
- Default ON com kill switch `DS4_VK_F16_TILED_RT=0` (2×32).
- HC 16384→24 (fold 4×8) não herda a geometria; CM F16 não foi preciso.

## Implementação

- `vulkan/shaders/vk_matvec_f16_tiled_rr.comp` — generaliza o dot F16
  (mesma ordem por (linha, token), mesmo tail, mesma árvore).
- `ds4_vulkan.c` — seletor no `ds4_gpu_matmul_f16_tensor`:
  `out_dim > in_dim ? 3×32 : 3×16`, spec hash por variante.
- `Makefile`, `tests/test_vk_microbench.c` (bench `DS4_MB_F16T_ONLY`,
  `DS4_MB_F16T_TOK`).

## Reprodução

```sh
make -j16 tests/test_vk_microbench
DS4_MB_F16T_ONLY=1 DS4_MB_F16T_TOK=512 tests/test_vk_microbench
# E2E: queue-ab.queue em docs/audits/artifacts/deepseek-d1-f16-20261010/
```

Binário `8838d43fe1ff6885` L+W; backup `ds4.pre-d1f16`
(`7f30046fa73c9f08`).  Nada commitado.
