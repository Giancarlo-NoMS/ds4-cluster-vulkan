# Handoff — D4: Q8 CM dense do DeepSeek sem matriz F16 (tile K128)

Data: 2026-10-11.  Fecha a campanha condicional **D4** do
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5/§6.  Artefatos: [deepseek-d4-q8cm-20261010](../audits/artifacts/deepseek-d4-q8cm-20261010/)
(`RESULTADO.txt`, `d4-island*.txt`, `d4-tile64-fixed.txt`, `parity-cm-*.log`,
filas/estados, `runs*/`).

## Resultado

- **C16×64 promovido**: `vk_matvec_q8_0_coopmat_tile64.comp` dequantiza o
  tile 16×K128 de Q8_0 em LDS **uma vez** e mantém 4 fragmentos 16×16
  (64 tokens) por workgroup; bit-exato vs o caminho convertido
  (`diff64 = 0` em todos os shapes/M) e **1,35–3,32× mais rápido em M=512**
  (q_a 1,57×, kv 1,68×, out_b 3,32×, q_b 1,35×).
- **E2E no par DS (3+3, 979 tok)**: **33,87 vs 32,87 t/s = +3,0% prefill**,
  6/6 OK, stdout md5 `fcc8bca2…` idêntico, trajetória gen32 **32/32 tokens,
  max|dlogit| 0,000**.  Paridade CM isolada **63/0**.
- Kill switches: `DS4_VK_Q8_CM_TILE=0` (caminho convertido q8→f16 + CM),
  `=16` (ilha C16×16, perde em M512), default = tile64.

## Achados de percurso

- A ilha C16×16 vence só no `out_b` em M512; a integração full regrediu
  **10,3%** e o seletor por shape **2,8%** → ambos revertidos antes do
  C16×64.
- O protótipo C16×64 saía zerado/nondeterminístico: **faltava
  `layout(local_size_x = 32, ...)`** (workgroup de 1 lane → coopmat lixo).
  Com a declaração ficou exato e rápido.

## Implementação

- `vulkan/shaders/vk_matvec_q8_0_coopmat_tile64.comp` (novo).
- `ds4_vulkan.c`: include + seleção por `DS4_VK_Q8_CM_TILE` no
  `matvec_q8_0_common_ex` (site contíguo; o output_a agrupado segue no CM
  antigo).
- `tests/test_vk_microbench.c`: braço `t64` no `DS4_MB_D4_ONLY` (M=16..512,
  buffers p/ 512 tokens) + `DS4_MB_Q4_ONLY` (ilha Qwen, negativa).

Binário final `7aa75a3d41244c3f` L+W; backup `ds4.pre-d4t64`.  Nada commitado.
