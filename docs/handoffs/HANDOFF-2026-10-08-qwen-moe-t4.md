# Handoff — Qwen #2: selected Q8_0×F32 expert-major T4 PROMOVIDO (2026-10-08)

Campanha #2 do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8: o batch/prefill do Qwen (selected Q8_0×F32, gate/up/down por
(token,slot)) ganhou o caminho **expert-major T4** (até 4 entradas
compartilham um carregamento de bloco de peso) e foi **promovido a
default**.  Artefatos:
`docs/audits/artifacts/qwen-moe-t4-20261008/` (`perf-ab.txt`,
`qwen-t4-prototype.txt` na campanha anterior, filas/estados `state-ab`,
`state-lp`, `state-ab2`, `state-ab3`, `state-ab3r`, `state-def`,
`state-def2` e runs).

## Implementação

- `vulkan/shaders/vk_qwen_moe_tile_build_q8.comp` (novo) —
  `tile_expert`/`tile_entry0`/`tile_count` a partir dos `offsets` do
  rowlist existente (`vk_qwen_moe_gather_rowlist`).
- `vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4.comp` — gate+up fundidos
  com tiles T4 (lane = bloco de peso mod 32, 4 rows/WG), mesmo contrato do
  `vk_matvec_q8_0_f32_selected`.
- `vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4.comp` — down T4 com **o
  mesmo mapeamento de lanes e ordem de redução do selected** ⇒
  bit-idêntico.
- `ds4_vulkan.c`: `ds4_gpu_qwen_moe_q8_0_t4_batch_tensor()` executa a
  cadeia inteira (gather+tiles+pair+SwiGLU+down+weighted sum) com o
  scratch compartilhado `g_qwen_moe_rl_*` + tiles novos.
- `ds4.c` (`qwen_vulkan_moe_batch_tp`, branch `q8_0_experts`): usa o
  bridge; **default ON** com kill switch `DS4_QWEN_MOE_Q8_T4=0`
  (whitelist de env em `ds4.c` atualizada).  Fallback = selected chain.
- `ds4_gpu.h`: declaração da API.
- Testes: seção T4 na `test_qwen_expert_selected_q8_0_f32` (oráculo +
  byte-exatidão; outputs zerados antes para não mascarar escrita ausente)
  e microbench `DS4_QWEN_Q8_0_T4_BENCH_ONLY=1` no
  `test_qwen_vk_microbench.c`.

## Resultados

- **Bench kernel (M64 sintético)**: selected 32.94 ms → T4 **20.79 ms
  (1.585×)**; down 10.53 → 8.78 ms, pair 22.41 → 12.01 ms.
- **Paridade**: Qwen batch-only **15509/0**, incluindo `diff=0`
  byte-exato T4 vs selected.
- **E2E (par 50/50)**: prefill **11.93–12.15 → 14.33 t/s (~+19–20%)**,
  geração inalterada, **stdout md5 `34ce421f7f83e7e937cc466a06d8ccf8`
  idêntico ao baseline do audit** (bit-exato E2E).  Aceite pós-promoção:
  default sem env 14.33 t/s + md5 baseline; kill switch `=0` 11.93 t/s.
- Variante explorada e **não promovida**: down row-per-lane (não
  bit-exato) media +31% de prefill, mas a trajetória divergia em
  near-tie (step 1, margem 0.15); descartada em favor da bit-exata.

## Bug do caminho (encontrado e corrigido)

A primeira integração do down bit-exato manteve a grade
`(n_embd+127)/128` da versão row-per-lane, mas o kernel usa 4 rows/WG →
só 80/2560 linhas eram escritas; a paridade "bit-exata" passou mascarada
pelos valores velhos do selected.  Fix: grade `(n_embd+3)/4`, limpeza de
`pt`/`ot` no teste e correção do microbench.  Lição: teste de escrita
ausente precisa zerar a saída antes.

## Flake de transporte

A COMMON-RISK do fast-RDMA Qwen (header guard com digests divergentes /
timeout) atingiu ~40–50% dos runs hoje, nos **dois** braços
(`ring_delta=0`, sem fault de device).  Vários runs ON foram perdidos
para ela e repetidos; os completos sustentam o ganho.  Não é atribuível
ao T4 (o baseline também falha).  A causa segue não resolvida — repetir
a qualificação quando o cluster estiver em condições estáveis.

## Hashes (L=W) e estado

| arquivo | SHA-256 (16) |
|---|---|
| `ds4` promovido | `f4ae51b903974bc8` |
| `ds4` validação (pré-promoção) | `6e408f04b1e7060e` |
| `ds4` default anterior | `afbf4e6308cf4a9c` (`ds4.pre-q8t4`) |
| `vk_qwen_moe_pair_q8_0_f32_t4.comp` | `55b67b56514c0fe3` |
| `vk_qwen_moe_down_q8_0_f32_t4.comp` | `0110bd5b57523a20` |
| `vk_qwen_moe_tile_build_q8.comp` | `de4c4e14a41f0240` |
| `ds4.c` | `d9f49c4a6e7dae95` |
| `ds4_vulkan.c` | `0fb599d2c16a4b6e` |
| `ds4_gpu.h` | `0b2ec2164a436cfa` |
| `tests/test_vulkan_parity.c` | `84e5b388dbac6c0f` |
| `tests/test_qwen_vk_microbench.c` | `860a9bcb8c52e201` |
| `Makefile` | `de15055cd47c7aca` |

Nada commitado.  Próximo da fila do audit §8: #3 (GDN/QSA por heads),
#5 (PLE reader) ou #6 (router F32 token-tile) — ver
[PROMPT-2026-10-08-qwen.md](PROMPT-2026-10-08-qwen.md).
