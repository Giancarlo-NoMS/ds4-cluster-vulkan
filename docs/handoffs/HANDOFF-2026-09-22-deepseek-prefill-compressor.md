# HANDOFF — DeepSeek V4 prefill: Campanha A (compressor batching + submission)

Data: 2026-09-22 (-03). Prompt de origem:
`docs/handoffs/PROMPT-2026-09-22-deepseek-prefill-next-phase.md` (§4, rank 3).
Escopo: single-node Vulkan. Diário de execução:
`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/WORKLOG.md`.

## 1. Resultado

Duas mudanças no compressor/finalização, ambas **bit-exatas** e com kill
switch, promovidas no binário de trabalho:

1. **RoPE do compressor batizada** — uma dispatch por compressor/chunk em
   vez de uma por linha comprimida (`pos_stride=ratio`).
2. **Fill de estado gravado no CB corrente** — `ds4_gpu_tensor_fill_f32`
   deixa de submeter o CB e abrir outro por fill; o `vkCmdFillBuffer` entra
   no CB ativo após o trabalho já gravado.

Ganho E2E medido (prefill fresco 1 chunk, 2–3 runs):
F1024 31,52–31,54 → **31,59–31,60 t/s** (+0,2%); F4096 24,70–24,83 →
**24,81 t/s** (+0,3%). Efeito pequeno porque o regime é GPU-bound — o alvo
da campanha era a fronteira de submissão, e ela colapsou:
`vk_rope_tail_spv` **11 062 → 212 dispatches/chunk** e `vk submit gaps`
**252 → 1** no F1024. O tempo de GPU não muda (mesma aritmética; a soma dos
histogramas TS segue fechando com o wall).

## 2. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `6d52d4b023d1f926` |
| `ds4-bench` | `7761518299042966` |
| `ds4_vulkan.c` | `1df152251752b56d` |
| `vulkan/shaders/vk_rope_tail.comp` | `c13b83333da250d1` |
| `vulkan/shaders/spv/vk_rope_tail.spv` | `946d0d2ced6f8a51` |
| `tests/test_vulkan_parity` | `05740d1a535f1374` |
| `tests/test_vk_microbench` | `f96679de65662a87` |

(Os hashes de `ds4.c`/`ds4.h` etc. seguem o WIP da árvore, não desta
campanha; a campanha tocou apenas `ds4_vulkan.c` e o shader de RoPE.)

## 3. Mudança 1 — RoPE batizada (`DS4_VK_COMP_ROPE_BATCH`)

- `vk_rope_tail.comp`: o push constant ganhou `pos_stride` (0 == 1);
  `theta_base = pos + token * (pos_stride ? pos_stride : 1)` (linha 53).
  Mesmo índice de linha por workgroup (`n_head=1`), mesma aritmética por
  lane — o stride só muda a base da posição por linha.
- `ds4_vk_rope_tail_impl` (ds4_vulkan.c:9502) passou a aceitar/repassar
  `pos_stride`.
- `ds4_vk_comp_prefill_finish` (ds4_vulkan.c:12379): com o batch ligado,
  chama o impl **uma vez** com `n_tokens=n_comp`, `pos_stride=ratio`
  (theta_base = pos0 + c*ratio, idêntico ao loop de views por linha).
  Kill switch `DS4_VK_COMP_ROPE_BATCH=0` restaura o loop
  `n_comp` dispatches/views (caminho legado validado nos gates).
- Contagem por chunk (F1024): `vk_rope_tail_spv` 11 062 → 212 medidas no
  perfil (212 = 43 layers × ~5 = todos os compressores do chunk em ~1
  dispatch cada; o valor inclui os blocos de warm-up/load do histograma).

## 4. Mudança 2 — fill no CB corrente (`DS4_VK_FILL_IN_CB`)

- `ds4_gpu_tensor_fill_f32` (ds4_vulkan.c:2413): por default não faz mais
  `submit(false)+begin` por fill; grava `vkCmdFillBuffer` no CB alvo
  (`ds4_vk_target_cb()`), com `ds4_vk_barrier_shader_cb(cb)` antes para
  ordenar contra dispatches anteriores. A ordem global é preservada: fila
  de comandos executa o CB na submissão, e fills posteriores entram nele.
- Capture (DSpark) e o kill switch `DS4_VK_FILL_IN_CB=0` mantêm o caminho
  legado (`submit` do CB corrente antes de gravar).
- `vk submit gaps` F1024: 252 (avg 113,9 ms) → 1 (avg 10,1 ms).

## 5. Gates de correção

Gate de logits byte-idêntico (F1024, frontier dump, `dumps-A/B/C`):

| Braço | Config | SHA-256(16) |
|---|---|---|
| A | default | `0bf887aa059163a9` |
| B | `DS4_VK_COMP_ROPE_BATCH=0` | `0bf887aa059163a9` |
| C | `DS4_VK_FILL_IN_CB=0` | `0bf887aa059163a9` |

Parity/microbench no binário final (`state-gates2`, 5/5 rc=0):

| Gate | Resultado |
|---|---|
| `DS4_VK_MOE_ONLY=1 tests/test_vulkan_parity` | 96 checks, 0 falhas |
| `DS4_VK_ALLOW_FULL_PARITY=1 tests/test_vulkan_parity` | 2002 checks, 0 falhas |
| `DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 tests/test_vk_microbench` | q8k quantize diff=0; T4×T2 diff=0; sum6 1,8e-04 |
| MOE_ONLY + ambos kill switches | 96 checks, 0 falhas |
| full parity + ambos kill switches | 2002 checks, 0 falhas |

Gate extra F4096 (default/ropeoff/filloff, 3 dumps byte-compare) na fila
`queue-dumps4096.queue`/`state-dumps4096`: os três `frontier_004096.logits.json`
são byte-idênticos (`313241519980e987`) — as duas mudanças também são
bit-exatas no regime de 4096.

(Obs.: a primeira tentativa do dump F4096 falhou porque o diretório de
destino não existia; o `ds4-bench` não cria o diretório — as linhas da fila
agora fazem `mkdir -p`.)

## 6. A/B de timing

| Braço | F1024 r1/r2 | F4096 r1/r2 |
|---|---|---|
| baseline (pré-mudança) | 31,52 / 31,54 / 31,54 | 24,83 / 24,70 / 24,70 |
| default | 31,59 / 31,59 | 24,81 / 24,81 |
| RoPE off | 31,56 / 31,57 | 24,72 / 24,70 |
| fill off | 31,52 / 31,52 | 24,71 / 24,71 |

Os kill switches isolam o efeito: fill-off ≈ baseline; RoPE batch sozinho
+0,03–0,05 t/s. Nenhuma regressão; ganho dentro de ruído pequeno, mas
consistente (r1=r2 nos dois braços de controle).

## 7. Kill switches / rollback

- `DS4_VK_COMP_ROPE_BATCH=0` — volta o loop de RoPE por linha.
- `DS4_VK_FILL_IN_CB=0` — volta o submit-por-fill.
- Ambos validados na parity recortada e completa (tabela §5).

## 8. Artefatos

`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`:
- `WORKLOG.md` — diário completo (etapas 0–5).
- `README.md` — organização/porquê da fila e do guard.
- `state-ab/` — 16 runs A/B/dump/TS (`queue.log`, CSVs, `.guard*`).
- `state-gates2/` — 5 gates finais; `gates2-snapshot.txt`,
  `gates2-dmesg-pre.txt`.
- `state-dumps4096/` + `dumps4096-A/B/C` — gate extra F4096.
- `ts-F1024-profile.txt` (antes) e `state-ab/ts-new-f1024.log` (depois).

## 9. O que ficou aberto

- Campanha B (rank 5, shared expert fusion + liveness): pair roteado ainda
  grava `dst_gate`/`dst_up` de diagnóstico incondicionalmente
  (`vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp` linhas 227–228) e o scratch
  morto `routed_down [B,6,4096]` continua alocado/validado; a fusão
  gate/up/SwiGLU do shared no prefill ainda usa 2 matmuls + SwiGLU. O
  kernel fundido Q8_0 existe (`vk_shared_gate_up_swiglu.comp`,
  usado no decode) e a variante mid-only (`ds4_gpu_shared_mid_swiglu_q8_0_tensor`)
  é o candidato natural para o prefill.
- Campanha C (rank 4, HC FP16×FP16 tiling) e D (rank 2, MoE grouped
  reuse — exige medir o histograma de rotas antes de projetar).
- O ganho de CPU/submissão desta campanha tende a aparecer mais em runs de
  múltiplos chunks/prefix capture; não foi medido neste recorte
  (1 chunk fresco por design do prompt).
