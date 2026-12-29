# HANDOFF — DeepSeek V4 prefill: Campanha B (shared fusion + liveness)

Data: 2026-09-22 (-03). Prompt de origem:
`docs/handoffs/PROMPT-2026-09-22-deepseek-prefill-next-phase.md` (§5, rank 5).
Escopo: single-node Vulkan. Artefatos:
`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`WORKLOG.md`, `state-b/`, `state-c/`, dumps B).

## 1. Resultado

A **fusão gate/up/SwiGLU do shared no prefill foi implementada, medida e
rejeitada**. O kernel fundido despacha uma linha de saída por workgroup e por
token (grid `(out_dim, n_tok)`), então relê a matriz Q8_0 inteira a cada token
do chunk. No regime de prefill (B=1024) isso custa caro: o par token-tiled
existente amortiza o peso em 16 tokens. O default voltou ao par de matmuls +
SwiGLU; a fusão ficou como opt-in de diagnóstico
(`DS4_METAL_ENABLE_SHARED_PREFILL_FUSION=1`).

Dois ganhos de *liveness* da mesma campanha ficaram no default (neutros em
tempo, removem trabalho/memória mortos):

1. **Stores de diagnóstico gate/up do par roteado** só acontecem quando algum
   dump os pede (`ds4_gpu_moe_set_pair_gate_up_store`; campo `ne00_tok` do
   kernel `vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp`). Com o consumidor sum6
   fundido nada lê gate/up — eram 96 KiB/token/camada gravados à toa.
2. **Scratch `routed_down` [B,6,4096]** não é mais alocado no Vulkan
   single-node (`ds4_gpu_routed_moe_down_scratch_needed()`; o sum6 fundido lê
   os pesos down direto do mapa). Metal/CUDA e o caminho TP-EP continuam
   alocando (o staging TP usa o buffer).

## 2. A/B que decidiu (F1024, prefill fresco 1 chunk, t/s)

| Braço (binário de 15:04) | r1 | r2 |
|---|---|---|
| default (fusão ligada) | 26,83 | 26,85 |
| `DS4_METAL_DISABLE_SHARED_GATE_UP_SWIGLU_FUSION=1` | **31,58** | **31,53** |

Baseline da campanha A no mesmo recorte: 31,52-31,59 t/s. Ou seja: o par
token-tiled com os stores condicionados/scratch removido reproduz o baseline
(a liveness é neutra, como esperado); a fusão custa **-15%**. O audit já
tinha fechado a fusão como nula no protótipo Q8K (pressão de VGPR: 6x16 =
15,96 ms vs 3x16 = 13,31 ms); esta medição confirma no E2E do Q8_0.

F4096 de timing ficou adiado para `queue-b-headless.queue` (exige Xorg
parado; ver §6). Os dumps F4096 default vs nofuse são byte-idênticos, então a
rejeição não depende do F4096.

## 3. Gate de correção (byte-idêntico + parity)

Dumps de fronteira com o binário da fusão (default vs kill switch):

| Arquivo | SHA-256(16) |
|---|---|
| `b-dumps-A/frontier_001024.logits.json` (default) | `0bf887aa059163a9` |
| `b-dumps-B/frontier_001024.logits.json` (nofuse) | `0bf887aa059163a9` |
| `b-dumps4096-A/frontier_004096.logits.json` (default) | `313241519980e987` |
| `b-dumps4096-B/frontier_004096.logits.json` (nofuse) | `313241519980e987` |

O hash F1024 coincide com os três braços da campanha A — a fusão é bit-exata,
só não compensa. Parity no binário novo (default já sem fusão), pela fila C:
`c-full` 2002/0, `c-full-off` 2002/0, `c-moe` 96/0; M14 (`c-mb14`) na mesma
fila.

## 4. Mudanças no código

- `ds4.c` (`DS4_METAL_ENCODE_PREFILL_SHARED_EXPERT`): o ramo fundido exige
  `getenv("DS4_METAL_ENABLE_SHARED_PREFILL_FUSION")`; o default é o par
  `metal_graph_matmul_q8_0_named_tensor` + `ds4_gpu_swiglu_tensor`. O kill
  switch legado continua valendo.
- `ds4.c` prefill MoE: `ds4_gpu_moe_set_pair_gate_up_store()` ligado somente
  se `metal_graph_debug_wants("ffn_moe_gate_clamped" / "ffn_moe_up_clamped")`.
- `ds4_vulkan.c`: flag global do store + kernel `pta_q.ne00_tok`;
  `ds4_gpu_routed_moe_down_scratch_needed()` (Vulkan = TP-EP only).
- `vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp`: stores de gate/up
  condicionados ao campo do PC.
- Stubs fixos em `ds4_metal.m`/`ds4_cuda.cu` (sempre true, preservam o
  comportamento).

## 5. Estado a confiar (SHA-256 16) — binário novo (pós-C)

| Arquivo | Hash |
|---|---|
| `ds4` | `f1d28bd41620a83a` |
| `ds4-bench` | `0c7cd44c8af1775c` |
| `ds4.c` | `66fdfea9b8ad642a` |
| `ds4_vulkan.c` | `c307396c957280f2` |
| `tests/test_vulkan_parity` | `70ce110b601adc38` |
| `tests/test_vk_microbench` | `e9c0cac346d1f659` |

(Os dois últimos incluem a campanha C, construída em seguida; a fusão
rejeitada é a mudança funcional de B.)

## 6. Segurança operacional (por que F4096 foi adiado)

Runs ctx 4096 pico ~83,2-83,8 GiB de GTT (total 88) / MemAvailable mínimo
3,8-4,4 GiB e derrubam o Xorg (`Not enough memory for command submission` →
SIGABRT → sessão de login + pi). O `vk-queue.sh` agora:

- com Xorg vivo usa guard 82 GiB/5000 MiB e **pula** labels com
  `--ctx-max`/`--ctx-start` > 2048;
- sem Xorg libera 85 GiB/3000 MiB (headless).

F4096 só nos `queue-*-headless.queue`, com o X parado e o pi em tmux
(`scripts/pi-safe.sh`).

## 7. O que ficou aberto

- Timing F4096 de B (headless) — não bloqueia a decisão.
- Campanha C (HC FP16 token-tiled) na fila `queue-c.queue`; campanha D
  (histograma de rotas) na mesma fila (`c-route-hist-f1024`).
- A fusão continua disponível como opt-in; se um dia houver um kernel fundido
  **token-tiled**, a comparação justa é contra o par 3x16/4x8 atual.
