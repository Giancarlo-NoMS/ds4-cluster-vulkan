# HANDOFF FINAL — decode C1 DeepSeek (Q2), campanha COMMON-Q2-Q4 antes do DSpark

Data: 2026-09-29 (sessão contínua).  Binário final **`ds4`=`028e002e9edbdb8a`**
(líder + worker 10.10.10.2), parity full **2348/0**, `test_vulkan_parity`=
`9edece8dea8f799a`, `test_vk_microbench`=`353b66b5c02050f0`.

Artefatos: `docs/audits/artifacts/deepseek-decode-opt-20260928/`
(`queue-c6a/c6b`, `state-c6a/c6b`, logs `tp-c6a-*-prof` e `tp-c6b-*-tok`).

## 0. Veredito

**Decode C1 Q2 ENCERRADO.**  A campanha final auditou o final do token
(objetivo 1) e o pipeline indexado (objetivo 2), refez o reprofile completo
em contexto curto e longo (objetivo 3) e **não encontrou nenhum candidato
COMMON-Q2-Q4 com teto E2E ≥ 1 ms/token**.  Nada foi promovido nesta
campanha; o único ganho promovido no dia foi a atenção indexada M=1
(§4), fechada antes desta campanha.

## 1. Custo residual por bloco (líder, por token)

Medido com `DS4_VK_TS=1` + `DS4_VK_TS_SHAPE=1` (`c6a-f1024-prof`,
`c6a-f8192-prof`) e `DS4_METAL_GRAPH_TOKEN_PROFILE=1` (`c6b`).
Números de t/s com TS_SHAPE são ~5–7% pessimistas (o agrupamento por
shape adiciona trabalho de host por dispatch); os E2E limpos são os do
ABBA sem dump.

| bloco | F1024 (ms) | F8192 (ms) | teto / estado |
|---|---:|---:|---|
| dense Q8 (q_a/q_b/kv_b/output_a/output_b + **output head**) | 27,6 | 27,6 | **roofline 101–113 GB/s**; output head 64640 rows = 2,44 ms = 113 GB/s |
| MoE pair + sum6 (IQ2_XXS/Q2_K) | 15,2 | 14,0 | 78 GB/s (85%) / 86 GB/s (93%) do **teto do padrão = 92 GB/s** (M29); fechado |
| f16 wide (HC/router/indexer q) | 6,8 | 9,7 | roofline (~120 GB/s no indexer q) |
| atenção flash+reduce (21 indexadas + 22 raw) | 4,7 | 8,5 | MH=2 promovido; indexadas 180–250 us/chamada (latency-bound) |
| shared gate/up | 3,4 | 3,4 | roofline |
| rms wide | 1,6 | 1,6 | promovido |
| indexer (score+topk_block+merge+sort+gather) | inativo | 2,28 | score 1,60 = 76 us/camada; R=8 ótimo (R=16 pior, M27) |
| resto (comp/kv/rope/hc/router) | ~1,3 | ~1,5 | |
| **kernels (soma)** | **60,6** | **73,5** | |
| gates/idle (84–86 gates/token) | ~13–15 | ~7,7 | campanha 3: teto removível ≈ 0 (timeline semaphore) |
| encode host (todos os CBs do token) | 1,7 | 1,7 | |
| **fim do token** (readback metade + exchange + sample) | **~0,12** | **~0,09** | 0,011 ms readback + 0,061 ms exchange + ~0,05 CPU |
| **wall** | 74,9 (13,36 t/s c/ TS_SHAPE; 13,7 c/ perfis) | 81,2 (12,31 c/ TS_SHAPE; 12,20–12,27 ABBA limpo) | |

## 2. Objetivo 1 — final do token (auditado e medido)

Fluxo real (DeepSeek, TP-EP com vocab-split):

1. Cada rank computa **metade do head** (`tp_logits_half`, 64640 rows;
   líder 2,44 ms a **113 GB/s = roofline**).
2. `metal_graph_eval_token_raw_swa` lê de volta **a própria metade**
   (258 KB) para `s->logits + rank*vhalf` — medido **0,011 ms**
   (`read=` do token profile).
3. Worker envia a metade por `ds4_tp_send_logits_half` (frame no control
   fd): **0,055 ms** (novo contador `ds4-tp-prof-logits`).
4. Líder recebe (`ds4_tp_recv_logits_half`): **0,061 ms** e amostra na
   CPU (`ds4_session_sample` → `sample_top_p_min_p`, temp 0 → argmax
   unrolled8 sobre 129280 floats, ~0,05 ms).
5. Total do fim do token: **~0,12 ms/token** (F1024) / ~0,09 (F8192).

O caminho greedy argmax-only do Qwen já existe
(`ds4_tp_send_argmax_half` + `ds4_tp_argmax_merge_half`); aplicá-lo ao
DeepSeek economizaria ~0,06 ms (2×258 KB de tráfego host e 258 KB de
TCP).  **Rejeitado: teto < 1 ms** e tocaria na semântica de sampling.

Instrumentação nova (inerte sem `DS4_TP_PROFILE=1`): acumulador
`ds4-tp-prof-logits n=… total_ms=… avg_ms=… max_ms=…` — a troca
de logits não era medida em lugar nenhum antes.

## 3. Objetivo 2 — pipeline indexado (auditado, nada implementado)

Números por token (F8192 / F32K): score_rows 1,60/4,76; topk_block
0,13/…; topk_merge 0,07/0,42; sort asc 0,15/…; gather_rows 0,33/0,34;
flash indexada 5,23/8,19 (21 chamadas de 249/190 us, n_keys=640).

- **R sweep (M27, re-medido hoje)**: R=16 é **pior** em todos os
  tamanhos (8192: 335 vs 246 us do R=8; 16384: 629 vs 464; 512: 59 vs
  41).  O R adaptativo atual (4 até 4096, 8 acima) é ótimo — sem
  candidato.
- **Partial/local top-k**: muda o conjunto candidato ⇒ semântica (o
  próprio código documenta a sensibilidade) — rejeitado.
- **Attention lendo direto pelos IDs** (sem gather/scratch): o gather
  custa 0,33 ms e a indireção nova custaria ~0,1–0,2 ⇒ teto < 0,2 ms —
  rejeitado.
- **Fusão sort→topk** (0,15 ms) e fusões do topk_block/merge (0,2 ms):
  abaixo do limiar — rejeitados.
- Dtype do index cache (f16/int8) reduziria tráfego mas altera as
  pontuações ⇒ seleção — rejeitado sem evidência nova.

## 4. Ganhos promovidos hoje (fora desta campanha)

- **`DS4_VK_ATTN_IDX_M1` default ON** (atenção indexada M=1: gather
  bit-exato + `flash_attn_split_mh`): F8192 **+33,8%** (9,11/9,18 →
  12,20/12,27 t/s) e F32K **+21,8%** (9,66/9,68 → 11,76/11,77);
  gates do P0-2/P0-1 e todo o resto intactos.  Kill switch `=0`.
  Detalhes em `HANDOFF-2026-09-28-deepseek-decode-optimization.md` §5.3.
- Nada mais foi promovido; o MoE M=1 foi medido e fechado (§5.5 do mesmo
  handoff).

## 5. O que foi tentado/rejeitado com evidência (índice)

| tentativa | resultado | evidência |
|---|---|---|
| kernel MoE M=1 Q8_K dedicado (dp4a, sem tile) | bit-exato, porém neutro 0,94–1,09× | M28/`vk_moe_pair_swiglu_ot3_q8k_m1.comp` |
| MoE AB (uvec4) em M=1 | pior (0,94×/0,82×) | M28 |
| teto do MoE = roofline contígua 109 GB/s | falso; teto do padrão = 92 GB/s | M29 `vk_mb_moe_read.comp` |
| indexer R=16 | pior (335 vs 246 us @8192) | M27 |
| atenção indexada split=1 | 944 vs 180 us/chamada | override interno `DS4_VK_ATTN_IDX_M1_SPLITS` |
| argmax-only no final do token | ~0,06 ms de ganho | `ds4-tp-prof-logits` |
| reorganização de CB/gates | teto removível ≈ 0 | campanha 3 (gate audit T0..T20) |

## 6. Retomar SOMENTE no Q4 / 96+96 (lista explícita)

1. **MoE M=1 no formato Q4_K×Q8_K** — o custo de decode por peso muda com
   4 bits e o argumento de amortização de tile muda; exige kernels novos
   (o protótipo Q8_K M=1 de hoje não ajuda no IQ2 e fica só no
   microbench).
2. **Dense Q8 → Q4_K** (M=1 e prefill) + eventual coopmat no Q4_K
   (roofline do dense Q8 já está cheia em 112 GB/s; só o formato novo
   pode subir).
3. **Indexer com cache comprimido** (f16/int8) — só com re-qualificação
   semântica da seleção (corpus de top-k + frontier).
4. **MoE rowlists/dedup em M=1** — hoje inútil (1 token); reavaliar com
   batching contínuo / 96+96.
5. **Vocab-split argmax-only** — só se o pool de compute mudar; hoje
   0,06 ms.
6. **Placement/balanceamento 96+96 e protocolo device-visible/doorbell**
   — explicitamente fora do escopo atual.

Não retomar sem evidência nova: dense Q8 (roofline), MoE IQ2 M=1 (85–93%
do teto do padrão), atenção MH (promovida), gates TP (teto 0), indexer
R (ótimo), RMS/F16 wide (promovidos).

## 7. Estado operacional

- `ds4`=`028e002e9edbdb8a` nos dois ranks (o diff em relação ao
  `026e75a38ddd0fa8` da promoção 5b é **só** a instrumentação
  `ds4-tp-prof-logits`, inerte sem `DS4_TP_PROFILE=1`).
- Parity full 2348/0 com o binário instrumentado; `idx_m1/produção`
  segue `novo-vs-denso=3,65e-07`, gather bit-exato.
- Filas: `queue-c6a.queue` (reprofile), `queue-c6b.queue` (final do
  token); estados em `state-c6a/`, `state-c6b/`.
- Nada commitado (regra do repositório).
