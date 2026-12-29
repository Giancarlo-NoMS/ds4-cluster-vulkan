# AUDIT F6 — Perfil por token (pendência §7.1 da AUDIT pai) e fechamento estrutural do N5

> **Status:** pendência §7.1 (**perfil por token**) FECHADA por medição.
> A análise estrutural mostra por que o alvo 1.5× NÃO mora no maquinário de
> gates (o audit N5 supunha), e sim no **balanço líder×worker do lockstep**
> (split de experts, Phase 6.2). Sem linhas de código alteradas — decisão
> por evidência, como o projeto manda.

---

## 1. Perfil por token (DS4_METAL_GRAPH_TOKEN_PROFILE=1, solo, 100 tokens, seed 42)

| componente | tempo/token | % | veredito |
|---|---|---|---|
| **encode** | ~0.95 ms | 0.7% | ruído (replay perde ~1.2%, §7.11 — confirmado) |
| **execute** | ~128 ms | **97.7%** | o teto — GPU memory-bound (leitura dos pesos) |
| **read** | ~1.9 ms | 1.4% | ruído |
| total | ~130 ms | | 7.7 t/s solo (run; 8.78 no doc) |

→ O teto é **GPU**, não encode/read/transporte. Nenhuma otimização de CPU
(encode, grafo, readback) move o número.

## 2. Orçamento por token no PAR (trace F5, gates 0-7, 602 gates/token)

| lado | sum_arrival (GPU) | sum_exchange (wire+skew) |
|---|---|---|
| líder (760M, 60% experts) | **~91 ms** (avg 1.05 ms/gate) | **~3 ms** |
| worker (780M, 40% experts) | **~83 ms** (avg 0.97 ms/gate) | **~12-14 ms** |

Token ~88 ms (11.33 t/s). O **exchange do worker (~12 ms) é o skew de
lockstep**: o líder é ~0.08-0.11 ms/gate mais lento (GPU 760M + lê 60% dos
experts → ~+0.34 GiB/token de leitura ≈ +4.5 ms), então o worker espera
~100 µs/gate pela cauda do líder — contabilizado como "exchange" no worker.
Sync=0 nos dois lados (F1), então não é wire.

## 3. Decisões estruturais (candidatos do N5, fechados por análise)

1. **Reduzir gates/token (86→43, fusão ATTN+FFN):** IMPOSSÍVEL —
   `FFN(y_local+y_peer) ≠ FFN(y_local)+FFN(y_peer)` (SwIGLU + roteamento
   não-linear sobre a atenção combinada); a dependência
   `A_attn→combine→A_ffn→combine` é estrita por camada.
2. **Overlap wire/GPU (esconder o exchange atrás do próximo batch):**
   IMPOSSÍVEL no lockstep — o combine k+1 depende do exchange k+1 que
   depende do batch A_{k+1} que depende do combine k. Cadeia serial pura;
   sem trabalho dependência-livre dentro de um token.
3. **Maquinário host por gate (kick+arrival+release):** já magro —
   `ds4_vk_timeline_host_wait_timeout` tem fast-path de counter-poll antes
   do `vkWaitSemaphores`; por gate são ~3 syscalls + wake de condvar (~10-30
   µs × 86 ≈ 1-2.5 ms/token). Spinning do service thread gastaria CPU
   (88 ms de ociosidade/token) por ganho < 2%.
4. **Replay/decode-graph:** descartado (§7.11: perde 1.2%).

## 4. Onde o 1.5× NÃO está (conta de bytes, fechada)

- **Split (Phase 6.2):** o share de experts é pequeno — por token, leader
  lê S/2 + f·(6/256)·E = 4.095 + 0.60·1.70 ≈ 5.12 GiB; o gap líder-worker
  em f=60/40 é ±0.34 GiB. Rebalancear para 54/46 (máx seguro no worker
  de 48 GB: f_w=0.46 → 41.6 GiB ≤ ~44) move só ~0.14 GiB ≈ 1.3 ms/token
  (~1.5%); f=50/50 (44.5 GiB) é recusado pelo fit gate. O S/2 denso,
  igual nos dois ranks, é quem domina ~4.1 GiB — o split não mexe nele.
- **Balanço leader×worker:** o gap de chegada (líder 91 × worker 83 ms) é
  metade share-diff (≈4.5 ms) e metade hardware (760M mais lento que o
  780M). O lockstep é governado pelo nó mais lento (o líder); trocar o
  líder por um nó igual (cenário pós-upgrade 96 GB) é o caminho real até
  ~1.5×, não código.

## 5. Conclusão e recomendação

F6 (serialização/maquinário/gate-count) **fechado como dead-end estrutural
por evidência**: o teto é GPU memory-bound do nó mais lento; o maquinário
host já é magro (counter-poll em `ds4_vk_timeline_host_wait_timeout`);
replay perde (§7.11); fusão de gates é impossível pela dependência
`A_attn→combine→A_ffn→combine` (FFN não-linear sobre a atenção combinada);
overlap quebra a cadeia serial. O split A/B (54/46) é opcional e vale
~1.5%; não justifica novos runs do par nesta fase. Estado: par em
**11.33 t/s (~1.4× solo)** com RDMA-F1 limpo (sync=0, 0 falhas) e tokens
8/8 == solo — entregue; o restante do 1.5× é hardware do líder.

*Nota: a execução efetiva por token do líder (~91 ms para ~5.1 GiB ≈ 56
GB/s) é menor que a do solo (~77 GB/s) — a fragmentação por gate custa
bandwidth, mas o valor exato por gate não é isolável sem um contador de
DRAM; se um dia o leader for o nó rápido, vale instrumentar (debugfs TTL
precisa de root).*
