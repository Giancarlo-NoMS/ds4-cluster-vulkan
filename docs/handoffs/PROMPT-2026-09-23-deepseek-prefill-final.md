# PROMPT — DeepSeek V4 prefill: sessão final (2026-09-23)

Prompt self-contained para uma **sessão nova** (a de 2026-09-22 está cheia).
Objetivo: fechar os itens que sobraram (bisseção TP-F4096, dequant no load,
WMMA na atenção, F8192), testar, documentar e apresentar um resumo final.
Leia de cima a baixo antes de tocar em qualquer coisa.

## 0. Primeiro passo (obrigatório)

1. **tmux**: a sessão DEVE rodar dentro de `scripts/pi-safe.sh` (tmux).
   Confirme com `env | grep TMUX`; se estiver vazio, saia e rode
   `scripts/pi-safe.sh -c`. Sem isso, uma queda do Xorg leva o pi junto.
2. `scripts/pi-resume.sh` — estado vivo (filas, runs, GTT/mem, Xorg, git).
3. Ler `docs/handoffs/RESUME.md`, a seção de 2026-09-22 de `docs/AGENT.md`,
   e este prompt.
4. Ler os handoffs relevantes (todos em `docs/handoffs/`):
   - `HANDOFF-2026-09-22-deepseek-prefill-longctx.md` (F4096/long-context +
     campanha J + J2 + split-K rejeitado);
   - `HANDOFF-2026-09-22-deepseek-prefill-coopmat-dense.md` (rank 13:
     coopmat + output_a + incidente do retire + TP gateado);
   - `HANDOFF-2026-09-21-deepseek-tp-q8k-qualification.md` (o par TP-EP, §7
     reprodução e §8 o hang do worker);
   - `HANDOFF-2026-09-22-deepseek-prefill-moe-down-tile.md`,
     `...-moe-pair-t8.md`, `...-attn-tiled-pruned.md`, `...-down-wideloads.md`
     (campanhas E/F/G/rank-12).

## 1. Estado a confiar (reconfirmar por hash antes de começar)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `6915d7c7ee16e52b` |
| `ds4-bench` | `0b4370c7fbb2abd2` |
| `ds4.c` | `c3cf42a9d32c6268` |
| `ds4_vulkan.c` | `73d223c49ca81bd9` |
| `tests/test_vulkan_parity` | `ee4ba8d0443846af` |
| `tests/test_vk_microbench` | `acade88bb3bbac3b` |

Reconstrua com `make -j16 vulkan-incremental` (namespace
`build/vulkan/obj`) e `make -j16 tests/test_vulkan_parity
tests/test_vk_microbench`.  Sincronize o worker:
`scp ds4 root@10.10.10.2:/root/ds4-cluster/ds4` (verifique o hash nos dois
lados; o worker é `root@10.10.10.2`, o líder é `10.10.10.1`).

### Números de referência (single-node, F1024, prefill fresco 1 chunk)

| Config | t/s |
|---|---|
| baseline da manhã (antes das campanhas) | 31,5 |
| default atual (coopmat + output_a + atenção auto) | **44,6–45,1** |
| F4096, `--prefill-chunk 1024` (pico 80,95 GiB) | 31,89 |
| F4096, `--prefill-chunk 2048` (pico 81,72 GiB) | 36,40–36,71 |
| F4096 single-chunk (pico 84,17 GiB; X pode cair) | 26,61 |
| TP-EP 65/35 F1024 Q8K | **55,35** (qualificação original: 47,21) |

Ganho acumulado do dia 2026-09-22: **31,5 → 44,7 t/s (+42%)** no F1024;
TP-EP 47,21 → 55,35 (+17%).

## 2. O que já foi feito (NÃO REFAZER)

- **A** compressor batching+submission; **B** shared fusion (rejeitada) +
  liveness; **C** HC FP16 token-tiled; **D** histograma de rotas;
  **E** down Q8_K agrupado; **F** par TILE_M=8; **G** atenção tiled com
  poda exata (default para `top_k==0`); **rank 12** wider loads no down;
  **rank 13** dense Q8 via coopmat f16 (+ output_a agrupado); **J** seletor
  de atenção por caso (denso no topk); **long-context** chunk 1024/2048.
- **Rejeitados por medição (não reabrir sem dado novo)**: fusão shared
  (B, −15%), softmax O-rescale (J2, +1% e drift no tiled), split-K
  (42,81 vs 45,13 t/s + scratch de 538 MB estourando GTT).
- Kill switches atuais: `DS4_VK_COMP_ROPE_BATCH`, `DS4_VK_FILL_IN_CB`,
  `DS4_METAL_ENABLE_SHARED_PREFILL_FUSION` (opt-in), `DS4_VK_F16_FOLD_TOKTILE`,
  `DS4_VK_MOE_Q8K_DOWN_TILE`, `DS4_VK_MOE_PAIR_T8`, `DS4_VK_ATTN_PREFILL_TILED`
  (`=1` força tiled, `=0` força denso, ausente = auto), `DS4_VK_Q8_COOPMAT`
  (default por família DeepSeek; `=0` mata), `DS4_VK_MOE_Q8K` (`=0` FP32).

## 3. Segurança (as quedas de sessão de 2026-09-22)

- Causa raiz: runs DeepSeek single-node planejam ~81 GiB (ctx≤2048) ou
  ~83,7 GiB (ctx 4096) de GTT num total de 88 GiB; com Xorg vivo e pico
  > ~82 GiB o amdgpu falha o CS do Xorg → SIGABRT → a sessão de login cai.
  F1024 (80,95 GiB) é seguro; F4096 single-chunk (83,2–84,2) derruba o X.
- **Runs de modelo só via `scripts/vk-queue.sh --detach`** (fila `setsid`,
  estado por label, retomável). Nunca comando longo dentro de um tool call.
- Modo desktop (Xorg vivo): guard 82 GiB/5000 MiB; a fila **pula**
  `--ctx-max > 2048` salvo `VK_QUEUE_ALLOW_DESKTOP_BIGCTX=1`.  Sem Xorg:
  85 GiB/3000 MiB.
- Runs de long-context (chunk 2048/4096) oscilam perto do piso: use
  `MEM_FLOOR_MIB=3300` (e `GTT_LIMIT_GIB=85` para o single-chunk) para não
  serem mortos pelo guard; o X pode cair no single-chunk — o pi sobrevive
  no tmux (`tmux attach -t pi`).
- **Um run por vez**; espere o GTT drenar (`< 8 GiB`) antes do próximo.
- **Scratch que cresce no meio do stream**: use `ds4_vk_retire_tensor` no
  free (o free imediato de um BO referenciado por dispatches pendentes
  causou GPUVM fault/ring reset no output_a coopmat).
- **Par TP-EP**: F1024 é estável (55,35); **F4096 trava o worker** (ring
  reset) com o binário atual — não rodar F4096 no par sem bisseção (§4.1).
  O worker é a máquina frágil (ver handoff TP §8).
- Atualize `docs/handoffs/RESUME.md` a cada etapa concluída.

## 4. Trabalho restante (em ordem de prioridade)

### 4.1 TP-EP F4096: bisseção do hang (rank 9 residual) — PRIORIDADE 1

**Problema**: o par 65/35 F1024 Q8K roda a 55,35 t/s, mas F4096 (chunk
default e `--prefill-chunk 2048`) trava com ring reset no worker.  A
qualificação de 2026-09-21 (binário antigo) rodava F4096 no par a
40,25 t/s.  Suspeitos: kernels novos de 2026-09-22 em B=4096 no shard —
atenção tiled (G), down tile (E), par T8 (F).  O coopmat já está gateado
fora do TP (`!ds4_vk_tp_world_is_two()`).

**Método**: use o harness `/tmp/tp-run.sh` (se não existir, recrie-o pelo
§7 do handoff TP; ele recebe `TP_ENV` e `TP_EXTRA`, aplicados aos DOIS
lados).  Rode F4096 no par com um suspeito desligado por vez e cheque o
dmesg do worker após cada run (`ring reset`/`Faulty UTCL2`):

```sh
# baseline que trava (não repetir): F4096 default
TP_EXTRA="--prefill-chunk 2048" /tmp/tp-run.sh tp-bisect-base 65 1 4096 timing
# suspeitos (um por run):
TP_ENV="DS4_VK_ATTN_PREFILL_TILED=0" TP_EXTRA="--prefill-chunk 2048" \
  /tmp/tp-run.sh tp-bisect-attn 65 1 4096 timing
TP_ENV="DS4_VK_MOE_PAIR_T8=0" TP_EXTRA="--prefill-chunk 2048" \
  /tmp/tp-run.sh tp-bisect-pair 65 1 4096 timing
TP_ENV="DS4_VK_MOE_Q8K_DOWN_TILE=0" TP_EXTRA="--prefill-chunk 2048" \
  /tmp/tp-run.sh tp-bisect-down 65 1 4096 timing
```

- Se um config completar, aquele kernel é o gatilho: conserte ou gateie-o
  no TP (como o coopmat) e documente.
- Se nenhum isolado explicar, teste combinações; se nada estabilizar,
  documente como limitação do worker e mantenha o gate atual.
- Gate obrigatório: F1024 no par continua ~55,35 t/s.
- Cheque o dmesg dos dois lados e o GTT (líder ~59 GiB, worker ~38,7 GiB
  no F4096; ambos seguros com Xorg).

### 4.2 Dequant no load (rank 13 residual)

O caminho coopmat dequantiza os pesos Q8→f16 **por chamada**
(`vk_q8_0_to_f16`: 122 ms/chunk, ~0,4% E2E).  Pré-dequantizar uma vez no
init elimina isso.  Plumbing: registrar os tensores dense Q8 no backend
(mapa `model_map+offset` → buffer f16 persistente) e o coopmat usar o
buffer persistente quando existir.  **Meça primeiro** se vale (122 ms de
~24 s); se o plumbing for grande, documente como adiado com o número.

### 4.3 Atenção WMMA (último candidato de otimização)

A atenção é 43–55% do wall em contexto longo e o kernel é
memory/latency-bound (J2/split-K provaram que não é issue-bound).  Projete
um variante coopmat f16 para o QK^T (o coopmat f16 deu 3,3× no GEMM dense)
mantendo o softmax online e as máscaras; **microbench primeiro** numa shape
real (ex.: n_q=2048, 64 heads, 512-dim, ~640 chaves) antes de integrar.
Se integrar: kill switch + gate de tolerância (a ordem da redução muda) +
dumps/argmax/trajetória.  UNCERTAIN — se o microbench não mostrar ganho
claro, documente e pare.

### 4.4 F8192 long-context

Medir F8192 com `--prefill-chunk 1024` e `2048` (desktop, `MEM_FLOOR_MIB=3300`;
o KV cresce com o ctx e o pico pode passar de 82 GiB — se passar, adie
para headless com o X parado).  Reporte t/s e pico de GTT.

### 4.5 Validação final + resumo

- Gates no binário final: `DS4_VK_ALLOW_FULL_PARITY=1
  tests/test_vulkan_parity` (2002/0), `DS4_VK_MOE_ONLY=1` (96/0),
  `DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 tests/test_vk_microbench`.
- Dumps F1024/F4096: byte-idênticos para mudanças declaradas bit-exatas;
  para mudanças de contrato, meça max_abs/média + argmax + top8 e a
  trajetória greedy de 16 tokens (`./ds4 -p ... -n 16 --temp 0
  --dump-logprobs`).
- Atualize `RESUME.md`, `AGENT.md`, `WORKLOG.md` e escreva os handoffs das
  campanhas novas (formato dos existentes, com hashes e números).
- **Resumo final para o usuário**: o que foi feito, tabela de números
  (F1024/F4096/TP), hashes, gates e o que ficou aberto.  Sem commit sem o
  usuário pedir.

## 5. Metodologia obrigatória

1. **Medir primeiro** (baseline/perfil TS do build atual antes de escolher).
2. **Uma mudança por vez**, com A/B real (2–3 reps) e variância.
3. **Kill switch** para toda promoção; bit-exato ou tolerância documentada.
4. Microbench só como gate de kernel, nunca como autoridade de ganho.
5. Artefatos em `docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
   (CSV, logs, `.guard.postrun`, dumps).
6. Nada de loop longo dentro de tool call: `--detach` + poll com `--status`.

## 6. Cheat sheet

```sh
# fila destacada
A=docs/handoffs/artifacts/deepseek-prefill-compressor-20260922
scripts/vk-queue.sh --detach --state "$A/state-x" --log "$A/state-x/queue.log" "$A/queue-x.queue"
scripts/vk-queue.sh --status --state "$A/state-x" "$A/queue-x.queue"
# long-context (desktop, piso relaxado)
MEM_FLOOR_MIB=3300 VK_QUEUE_ALLOW_DESKTOP_BIGCTX=1 scripts/vk-queue.sh --detach ...
# perfil TS
python3 scripts/vk-ts-summary.py "$A/state-x/run.log" | head -12
# par TP-EP (worker primeiro, líder depois)
/tmp/tp-run.sh LABEL SPLIT Q8K NTOK MODE [CTX]   # TP_ENV=... TP_EXTRA=...
# estado vivo / retomada
scripts/pi-resume.sh
# dumps: comparar max_abs/argmax/top8 com python3 (ver handoffs anteriores)
```
