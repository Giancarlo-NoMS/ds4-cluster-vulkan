# Fix do MoE Q4_K×Q8_K agrupado (DeepSeek final) e promoção a default

Data: 2026-10-06 (sessão noturna).  Executa o
[PROMPT-2026-10-06-q4k-grouped-fix.md](PROMPT-2026-10-06-q4k-grouped-fix.md)
(§9/D02 do [AUDIT-2026-10-06-modelos-finais-tp-ep.md](../audits/AUDIT-2026-10-06-modelos-finais-tp-ep.md)).
Diretrizes respeitadas: split fixo 50/50, Xorg ativo, ctx ≤ 2048, fila
destacada, admissão real (sem `DS4_VK_SKIP_MEM_GATE`), um run por vez.

Binário final: **`ds4`=`d12e732bf485380c`** (líder e worker sincronizados,
backup do anterior no worker em `/root/ds4-cluster/ds4.pre-q4kgrp`).
`vk_moe_pair_swiglu_q4k_q8k_t4.comp`=`c8a779a8c054ac8c`,
`vk_moe_down_tile_q4k_q8k.comp`=`2d9abcb936ed5c97`,
`ds4_vulkan.c`=`1f73ab4af059ad54`,
`test_vulkan_parity`=`7610d7ec41dd376d`.  Nada commitado.

## 1. Causa raiz (a hipótese de miscompile do RADV era falsa)

O paridade NT≥2 falhava com `got=0` em boa parte do mid: o gate/up vinha
fortemente negativo e `silu(g)` estourava `exp()` para zero.  A
investigação desta sessão refez a atribuição:

- **Probe de leitura crua no shader** (escrito em `dst_gate`/`dst_up` para
  o tile 0): os bytes de peso lidos (`+16`, `+20`, `+24`, `+28` de linhas e
  blocos distintos), o `d/dmin`, o `xd` e o word de `bsums` bateram byte a
  byte com o modelo e com o quantizador CPU.  As leituras **sempre
  estiveram certas**; a evidência de "lê 0 em offsets >0" da sessão
  anterior era artefato do probe instrumentado, não do kernel.
- **Dump NIR/ACO do pipeline real** (`DS4_VK_CAPTURE_INTERNAL_REPS=1`):
  a extração de nibbles (`q4_word`), o `sdot_4x8_iadd` e o `p_reduce`
  por cluster 8 estavam corretos — nenhuma miscompilação.
- **A causa era estrutural no shader**: `isg`/`isu` (pair) e `isum`
  (down) eram **um escalar único** acumulado no laço interno sobre
  `t = 0..TILE_M-1` (`isg += dot(...) * sc` para cada token) e depois
  **reutilizado para cada token** no writeback
  (`bg = subgroupClusteredAdd(isg, 8)` dentro do laço `t`).  Com `m=1`
  o resultado é correto (por isso o defeito só aparecia em NT≥2, e um
  gate de NT=1 não pega); com `m≥2` **todo token do tile recebia a soma
  dos 4 tokens**, o que explica os valores ~negtivos e o `mid=0` por
  underflow do `silu`.
- Os shaders de referência validados usam acumuladores **por entrada**:
  `accg[TILE_M]`/`accu[TILE_M]` no pair IQ2 e `acc[TILE_M][4]` no down
  Q2_K.  O shader Q4_K foi escrito com escalar compartilhado.

Fix (mínimo): `int isg[TILE_M]; int isu[TILE_M];` e
`int isum[TILE_M];` inicializados a 0, acumulando por `t`, e o
`subgroupClusteredAdd` usa `isg[t]`/`isu[t]`/`isum[t]`.  Nada mais foi
alterado (push constant, lane mapping, loads, `dotPacked4x8`, stores e
loops idênticos).

## 2. Gates de operador (líder 780M)

| Gate | Resultado |
|---|---|
| `DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1` (NT=2 default) | **43 checks, 0 falhas** |
| idem `DS4_VK_Q4K_Q8K_TOKENS={4,8,16}` | **43/0** nos três |
| idem NT=1 | 43 checks, 2 falhas — o dispatcher exige `n_tokens>=2`, o teste compara o F32 (contrato de ativação diferente).  NT=1 não usa o agrupado por design |
| `DS4_VK_MOE_Q4K_ONLY=1` (F32, sem grouped) | 37/0 |
| `DS4_VK_MOE_ONLY=1` (IQ2 + Q4_K one/batch/TP + Q8_K) | 126/0 |
| `DS4_VK_MOE_Q8K_ONLY=1` | 31/0 |
| `DS4_VK_QWEN_Q4_Q8_ONLY=1` | 10/0 |

Bench de 256 tokens do `test_moe_q4k` (mesmo shape): **71,8 ms** no
caminho agrupado vs **1094,7 ms** no par F32 (0,28 vs 4,28 ms/token/camada
no 780M; **15,3×**), batendo a referência de 73 ms do audit (§9/D02) agora
com paridade limpa.

## 3. E2E no par 50/50 (worker 8500G temporário, Xorg ativo, admissão real)

Harness: `scripts/tp-final-run.sh` via `scripts/vk-queue.sh --detach`
(`DS4_SKIP_MEM_GATE=0`, `PREFILL_CHUNK=512`, `GTT_BEFORE=1`).
Artefatos: `docs/audits/artifacts/final-models-tp-ep-20261006/runs/`.

| Run | prompt | gen | prefill | gen | veredito | stdout md5 |
|---|---|---|---|---|---|---|
| `ds4k-grp-smoke-1` | smoke-france | 16 | 7,41 t/s | 1,61 | **OK** | `cd343197d93e5fc407d1d878885363c9` |
| `ds4k-grp-smoke-2` | smoke-france | 16 | 8,12 t/s | 1,61 | **OK** | idem (2/2) |
| `ds4k-grp-long-1` | promessi 1016 tok | 8 | **28,85 t/s** | 1,82 | **OK** | `dfb003cda9a0ac7447b77bb5dd41242e` |
| `ds4k-grp-long-2` | promessi 1016 tok | 8 | **28,89 t/s** | 1,82 | **OK** | idem (2/2) |
| `ds4k-default-smoke` (sem env) | smoke-france | 16 | 8,05 t/s | 1,61 | **OK** | `cd343197…` |
| `ds4k-default-long` (sem env) | promessi 1016 tok | 8 | 28,72 t/s | 1,82 | **OK** | `dfb003cd…` |

- Todos: `leader_exit=0`, `worker_exit=0`, **zero ring resets** nos dois
  ranks, `MoE Q4_K grouped Q8_K path active` no líder **e** no worker,
  `n_tok=5` (smoke) e `n_tok=512` (chunk do longo), 1016 tokens
  processados (`processing 1016 input tokens: 100.0%` em 2 chunks).
- Saída coerente: smoke "` Paris. The capital of Italy is Rome. The
  capital of Spain is Madrid.`"; longo `'opera, e\npensar`.
- Memória (guard): GTT pico **86,34 GB = 80,4 GiB**, `MemAvailable` mínimo
  **7,7 GiB** — dentro do guard desktop 82 GiB/5000 MiB e da admissão real
  (piso medido) com Xorg vivo.
- Contexto: com o F32 simples o mesmo prompt longo **não completava** no
  worker 8500G (`ring gfx_0.0.0 timeout` no watchdog de 60 s; handoff
  anterior §5 item 2) e o smoke curto ficava em 1,77 t/s.  O agrupado
  entrega **~4,2× no smoke** (7,4-8,1 vs 1,77) e **16× no prefill longo**
  (28,9 vs 1,77), com o IQ2 de controle a 22,4 t/s.
- Determinismo: stdout md5 idêntico 2/2 por prompt; o md5 do smoke é o
  mesmo do caminho F32 (`cd343197…`), ou seja não houve mudança de argmax
  no curto; o longo só existe com o agrupado.

## 4. Promoção

O agrupado passa a ser **default** para o MoE Q4_K roteado
(`ds4_vk_routed_moe_impl`): `DS4_VK_MOE_Q4K_GROUPED` só desliga com `=0`
(F32 simples como fallback); para `n_tokens<2` o F32 é usado (decode).
Re-confirmado sem env (`ds4k-default-*`).  A seção opt-in do teste
continua exigindo `DS4_VK_MOE_Q4K_GROUPED=1` explicitamente.

## 5. Comandos úteis

```sh
# gate agrupado (NT=2 e NT=16)
DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1 tests/test_vulkan_parity
DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1 DS4_VK_Q4K_Q8K_TOKENS=16 tests/test_vulkan_parity

# E2E no par (fila destacada; Xorg ativo)
VK_QUEUE_ALLOW_DESKTOP=1 scripts/vk-queue.sh --detach \
  --state docs/audits/artifacts/final-models-tp-ep-20261006/state-ds4k-grp \
  docs/audits/artifacts/final-models-tp-ep-20261006/queue-ds4k-grouped-fix.queue
scripts/vk-queue.sh --status --state .../state-ds4k-grp .../queue-ds4k-grouped-fix.queue
```

## 6. Aberto / próximo

- **NT=1**: decode usa o par F32 simples (contrato validado); nenhuma
  mudança necessária.
- **Desempenho no 8700G/780M**: o agrupado no leader 780M mede 0,28
  ms/token/camada; com o 8700G no worker os smokes de ~12,9 t/s de
  geração voltam a ser comparáveis (o 8500G de 4 CU é ~2× mais lento e a
  geração fica ~1,8 t/s).
- **Suíte full parity**: o GPUVM fault pré-existente fora dos gates
  isolados (handoff anterior §5 item 6) continua; os gates isolados
  passam.
- **DSpark/MTP e corpus/benchmark formais**: inalterados (condicionais /
  pendentes).
- Worker 8500G temporário congelou duas vezes sob carga sustentada na
  sessão anterior; nesta sessão os 6 runs E2E passaram sem
  travamento/reboot (carga mais curta com o agrupado).
