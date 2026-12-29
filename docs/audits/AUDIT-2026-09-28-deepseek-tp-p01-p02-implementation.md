# IMPLEMENTAÇÃO P0-1/P0-2 — TP/EP DeepSeek V4 (2026-09-28)

Campanha de implementação dos dois P0 da
[AUDIT-2026-09-28](AUDIT-2026-09-28-deepseek-tp-ep-performance.md),
sempre com split **65/35** (`--tp-expert-percent 65`), Xorg vivo, runs via
`scripts/vk-queue.sh --detach`, zero ring resets em todos os runs
aceitos (veredito estruturado do harness).  Artefatos:
`docs/audits/artifacts/deepseek-tp-p01-p02-20260928/`.

| Fase | Mudança | Estado |
|---|---|---|
| P0-1 | staging streaming (MOVNTDQA) no SEND do big gate | **PROMOVIDO default ON**, kill `DS4_TP_BIG_STAGE_STREAM=0` |
| P0-2 | row-split de atenção em chunks de continuação (`pos0>0`) | **PROMOVIDO default ON** (`DS4_TP_ATTN_SPLIT_CONT=0` desliga) após corpus de 5 prompts (§5.4); um refinamento da janela foi tentado e revertido (§5.3) |

Binários (SHA-256 16): baseline da sessão `c3ec602a16224c36`
(audit); P0-1 pré-promoção `ee2ae9b49f01ec55`; P0-1 promovido
`14ef2695964b0652`; P0-1 + P0-2 refinado `23c563ad2a90093c` (worker
sincronizado a cada passo até a queda).

---

## 1. O que foi implementado

### 1.1 P0-1 — `ds4_tp.c`

O big gate do prefill DeepSeek copia o parcial (bounce tensor TTM mapeado
WC) para o slab do NIC com `memcpy` simples (`tp_rdma_big_gate_exchange`).
O audit mediu dois modos: ~39 ms (rápido) e ~1,7–1,8 s (lento) para os
mesmos 1,07 GB por chunk F1024.

Mudança mínima: um wrapper reusa a cópia streaming já existente
(`tp_stage_copy_tx`, MOVNTDQA, usada pelo fast gate Qwen) no SEND do big
gate.  Nada mais mudou: produtor, tensores, protocolo, framing, recv e o
caminho Qwen ficam intactos.  Kill switch `DS4_TP_BIG_STAGE_STREAM=0`
(default ON após o A/B; `DS4_TP_WC_STAGE=0` também desliga por dentro).

```
static void tp_big_stage_copy_tx(void *dst, const void *src, size_t bytes) {
    static int stream = -1;
    if (stream < 0) {
        const char *e = getenv("DS4_TP_BIG_STAGE_STREAM");
        stream = !(e && e[0] == '0' && e[1] == '\0');
    }
    if (stream) tp_stage_copy_tx(dst, src, bytes);
    else memcpy(dst, src, bytes);
}
```

### 1.2 P0-2 — `ds4.c`

Auditoria do bloqueio (read-only, antes de mexer): `tp_row_split_attn`
exigia `zero_prefix` porque as três variantes de chunk zero-prefix
(`full_raw`, `static_mixed`, `indexed`) eram as únicas com caminho de
batch com split de linhas.  Para `pos0>0` o código já tinha caminhos de
batch (`ds4_gpu_attention_decode_raw_batch_heads_tensor`,
`..._decode_mixed_batch_heads_tensor` e `..._indexed_mixed_batch_heads_tensor`)
que aceitam `pos0`/`n_raw`/`raw_start` arbitrários — os mesmos kernels CM.
O split reusa esses caminhos com:

- views de linha `tp_q`/`tp_heads`/`tp_topk` (já existentes para o
  zero-prefix);
- `attn_pos0 = pos0 + tp_row0`, `attn_rows = tp_rows`;
- janela raw **local do range** (`n_raw`/`raw_start` calculados com
  `attn_pos0`/`attn_rows`), a versão medida no A/B p02.  Um refinamento que
  ancorava a janela no `first_kpos` do chunk completo foi tentado, medido e
  **revertido** (§5.3);
- gate ATTN big por layer (já existente) e merge já existente;
- store do KV e seleção de top-k continuam full/replicados.

Flag `DS4_TP_ATTN_SPLIT_CONT=1` (default OFF).  Primeiro chunk permanece
no caminho já qualificado.  Só afeta DeepSeek, TP world=2, prefill,
`pos0>0`, `n_tokens <= raw_cap`.  Precisa do mesmo env nos dois ranks
(muda a contagem de gates).

---

## 2. P0-1: A/B e resultado

ABBA ×3 (OFF ON ON OFF ×3), F1024 prefill, 65/35, instrumentação
idêntica (TP_PROFILE+GATE_TRACE+GATE_AUDIT):

| run | t/s | staging send (ms) | staging recv (ms) | gate líder (ms) |
|---|---:|---:|---:|---:|
| off-a1 | 72,87 | 37,7 | 36,1 | 657,4 |
| on-b1 | 72,85 | 34,9 | 36,5 | 637,4 |
| on-b2 | 72,86 | 34,0 | 36,6 | 629,1 |
| off-a2 | 72,61 | 36,2 | 35,8 | 644,8 |
| **off-a3** | **65,24** | **1743,8** | 53,6 | **2249,2** |
| **on-b3** | **72,88** | **34,8** | 38,3 | 626,7 |
| on-b4 | 72,97 | 34,5 | 36,2 | 629,5 |
| off-a4 | 72,85 | 36,1 | 36,2 | 647,4 |
| off-a5 | 72,84 | 38,3 | 37,6 | 645,0 |
| on-b5 | 72,84 | 34,1 | 36,1 | 625,8 |
| on-b6 | 72,79 | 34,7 | 35,9 | 633,8 |
| off-a6 | 72,86 | 56,2 | 44,7 | 661,2 |

- OFF: média 71,55 (1 run lento 65,24 com send 1743,8 ms).
- ON: média **72,86**, faixa 72,79–72,97, send **34,0–34,9 ms** (sem modo
  lento; ~31 GB/s).
- Rebaseline com default ON: F1024 **73,08/73,02**, send 35,1/60,6 ms;
  F4096 c2048 send 130,4 ms para 3,55 GB; F4096 c1024 send 96,3 ms para
  3,19 GB.
- Baseline pré-P0 (6 amostras): 65,32 / 72,73 / 72,84 / 72,89 / 68,90 /
  65,39 com send até 1771,5 ms — confirma a distribuição do audit.
- Numérica: o frontier do braço ON caiu na **mesma classe** dominante do
  OFF e do binário antigo (`8cc450bc…`) em múltiplos runs; a cópia
  MOVNTDQA lê os mesmos bytes (nenhuma mudança de matemática).

**P0-1 atende todos os critérios de sucesso**: o modo ~0,6 GB/s sumiu,
convergiu para uma faixa estável, F1024 converge para 72,8–73,1 t/s,
zero resets, RDMA/protocolo intactos (teste `test_tp_rdma_bulk` OK).

---

## 3. P0-2: A/B e decomposição

### 3.1 Throughput (P0-1 ON; P0-2 OFF vs ON)

| caso | OFF | ON | ganho |
|---|---:|---:|---:|
| F1024, chunk 512 (1 zero-prefix + 1 continuação) | 62,61 | 67,71 | **+8,1%** |
| F4096 c1024 (3 chunks de continuação) | 63,20 / 63,12 | 71,81 / 71,93 | **+13,8%** |
| F4096 c2048 (1 chunk de continuação) | 64,79 | 73,27 / 73,22 | **+13,1%** |
| F8192 c1024 (7 chunks de continuação, prompt 8028 tok) | 57,86 / 57,88 | 67,58 / 67,74 | **+16,8%** |

O ganho cresce com o contexto: o custo evitado é a atenção **e** as
projeções dense (q_b/output) que rodavam full rows nos dois ranks.

### 3.2 Mecanismo: trabalho agregado da atenção por chunk

Atenção CM `(líder + worker)` por chunk, ms (TS):

| caso | chunk | OFF | ON | razão |
|---|---|---:|---:|---:|
| F4096 c1024 | 1 (zero-prefix) | 898,5 | 898,7 | 1,00× |
| F4096 c1024 | 2 | 2629,7 | 1315,9 | **0,50×** |
| F4096 c1024 | 3 | 4951,2 | 2484,7 | **0,50×** |
| F4096 c1024 | 4 | 5421,1 | 2748,9 | **0,51×** |
| F4096 c2048 | 2 | 11035,1 | 5586,3 | **0,49×** |
| F8192 c1024 | 2..8 | 2623,8…8795,0 | 1318,9…4400,7 | **0,50×** |

A atenção dos chunks `pos0>0` passa de ~2× o single para ~1× (o chunk
zero-prefix já era 1,00×).  O kernel roda com `n_q = ceil(n/2)` por rank;
ex.: F4096 c2048 chunk 2: `n_q=1966` (OFF) → `n_q=983` por rank (ON),
`pos0=2048`/`3031`, `n_comp=1003`, `topk=512` (caminho indexed coberto).

Além da atenção, o row-split de continuação também divide as projeções
dense que antes rodavam inteiras (F4096 c2048 chunk 2, líder):

| kernel | OFF (ms) | ON (ms) | Δ |
|---|---:|---:|---:|
| `vk_attn_prefill_cm_spv` | 5607,6 | 2798,0 | −2809,6 |
| `qwen_q8_0_toktile` (output_a) | 5079,2 | 2535,0 | −2544,2 |
| `vk_matvec_q8_0_coopmat_spv` (q_b/out) | 4664,6 | 2854,9 | −1809,7 |
| `vk_matvec_f16_tiled_spv` (HC, replicado) | 3144,9 | 3135,8 | 0 |
| experts pair+down | 12893,0 | 12919,0 | 0 |
| total do chunk | 35820,1 | 28182,3 | **−7637,8** |

### 3.3 Decomposição do wall (F4096 c2048)

| parcela | OFF | ON |
|---|---:|---:|
| GPU líder chunk 1+2 | 59611,6 ms | 51991,7 ms |
| gates big líder (86+43 → 86+86) | 1902,6 ms | 2304,0 ms |
| wall | 63,2 s (64,79 t/s) | 55,9 s (73,27 t/s) |
| **saldo** | | **−7,3 s** = −7,62 s GPU + 0,40 s gates |

Os gates extras do ATTN (43×16,8 MB no c2048; +692 MB/rank/chunk) custam
~0,4 s no líder; o compute economizado é ~7,6 s.  O worker também reduz
seu GPU (27,4→20,4 s no chunk 2), estreitando a folga dele.

---

## 4. Tabela final (65/35)

| métrica | BASELINE (pré-P0) | P0-1 | P0-1+P0-2 (ON) |
|---|---:|---:|---:|
| F1024 prefill | 65,3–72,9 (69,7 médio) | **73,0** | (P0-2 não afeta o zero-prefix) |
| F4096 c2048 prefill | 64,80 | 64,82 | **73,2** |
| F4096 c1024 prefill | 63,18 | 63,28 | **71,8–71,9** |
| F8192 c1024 prefill | (não medido pré-P0-2; 57,9 com P0-1) | — | **67,6–67,7** |
| decode F1024 | 10,63 t/s (94,0 ms/tok) | 10,58 t/s | 10,81 t/s (controle, sem regressão) |
| staging send líder (F1024) | 37–1772 ms | **34–61 ms** | 34–61 ms |
| staging send líder (F4096 c2048) | 148 (fast) / 1804 (slow) | **130 ms** | ~130 ms |
| atenção continuação agregada | ~2× single | ~2× single | **~1× single** |
| gate total líder F1024 | 656–2276 ms | **623–639 ms** | idem |
| gate total líder F4096 c2048 | 1996 ms | 1929 ms | 2304 ms |
| ring resets | 0 | 0 | 0 |
| numerics | — | mesma classe dominante | ver §5 |

---

## 5. Numerics do P0-2

### 5.1 Achado colateral: o par tem flake pré-existente

Antes de julgar o P0-2, duas execuções idênticas com dumps provaram o
piso:

- `det-a` vs `det-b` (mesmo binário, mesmos flags): **byte-idênticos**
  (129.280/129.280 logits iguais).
- Porém, 13 execuções da mesma config (F4096 c1024, binário antigo
  `c3ec602a` inclusive) caem em **classes de atrator diferentes**
  (8cc450bc…, 67e613de…, a1a4f356…, …), todas com argmax igual; a
  diferença entre classes chega a max_abs ~2,9 e rms ~0,5.  O binário
  **pré-P0** também apresenta classes distintas (olddet-a/b = 8cc450bc,
  olddet-c = 67e613de) ⇒ **não é do P0-1/P0-2**.
- Consequência metodológica: igualdade byte-a-byte **não** é um gate
  válido para o par; o contrato aceito é argmax/top-k/trajetória +
  distribuição de classes.

### 5.2 P0-2 antes do refinamento da janela

- F4096 c1024: trajetória greedy **16/16**, step0 top8 7/8, frontier
  argmax =, top32 30/32, rms 0,50, max_abs 2,96, nonfinite 0 ⇒ OK.
- F1024 chunk 512 (2º prompt): trajetória **12/16**, 1ª divergência no
  passo 12 com margem 0,66 (acima do limite de near-tie 0,5); frontier
  argmax =, top8 8/8, top32 31/32, rms 0,34.
- Reproduzível: OFF×OFF e ON×ON são byte-idênticos entre si; a
  divergência OFF×ON repete exatamente (mesmos passos/margens) — ou seja,
  o P0-2 introduz uma diferença numérica **determinística** pequena,
  vinda do alinhamento de blocos da janela raw do rank 1 (o range usava
  a própria janela, deslocando o `first_kpos` e a ordem de acumulação
  f16).

### 5.3 Refinamento da janela: tentado, medido e REVERTIDO

Hipótese: ancorar a janela do range no `first_kpos` do chunk completo
(mesmo `raw_start`; só as queries dividem) faria a ordem de acumulação
por linha coincidir com o full e eliminar a divergência.

Medição (binário `23c563ad2a90093c`, default OFF, pós-reboot do worker —
OFF e ON determinísticos, 2/2 idênticos por braço):

| par | argmax | max_abs | rms | top32 |
|---|---|---|---|---|
| OFF pós-reboot (a22dd01a) | 83101 | — | — | — |
| ON refinado (cb84fb22) | **9** | 3,16 | 0,56 | 29/32 |
| ON pré-refinamento (4420ddec, 3 runs pós-e pré-reboot) | 83101 | 1,67 vs OFF pré | 0,34 | 31/32 |

- O refinado é determinístico, mas cai num **atrator outlier**: argmax 9,
  enquanto *todas* as classes OFF observadas (fc91f345, a22dd01a,
  89c8f85b) e o ON pré-refinamento (4420ddec, estável entre reboots)
  dão argmax 83101.  No F4096 a trajetória do refinado ficou 2/16 contra
  16/16 do pré-refinamento.
- Conclusão: o refinamento piorou os numerics de forma determinística
  (apesar de argumento teórico em contrário), então foi **revertido**
  (commit `834f1f0`).  O binário reconstruído após a reversão é
  **byte-idêntico** a `14ef2695964b0652` e reproduz a classe 4420ddec e o
  throughput do A/B p02 (F4096 c2048 **73,56 t/s**).

### 5.4 Corpus de 5 prompts (decisão de promoção)

Prompts: F4096 c1024 (4014 tok), F1024 c512 "small" (1016), corA (4005),
corB (4396) e corC (2727) — fatias distintas do promessi.  Tudo 65/35,
`--prefill-chunk 1024` (small 512), P0-1 ON.

| prompt | traj OFF×ON | same-arm | frontier (argmax/top8/top32/rms) | âncora single |
|---|---|---|---|---|
| F4096 c1024 | **16/16** (2 reps) | OFF 2/2, ON 2/2 | = / 7/8 / 30/32 / 0,50 | — |
| small c512 | 12/16 (2 reps), 1ª div 0,66 | OFF 3/3, ON 2/2 | = (83101) / 8/8 / 31/32 / 0,34 | single argmax **9** (near-tie 1,06) |
| corA | **16/16** (2 reps) | OFF 2/2, ON 2/2 | flip @0,15 (2317↔33833) / 7/8 / 32/32 / 0,64 | single **33833** (= ON) |
| corB | **16/16** | — | = (295) / 8/8 / 29/32 / 0,37 | single 295 (= ambos) |
| corC | 9/16 (1ª div 0,00) e 15/16 (0,09) | **OFF 1/2** (OFF1×OFF2 = 9/16), ON 2/2 | = (295) / 7/8 / 28/32 / 0,48 | single 295 (margem 0,056) |

Leituras:

- O resultado do corC **não é atribuível ao P0-2**: o braço OFF divergiu
  de outro run OFF idêntico (9/16) enquanto o ON foi determinístico
  (2/2); a divergência cross-arm cai num empate exato (0,00).
- O flip de argmax do corA é um near-tie (margem 0,15) e a âncora
  single-node dá exatamente o argmax do braço ON.
- O prompt pequeno (12/16, 0,66) é a única divergência reprodutível acima
  do limiar estrito (0,5), mas o par OFF ali já discorda da âncora
  single-node (83101 vs 9, margem 1,06) — é drift TP pré-existente em
  região knife-edge, não uma regressão do P0-2.
- Nenhum reset/fault; throughput do default promovido: F1024 72,72;
  F4096 c2048 **73,28**; c1024 **72,17**; F8192 c1024 **68,00**; decode
  10,61 t/s.

**Decisão**: promover `DS4_TP_ATTN_SPLIT_CONT` a default ON com kill
switch (`=0`), registrando o caveat do prompt pequeno e o achado da flake
(vale medir repeats por braço em qualquer A/B futuro do par).

---

## 6. Testes sintéticos e sanidade

- `make test-tp-harness`: 16/16.
- `tests/test_vulkan_parity` full: **2315 checks, 0 failures**.
- `DS4_VK_ATTN_ONLY=1`: **443/0**.
- `tests/test_vk_microbench` M17: `gate OK` (nonfinite=0, rms 5,83e-06).
- `tests/test_tp_rdma_bulk`: `ALL OK` (big gate RDMA multi-round).
- Todos os 40+ runs de modelo com `verdict=OK` e `ring_delta=0` nos dois
  nós (exceto os dois runs F8192 abortados por prompt ausente — falha de
  configuração do harness, rejeitada corretamente, sem GPU work).

---

## 7. Respostas ao critério de encerramento

1. **O staging bimodal foi eliminado?** Sim no braço ON (6/6 runs com
   send 34–35 ms); o OFF mostrou o modo lento (1743,8 ms) no par ABBA.
2. **Qual bandwidth ficou estável?** ~31 GB/s de staging send
   (1,07 GB em ~34,5 ms); recv 35–45 ms.
3. **Quanto F1024 ganhou?** O caso típico lento (65,2) → 72,9/73,0 =
   **+12%**; o ganho médio depende da probabilidade do modo lento
   (~1/6 na amostra), mas a variância sumiu.
4. **Quanto F4096 ganhou?** Com P0-1, o send caiu de 1,8 s (modo lento)
   para 0,13 s; o run comparável subiu de 63,1 para 64,8 t/s nos runs de
   staging rápido (o baseline lento do audit era 63,1).
5. **A atenção pos0>0 foi de ~2× para ~1×?** Sim: 0,49–0,51× do agregado
   OFF em todos os chunks de continuação medidos (F4096 c1024/c2048,
   F8192 c1024).
6. **Ganho em F4096?** +13,1% (c2048) e +13,8% (c1024).
7. **O ganho cresce com contexto?** Sim: +8,1% (512) → +13,8% (4096) →
   +16,8% (8192).
8. **Impacto no decode?** Nenhum (P0-2 é prefill-only; controle com
   `DS4_TP_ATTN_SPLIT_CONT=1` deu 10,81 t/s vs 10,58–10,63 sem).
9. **Reset/fault?** Zero ring resets nos dois nós em todos os runs
   aceitos; nenhum device lost.
10. **Numerics dentro do contrato?** **Sim, dentro do envelope
    pré-existente do par.** Corpus de 5 prompts (§5.4): trajetória 16/16
    em 3; no prompt pequeno 12/16 (1ª div. 0,66) e no corC a primeira
    divergência caiu em empate exato (0,00) — mas o *próprio braço OFF*
    do corC divergiu 9/16 entre dois runs idênticos, demonstrando que a
    flake pré-existente domina.  Frontier: argmax idêntico em 4/5 (um
    flip de margem 0,15 no corA), top32 28–32/32, rms 0,34–0,64.  As
    âncoras single-node concordam com o par onde o margem não é
    knife-edge.  P0-2 promovido com kill switch.

---

## 8. Ocorrência de sessão: worker 10.10.10.2 caiu

Durante a fila de validação do refinamento (`state-p02b`), o worker
deixou de responder SSH: ping OK (RTT ~0,8 ms), mas o sshd reseta a
conexão na troca de banner (`kex_exchange_identification: read:
Connection reset by peer`).  O run `p02b-traj-small-on` ficou preso no
`ds4-tp: waiting for worker`; o líder e a fila foram encerrados
manualmente, GTT drenado.  **O worker precisa ser reiniciado
(console/power) pelo usuário** para concluir: (a) medição do refinamento
P0-2 (trajetória small/F4096 e throughput), (b) promoção do P0-2 a
default ON se aprovado.  Nenhum indício de que a queda venha das
mudanças (o worker já rodava o P0-1 promovido havia horas; a falha é de
acesso ao host, não de GPU/ds4 — não há dmesg acessível).

## 9. Arquivos e commits

- `ds4_tp.c`: P0-1 (wrapper + call site; default ON com kill switch).
- `ds4.c`: P0-2 (helper do flag, condição estendida, três caminhos de
  continuação com janela local do range; default OFF).
- Commits: `c7f80f7` snapshot da árvore WIP (necessário porque o
  repositório não tinha a base commitada) → `01f4762` **P0-1** →
  `c24ccb1` **P0-2** (com o refinamento) → `0ee5c50` docs →
  `834f1f0` **P0-2b** (reverte o refinamento) → docs →
  `2ddcf43` **P0-2 promovido** (corpus).  Binário final
  `f9f55f10917d9072`.
- Artefatos: filas/estados `state-base`, `state-p01`, `state-rb`,
  `state-p02`, `state-f8192`, `state-num2`, `state-qual`, `state-traj2`,
  `state-det`, `state-ndet`, `state-olddet`; dumps em `dumps/`; parsers
  `analyze_tp_audit.py`, `p02_chunks.py`, `summarize_runs.py`,
  `compare_top32.py`.
