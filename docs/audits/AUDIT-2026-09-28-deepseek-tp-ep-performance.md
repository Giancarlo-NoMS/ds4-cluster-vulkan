# AUDITORIA DE PERFORMANCE — TP/EP DeepSeek V4 (2026-09-28)

Sessão **read-only** de auditoria do caminho tensor-parallel do DeepSeek V4
(Flash, IQ2_XXS etc.) entre dois nós.  **Nenhuma linha de código de produção
foi alterada.**  Os únicos arquivos criados estão em
`docs/audits/artifacts/deepseek-tp-audit-20260928/` (harness copiado,
filas, logs, scripts de análise).

Status: todas as conclusões abaixo vêm de medição direta (13 runs de modelo,
0 ring resets, 0 falhas de veredito) ou de leitura do caminho real de
execução.  O que não foi medido está marcado **não medido**; o que é
inferência está marcado **hipótese**.

---

## 0. Identidade da sessão e método

| Item | Valor |
|---|---|
| Binário (líder e worker) | `ds4` = `c3ec602a16224c36` (SHA-256 16) |
| Fontes | `ds4.c` `96887f2f9b44c147`, `ds4_tp.c` `0682b812d14d9d0a`, `ds4_vulkan.c` `9e52b3cf0f485a32` |
| Mesa / kernel | 3:26.2.3 (ambos os nós alinhados); kernel 7.2.7 líder / 7.2.6 worker |
| RDMA | `rocep1s0f0` (ConnectX-4, RoCE 25 Gb/s, MTU 9000), QP UC, GID index 4 |
| Split de experts | `--tp-expert-percent 65` (65/35), conforme instrução da sessão |
| Modelo | `ds4flash.gguf` (IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8) nos dois nós |
| Harness | `tp-cm-run.sh` + `tp-cm-verify.sh` (braços explícitos; veredito por exit code) |
| Fila | `scripts/vk-queue.sh --detach` (Xorg vivo, guard 82 GiB/5000 MiB) |

**Fato relevante de setup:** no início da sessão o binário do worker era
`90446358600a1961`, diferente do líder.  Como a auditoria exige o mesmo
binário nos dois ranks, o binário do líder foi copiado para
`root@10.10.10.2:/root/ds4-cluster/ds4` (backup do anterior em
`ds4.pre-audit-20260928`).  Todos os runs usam hashes idênticos (o veredito
do harness rejeita `hash-mismatch`).

Runs executados (todos `verdict=OK`, `ring_delta=0` nos dois nós):

| # | label | modo | gen | ctx | chunk | env de perfil |
|---|---|---|---|---|---|---|
| 1 | `aud-tp-f1024-prefill` | par | 1 | 2048 | — | TP_PROFILE+GATE_TRACE+GATE_AUDIT+GATE_PROFILE+SERVICE_TRACE+TS+COUNT_DISPATCHES |
| 2 | `aud-tp-f1024-decode32` | par | 32 | 2048 | — | TP_PROFILE+GATE_TRACE+GATE_AUDIT+GATE_PROFILE+TS |
| 3 | `aud-tp-f1024-decode32-base` | par | 32 | 2048 | — | nenhum |
| 4 | `aud-tp-f1024-nonet32` | par | 32 | 2048 | — | NO_NETWORK |
| 5 | `aud-single-f1024-32` | single | 32 | 2048 | — | TS+COUNT_DISPATCHES |
| 6 | `aud-tp-f4096-c2048` | par | 1 | 8192 | 2048 | TP_PROFILE+GATE_TRACE+GATE_AUDIT+TS |
| 7 | `aud-tp-f4096-c2048-decode16` | par | 16 | 8192 | 2048 | TP_PROFILE+TS |
| 8 | `aud2-tp-f1024-gen1-trace` | par | 1 | 2048 | — | TP_PROFILE+GATE_TRACE+GATE_AUDIT |
| 9 | `aud2-tp-f1024-decode64` | par | 64 | 2048 | — | TP_PROFILE+GATE_TRACE+GATE_AUDIT |
| 10 | `aud2-tp-f1024-nonet32-b` | par | 32 | 2048 | — | NO_NETWORK |
| 11 | `aud2-single-f1024-32` | single | 32 | 2048 | — | nenhum |
| 12 | `aud3-tp-f4096-c1024` | par | 1 | 8192 | 1024 | TP_PROFILE+TS |
| 13 | `aud3-single-f4096-c1024` | single | 1 | 8192 | 1024 | TS |

Resultados principais (todos os runs com veredito OK e zero ring reset):

| config | prefill | decode |
|---|---:|---:|
| par F1024 (staging rápido) | 72,9–73,0 t/s | — |
| par F1024 (staging lento, típico) | 64,9–65,4 t/s | 10,7–11,0 t/s (91–94 ms/tok) |
| par F1024 sem transporte | 77,0–77,1 t/s | 9,6–10,3 t/s (97–104 ms/tok) |
| single F1024 | 52,3–52,4 t/s | 8,5 t/s (117 ms/tok) |
| par F4096 c2048 | 63,1–64,8 t/s | 9,99 t/s (100 ms/tok) |
| par F4096 c1024 | 63,38 t/s | — |
| single F4096 c1024 | 52,00 t/s | — |

Prompt `promessi-tp1024.txt` (1016 tokens) / `promessi-tp4096.txt`
(4096 tokens), `--raw --temp 0 --seed 42`.  GTT pico: 60,4 GiB (par) /
86,9 GiB (single F1024).  Xorg sobreviveu a todos os runs.

---

## 1. Dataflow real do TP DeepSeek (por layer)

Formas do modelo (`g_ds4_shape` em `ds4.c:723`): 43 layers, `n_embd=4096`,
64 heads × 512, 8 output groups (`n_out_group`), lora rank 1024,
256 experts / top-6, shared 1, `n_ff_exp=2048`, HC 4×4096, vocab 129280.

O par roda **o mesmo grafo** nos dois ranks (grafo "tape", lockstep por
gates).  Cada rank residente tem metade (65/35) dos experts; o slab de gate
(host anon memory, `userptr` importado no Vulkan e registrado no NIC) tem
`vec_bytes = 4096×4 = 16 KiB` por vetor, dois slots (ATTN/FFN) por layer
(`ds4_tp.h: gate slab`).

### 1.1 PREFILL (chunk de N tokens)

```
hc_pre (norm/mix, replicado, full rows)
  ↓
ATENÇÃO
  q_a 4096→1024        replicado (full rows)
  kv_a/kv_b            replicado (full rows)
  compressor + indexer replicado (full rows; pool/qat/topk)
  q_b 1024→32768       ROW-SPLIT se N≥32 e zero-prefix (metade das linhas/rank)
  head norm/rope       ROW-SPLIT (mesmas linhas)
  atenção (CM)         ROW-SPLIT: tp_heads = view [tp_row0, tp_rows)
  output_a/b           ROW-SPLIT (as mesmas linhas)
  ↓
GATE ATTN (big, 1 por layer): troca as metades de batch_attn_out
  payload = ceil(N/2)·16 KiB   (gate 0; seq = layer·2+1)
  ↓
hc_attn_post (HC expand split, full rows)
  ↓
FFN
  ffn norm/HC pre       replicado
  router (256 logits)   replicado (mesma escolha top-6 nos dois ranks)
  shared gate/up/down   ROW-SPLIT em N≥32 (tp_rows linhas/rank)
  routed MoE            EXPERT-OWNERSHIP: cada rank percorre TODAS as N
                        linhas contra os experts que possui (65%/35%);
                        quantização Q8_K de x replicada
  add shared nas linhas locais
  ↓
GATE FFN (big, 1 por layer): troca o parcial full-row (routed+shared)
  payload = N·16 KiB           (gate 1; seq = layer·2+2)
  ↓
add canônico rank0+rank1 (ambos os ranks, bit-idêntico)
  ↓
hc_ffn_post (HC expand split/add)
```

**Chunks de continuação (`pos0 > 0`)** desligam o row-split de atenção
(`tp_row_split_attn` exige `zero_prefix` em `ds4.c:31338`): q_b/heads/
atenção/output e o gate ATTN **não existem**; a atenção roda inteira e
replicada nos dois ranks, e a layer tem **1 gate** (FFN) em vez de 2.

Contagem de gates prefill: F1024 = 1 chunk zero-prefix → 43×2 = **86 big
gates**; F4096 c2048 = chunk 1 (86) + chunk 2 (43 FFN) = **129 gates**.

### 1.2 DECODE (M=1)

```
hc_pre + attn norm                    replicado
q_a 4096→1024                         replicado
kv path (kv_a/kv_b/norm/rope/store)   replicado
compressor (pool/quant/store)         replicado
indexer (qat/scores/topk)             replicado (ratio-4)
q_b 1024→32768                        HEAD-SPLIT: 32 de 64 heads por rank
atenção flash split                   HEAD-SPLIT (K/V completos replicados)
output_a (8 grupos)                   GROUP-SPLIT: 4 grupos por rank
output_b                              k-window do grupo local
  ↓ GATE ATTN (row, 16 KiB)  seq = layer·2+1
hc_attn_post                          replicado (feito no próximo batch)
ffn norm + router                     replicado
shared gate/up/swiglu                 LANE-SPLIT: 1024 das 2048 lanes/rank
shared down (Q8_K kslice)             K-SPLIT: metade do K (e do x)/rank
routed MoE (top-6)                    EXPERT-OWNERSHIP (65%/35%)
sum6 (funde shared+routed no slot)    expert-dependent
  ↓ GATE FFN (row, 16 KiB)   seq = layer·2+2
hc_ffn_post (hc_expand_add_split)     replicado, consome os 2 parciais direto
...
output head (129280)                  VOCAB-SPLIT: 64640 linhas/rank
  ↓ (fim do token)
worker: readback 258 KiB + send TCP   leader: recv → sample (129280 floats)
```

Contagem de gates decode: **86 row gates/token** (43 layers × 2);
~1534 dispatches/token por rank; ~87 `vkQueueSubmit`/token (86 kicks + 1
`end_commands`); 1 barreira por dispatch.

### 1.3 Mecânica dos gates (submission/timeline)

- **Gate kick** (`vulkan/vk_setup.c:995`): termina o CB corrente e submete
  **sem esperar**; o sinal de timeline do batch É o marcador de chegada
  ("arrival").  O próximo submit carrega `pWaitSemaphoreValues` esperando o
  sinal planejado (`planned = S+2`), que o service thread dá no
  `vkSignalSemaphore` após a troca (`gate_take_wait`, grupos de tamanho 1).
- **Service thread** (`ds4_vulkan.c:1900`): `vkWaitSemaphores(arrival)` →
  callback de transporte → sinal.  Fila de 1024 pedidos; um por vez.
- **Row gate (decode)**: `ds4_tp_gate_exchange` → `tp_rdma_gate_exchange`:
  janela de 16 recvs pré-postados, `ibv_post_send` de 16 KiB direto do slab
  (zero-copy), poll de CQ até `recv_done >= seq`; com fast-status+RC QP o
  sync TCP é pulado (`tp_rdma_gate_sync` → 0 bytes TCP).
- **Big gate (prefill)**: handshake TCP de header (2 mensagens de ~48 B) →
  rodadas RDMA de até 64×16 KiB (1 MiB) com staging duplo-bufferizado →
  sync (fast-status = 0).  O payload do prefill **não** está no slab: os
  tensores do grafo são TTM/host-visible e o código copia (memcpy) para o
  slab antes de enviar e do slab para o tensor depois (`direct=false`).
  Os buffers de verify (batch) entram no caminho `direct=true`.
- **Merge**: prefill = `ds4_gpu_add_tensor` canônico (rank0+rank1);
  decode = os dois parciais vão direto para `hc_expand_add_*` (sem add
  separado).  O head de saída é dividido por vocab (sem gate).

---

## 2. Timeline de uma layer representativa

### 2.1 Prefill F1024, layer 0–2 (líder; runs 1/8/9, com e sem staging rápido; wall por layer ≈ 300–360 ms)

| etapa | líder (ms) | worker (ms) | observação |
|---|---:|---:|---|
| q_a/KV/compressor + q_b/atenção/output (GPU) | ~90 | ~90 | row-split |
| kick ATTN + chegada | — | — | 69–95 dispatches no CB |
| exchange ATTN (8,3 MB) | 5,7 (fast) / ~30 (slow) | 5,4 (fast) / skew | líder é o mais lento |
| HC attn + shared + routed MoE (GPU) | ~150 | ~110 | routed = ownership |
| kick FFN + chegada | — | — | |
| exchange FFN (16,6 MB) | 12,7 (fast) / ~45 (slow) | skew | |
| add + HC ffn (GPU) | ~25 | ~25 | |
| **layer** | **~300–360** | **~230–270** | worker espera o líder |

Soma dos gates no chunk: líder 0,65 s (fast) / 2,24 s (slow);
worker 4,44 s (fast) / 6,04 s (slow).  A diferença líder×worker é espera do
worker pela chegada do líder.

### 2.2 Decode F1024, por token (63 tokens, runs 2/9)

| etapa | líder | worker |
|---|---:|---:|
| soma de kernels GPU | 77,3 ms | 65,2 ms |
| "arrival" (batch produtor, inclui gaps) | 87,4 ms | 77,4 ms |
| espera de gate (exchange) | 1,96 ms | 12,3 ms |
| service thread ocioso (host/encode/fim de token) | ~5,4 ms | ~5,0 ms |
| **wall/token** | **~91–94 ms** | **~95 ms (janela)** |

O worker fica ~12 ms/token esperando; o líder limita o wall com o próprio
compute.  A "espera de gate" do líder (1,96 ms/token) é o custo direto de
sincronização no caminho crítico; os ~10,9 ms/token de diferença entre
`arrival` e a soma de kernels são bolhas de GPU dentro dos batches
(86 quebras de CB/token, submits e sinais de timeline) — **não** tráfego de
rede.

---

## 3. Tabela de custos (medido)

### 3.1 PREFILL — F1024 (1016 tok) por chunk, por rank

| bloco | líder (ms) | worker (ms) | single (ms) | natureza |
|---|---:|---:|---:|---|
| experts pair T8 (IQ2×Q8K) | 4028 | 1898 | 6021 | shard |
| experts down tile Q2×Q8K | 2721 | 1266 | 4045 | shard |
| dense Q8 coopmat | 1613 | 1449 | 2748 | split+replicado |
| Q8 toktile (output_a etc.) | 1297 | 1127 | 2609 | split |
| f16 tiled (HC/dense) | 1643 | 1614 | 1591 | **replicado 2,05×** |
| atenção CM | 444 | 476 | 914 | split (row) |
| matvec_q8_0 | 461 | 429 | 315 | **2,83×** (ver §4) |
| Q8_K quantize | 167 | 158 | 168 | **1,93×** (intrínseco) |
| rms_norm_f16 | 179 | 161 | 156 | **2,18×** |
| Q8_0→f16 | 124 | 120 | 123 | **1,99×** |
| HC expand | 123 | 190 | 121 | **2,59×** |
| índice/compressor/rope/norm | ~180 | ~180 | ~230 | 1,0–2,0× |
| **soma kernels** | **13239** | **9302** | **19364** | |
| troca de gate (transporte) | 651 (fast)/2236 (slow) | 4444/6040 | — | |
| staging (dentro do gate) | 39 (fast)/1725 (slow) | 83–127 | — | |
| wire RDMA+poll (round RDMA) | ~570 (fast) | ~580 | — | ~1,9 GB/s/direção |
| **wall do chunk** | **13,9–15,6 s** | | **19,4 s** | |

Sem transporte (`NO_NETWORK`): **13,18–13,19 s (77,0–77,1 t/s)** — igual à
soma de kernels do líder.  Ou seja: no prefill o wall do par ≈ compute GPU
do líder + transporte.

### 3.2 DECODE — por token (ms/token)

| bloco | líder | worker | single | natureza |
|---|---:|---:|---:|---|
| rms_norm (141 disp) | 12,7 | 12,3 | 12,8 | replicado |
| matvec_q8_0 (130 disp) | 11,9 | 11,1 | 38,8 | misto (head/q_a/kv) |
| matvec f16 (254 disp) | 10,8 | 10,1 | 10,9 | HC replicado |
| moe pair (43 disp) | 9,9 | 4,5 | 14,3 | ownership |
| shared down kslice (86) | 8,9 | 8,2 | — | k-split |
| output_a groups (43) | 6,7 | 6,2 | 13,8 | group-split |
| sum6 (43) | 5,6 | 2,5 | 8,1 | ownership |
| flash_attn_split+reduce | 5,7 | 5,4 | 10,6 | head-split |
| shared gate/up/swiglu | 3,4 | 3,1 | 7,0 | lane-split |
| outros ~1,6 | 1,6 | 1,6 | 2,9 | |
| **soma kernels** | **77,3** | **65,2** | **117,8** | |
| row gates (86/token) | 1,96 | 12,3 | — | 17 µs RDMA no líder |
| wall | **91–94** | | **117** | |

F4096 (ctx 4096): líder 82,2 ms/token de GPU (atenção 13,2), worker 69,4;
wall 100 ms/token (9,99 t/s).  O row gate do líder vai a 3,2 ms/token.

### 3.3 F4096 c2048 (par) — 63,1–64,8 t/s (63–65 s)

| | líder | worker |
|---|---:|---:|
| GPU chunk 1 (2048 tok, row-split) | 23,8 s | 16,1 s |
| GPU chunk 2 (2048 tok, sem row-split) | 34,8 s | 26,5 s |
| GPU cabeça | 1,0 s | 0,9 s |
| gates big (129) | 3,57 s | 19,57 s |
| — staging dentro | 1,80 s | 0,32 s |
| — header (espera do peer) | 0,01 s | **16,06 s** |
| wall | **~65 s** | |

No chunk 2 a atenção CM custa **5,36 s no líder e 5,18 s no worker**
(replicada), o indexer 1,45/1,39 s.  Experts no chunk 2: pair+down
12,63 s (líder) vs 5,84 s (worker).

---

## 4. Compute replicado (o que os dois ranks calculam igual)

Razão medida `(líder+worker)/single` no mesmo chunk F1024.  Classificação
pedida (A/B/C):

| bloco | custo par/chunk | razão | por que replicado | se fosse particionado |
|---|---:|:--:|---|---|
| f16 tiled HC/dense | 3,26 s | 2,05 | estado HC precisa ser idêntico nos dois ranks | troca de 16 KiB/layer → não compensa (**B**) |
| rms_norm_f16 | 0,34 s | 2,18 | idem | idem (**A/B**) |
| HC expand/split | 0,31 s | 2,6 | idem | idem |
| matvec_q8_0 (q_a, kv, diversos) | 0,89 s | 2,83 | q_a/KV full replicados | q_a row-split + KV trocado (2 KiB/layer) — **B** |
| Q8_0→f16 / f32→f16 (conversões) | 0,24 s | 2,0/1,3 | cada rank converte o que consome | conversão no produtor — **B** |
| Q8_K quantize de x (MoE) | 0,32 s | 1,93 | cada shard quantiza a ativação que consome | enviar x quantizado (4,7 MiB/layer) — pior (**B**) |
| compressor (pool/store) | ~0,01 s | 1,97 | estado do compressor idêntico | **A** |
| qkv_rms / kv_fp8 / raw_kv store | 0,01 s | ~2,0 | KV replicado | **B** |
| topk/indexer_qat | 0,02 s | 1,9 | seleção idêntica | **A** |
| **atenção CM em chunk de continuação** | **10,5 s** (F4096 c2) | **replicada** | row-split desligado p/ `pos0>0` | queries independentes: **particionável com gate ATTN** — **C (P0)** |
| router (256 logits, top-6) | ~0,1 s (F4096 c1) | ~2 | seleção idêntica | 48 B/token — **A**, compute já barato |
| shared expert prefill (row-split) | 1,6 s (single) | ~1,0 | — | já dividido |
| output head decode (vocab split) | ~11,4 ms/tok single | ~2 | já dividido | — |

**Total de compute extra do par no prefill F1024:** 22,54 s (L+W) contra
19,36 s do single = **+16 % de trabalho agregado**, quase todo replicação
dos estágios de 2×.  No caminho crítico (líder) isso custa ~1,5–3 s; o
resto cai no worker (que tem folga).

---

## 5. Pontos de sincronização (inventário)

| # | Ponto | Onde | Frequência | Payload/latência |
|---|---|---|---|---|
| S1 | kick de gate (fim de CB + submit + sinal de timeline) | `vk_setup.c:995` | 86/chunk prefill; 86/token decode | — (quebra de CB) |
| S2 | espera de chegada (service) | `vkWaitSemaphores` | idem | — (driver) |
| S3 | row gate RDMA (decode) | `ds4_tp_gate_exchange` | 86/token | 16 KiB; 17 µs wire (líder), 151 µs chegada+wire (worker) |
| S4 | big gate handshake TCP + RDMA (prefill) | `ds4_tp_big_gate_exchange` | 86/chunk (129 no F4096 c2048) | 8–34 MB; header 0,01–16 s (skew); wire ~1,9 GB/s |
| S5 | staging memcpy WC→slab e slab→WC | `tp_rdma_big_gate_exchange` | 2/gate | 39 ms–1,73 s/chunk no líder |
| S6 | sinal de release + wait do merge | `vkSignalSemaphore` / pWait | 1/gate | µs |
| S7 | `end_commands` por layer (prefill) | `metal_graph_encode_prefill_batch` | 43/chunk | wait total do layer |
| S8 | `end_commands` por token (decode) | `metal_graph_eval_token_raw_swa` | 1/token | wait total |
| S9 | logits half TCP (decode, vocab split) | `ds4_tp_recv/send_logits_half` | 1/token | 258 KiB; **não medido** |
| S10 | comando EVAL/SYNC espelhado (control TCP) | `ds4_tp_send_eval` | 1/token / 1/chunk | ~48 B; **não medido** |

Padrão "compute → flush → wait → gate → submit" repetido: **sim**, é a
estrutura do prefill (2×/layer) e do decode (86×/token).  No decode a
exposição medida no líder é 1,96 ms/token de exchange + ~10,9 ms/token de
bolhas/latência de batch (85–95 µs por gate).  Não há waits duplicados
imediatos; o grupo de gate é sempre de tamanho 1 (`gate_take_wait` consome
o anterior no kick seguinte), sem colisão de valores.  Não há host
round-trip extra no caminho quente além do header TCP dos big gates.

---

## 6. Critical path e por rank (quem limita o quê)

**Prefill (F1024, típico 65 t/s / 15,5 s):**
- Líder: compute 13,2 s + staging/gate 2,24 s → **15,5 s (limita)**.
- Worker: compute 9,3 s + espera 6,0 s → 15,3 s (folga ~0,2 s).
- O líder é o gargalo por ter 65 % dos experts (166) e por hospedar o
  staging lento.  O worker espera ~4 s (fast: 3,8 s) pela chegada do líder.

**Prefill F4096 c2048 (63 t/s / 65 s):**
- Líder: GPU 59,6 s + gates 3,57 s → ~63 s.
- Worker: GPU 43,4 s + espera 19,6 s → ~63 s.
- Folga do worker: **16,2 s (25 % do wall)** — puro desequilíbrio de shard.

**Decode (F1024, 91–94 ms/token):**
- Líder: kernels 77,3 + bolhas ~10,9 + exchange 1,96 + host 5,4 → ~95.
- Worker: kernels 65,2 + exchange 12,3 (espera) + host 5,0 → ~95 (janela),
  mas o wall real é ditado pelo líder.
- O par **não** é limitado por rede no decode: sem transporte o resultado
  não melhora (97–104 ms/token, dentro/abaixo do ruído).

---

## 7. TP vs single-node — decomposição

### 7.1 Prefill F1024 (mesmo prompt/ctx)

O caminho crítico do par é o líder.  A decomposição honesta é:

| parcela | ms |
|---|---:|
| single-node (medido, soma de kernels = wall) | **19 364** |
| GPU do líder no par (soma de kernels) | **13 239** |
| troca de gate do líder (fast status: wire+poll+merge) | +651 |
| staging extra quando a cópia WC sai lenta (vs 39 ms) | +1 585 (fast: 0) |
| host/encode/fim de chunk | +~30 |
| **par observado** | **13 920 (fast) / 15 540 (slow)** |

Os 6,13 s de compute que saem do caminho crítico vêm de: experts no
shard do líder (single pair+down+quant ≈ 10,2 s → líder ≈ 6,9 s, −3,3 s),
atenção row-split (914 → 444 ms, −0,47 s), q_b/output cooperativos
(coopmat 2 748 → 1 613 ms, −1,14 s; toktile 2 609 → 1 297 ms, −1,31 s)
e demais diferenças de forma.  O líder continua pagando integralmente os
estágios replicados (q_a/KV/compressor/indexer/HC/normas/conversões);
quem paga a segunda cópia é o worker (que tem folga).

### 7.2 Decode F1024 (por token)

| parcela | ms |
|---|---:|
| single-node (medido) | **117,8** |
| compute economizado (head, heads de atenção, grupos de output, shared, experts) | −40,7 |
| bolhas/latência de batch dos 86 gates (não existe no single) | +10,9 |
| espera de gate no líder | +2,0 |
| host/fim de token (sample+logits exchange) | +1,2 |
| **par observado** | **91,2** |

### 7.3 F4096

Par c2048: 63,1–64,8 t/s (63–65 s).  Single histórico no mesmo chunk:
42,88 t/s (95,5 s, binário anterior, com ring reset de watchdog) →
**1,47–1,50×** (número histórico; não repetido nesta sessão).

Comparação contemporânea c1024 (runs 12/13, medição de hoje):

| | par | single | razão |
|---|---:|---:|---:|
| F4096 c1024 prefill | **63,38 t/s** (64,6 s) | **52,00 t/s** (78,8 s) | **1,22×** |
| GPU (soma kernels, 4 chunks × 43 layers) | líder 61,0 s / worker 44,9 s | 77,0 s | agregado 105,9 vs 77,0 = **+37 % de trabalho** |

Atenção CM por chunk de 1024 tokens (ms):

| chunk | par líder | par worker | L+W | single | razão |
|---|---:|---:|---:|---:|---:|
| 1 (zero-prefix, row-split) | 446 | 454 | 900 | 916 | **0,98×** |
| 2 (continuação) | 1 337 | 1 292 | 2 629 | 1 336 | **1,97×** |
| 3 (continuação) | 2 517 | 2 426 | 4 943 | 2 530 | **1,95×** |
| 4 (continuação) | 2 740 | 2 657 | 5 397 | 2 760 | **1,96×** |

O indexer segue o mesmo padrão (2× nos chunks de continuação).  Experts
somam ~1,0× nos quatro chunks (pair+down: 10 180 vs 10 326 ms no chunk 3,
por exemplo) — o shard funciona.  Ou seja: **no F4096 o TP perde a
vantagem exatamente nos chunks de continuação**, onde a atenção (que
cresce com o contexto) é feita inteira nos dois ranks.

**Não há parcela não explicada grande**: prefill fecha em compute do líder +
gate; decode fecha em kernels + bolhas de gate + espera de gate.

---

## 8. Tetos teóricos

1. **Rede com latência/banda ideais (mantendo o desenho):** sai a parcela
   RDMA+poll (~0,57 s) e, no limite, também o staging (é CPU, mas
   consequência do desenho sem buffers registrados).  Teto medido
   `NO_NETWORK`: **77,0–77,1 t/s no F1024 prefill** (13,18 s) e decode
   ~91–97 ms/token (sem ganho líquido).
2. **Sync TP zero (86 gates sem espera de peer):** decode ≈ 89–92 ms/token
   (o exchange do líder é 1,96 ms); não muda o quadro — o custo fixo real
   são as quebras de CB/bolhas (~10,9 ms/token), que continuam.
3. **Ranks perfeitamente balanceados no shard (mesmo total de experts):**
   prefill F1024 ≈ 11,2 s de compute por rank (de 13,2/9,3) → **~82 t/s**
   (+13 % sobre 72,9; +26 % sobre o típico 65).  F4096 c2048: compute
   balanceado = (59,6+43,4)/2 = 51,5 s → **~74 t/s** (+17 %).  O limite
   prático é a RAM do worker (TTM 42 GiB): 60/40 é o máximo seguro.
4. **Todo compute particionável dividido idealmente (atenção de
   continuação + dense replicado):** o líder economizaria 3,3 s de atenção
   no F4096 c1024 (64,6 → 61,3 s = **66,8 t/s, +5,4 %**), 5,4 s no c2048
   (chunk 2) e ~1,5–3 s de dense/HC no F1024 → F1024 **~80–85 t/s**;
   decode ganharia pouco (o líder já tem metade do dense; sobraria
   q_a/KV/compressor/HC replicados, ~15 ms/tok).

---

## 9. Oportunidades ordenadas por potencial

### P0-1 — Eliminar/estabilizar o staging do big gate (prefill)
- **Evidência:** no líder, a soma de `send` do staging por chunk F1024 é
  38,9 ms em runs com "sorte" e 1725–1804 ms nos demais, para os mesmos
  1,07 GB (0,6 GB/s vs 27 GB/s).  No F4096, 1,80 s de 3,55 GB.  O caminho
  `tp_stage_copy_tx` (MOVNTDQA, default ligado) só é chamado no fast gate
  do Qwen; o big gate do DeepSeek usa `memcpy` simples sobre página WC
  (`ds4_tp.c:2184` (send) e `ds4_tp.c:2357` (recv)).
- **Custo atual medido:** 1,7–1,8 s por chunk (11 % do F1024 típico; ~3 %
  do F4096 c2048), com variância de run para run de ~0–11 %.
- **Mecanismo proposto:** (a) registrar um par de buffers de chunk do
  tamanho máximo (2×64 MiB) no NIC e fazer os produtores de prefill
  escreverem direto neles (`direct=true`, como o caminho de verify),
  eliminando as duas cópias por gate; ou (b) no mínimo usar
  `tp_stage_copy_tx` (MOVNTDQA, já existe no arquivo e é default ON no
  fast gate do Qwen) também na cópia de **send** do big gate — (b) não
  muda nenhum produtor, só a função de cópia.
- **Ganho máximo teórico:** 1,8 s/chunk F1024 (de 65 → ~73 t/s, +12 %);
  F4096 c2048 ~2,8 %.
- **Ganho plausível:** +4–10 % F1024; +2–3 % F4096, **estabilizando** o t/s
  (remove a loteria run-a-run).
- **Risco:** baixo em (b); médio em (a) (produtor escrevendo em memória
  registrada; a corrida de submissão do gate já foi vista no par).
- **Complexidade:** (b) 1 arquivo, ~20 linhas; (a) ~100–200 linhas em
  `ds4.c`/`ds4_vulkan.c`/`ds4_tp.c`.
- **Código:** `ds4_tp.c` (`tp_rdma_big_gate_exchange`, staging),
  `ds4_vulkan.c` (`ds4_gpu_tp_big_gate_*`), `ds4.c` (produtores de prefill).

### P0-2 — Estender o row-split de atenção a chunks de continuação
- **Evidência:** `tp_attn_full_raw/static_mixed/indexed` exigem
  `zero_prefix` (`ds4.c:31336-31347`); no F4096 c2048 o chunk 2 (pos0=2048)
  faz a atenção CM inteira nos dois ranks: **5,36 s (líder) + 5,18 s
  (worker)**, e não emite gate ATTN (129 gates em vez de 172).  No F4096
  c1024 a razão `(L+W)/single` da atenção é **1,97×** nos chunks 2–4 por
  chunk (tabela §7.3), enquanto o chunk 1 zero-prefix fica em 0,98×.
- **Custo atual medido:** chunk 2 do F4096 c2048 = 5,4 s no caminho
  crítico (8,3 % do wall); no c1024, a soma da atenção replicada dos 3
  chunks de continuação no líder é 6,59 s (10 % do wall).  Escala com o
  contexto.
- **Mecanismo proposto:** habilitar `tp_row_split_attn` para `pos0>0` nos
  três shapes (raw-continuação via ring, static-mixed e indexed com top-k),
  reutilizando o gate ATTN (o merge já existe).  As condições de
  visibilidade por linha e o ring já estão no kernel CM desde A03.
- **Ganho máximo teórico:** −3,3 s no F4096 c1024 (64,6 → 61,3 s =
  **66,8 t/s, +5,4 %**); −2,7 s por chunk de 2048 no c2048; F8192 escala.
- **Ganho plausível:** +5–8 % F4096/F8192, sem tocar no decode.
- **Risco:** médio (numerics do ring/top-k por linha; precisa corpus de
  logits/trajetória como A03).
- **Complexidade:** média (~50–150 linhas de condição + validação).
- **Código:** `ds4.c` (`metal_graph_encode_layer_attention_batch`, bloco de
  decisão do split), gate ATTN já suportado.

### P0-3 — Retunar o split de experts (balanceamento)
- **Evidência:** o worker fica **19,6 s ocioso** no F4096 c2048 (16,06 s no
  header = espera de chegada do líder) e ~4,4–6,0 s no F1024.  Curva
  histórica medida: 60/40 = 75,9 t/s vs 65/35 = 73,4 (+3,5 %) no F1024;
  50/50 estoura a RAM do worker (44,48 > TTM 42 GiB) e 55/45 dá device lost.
- **Custo atual medido:** 6,2 s de desequilíbrio por chunk F1024 (líder
  13,2 vs worker 9,3); 16,2 s no F4096 c2048.
- **Mecanismo:** usar 60/40 (já validado) e/ou mover mais trabalho
  *replicado* para o worker (ver P1-1), reduzindo a assimetria sem
  ultrapassar o TTM.
- **Ganho máximo teórico:** balanceado = +13 % F1024 / +17 % F4096.
- **Ganho plausível:** +3,5 % (60/40, já medido) a +6 % (60/40 + P1-1).
- **Risco:** baixo (flag de CLI); memória do worker é o teto duro.
- **Complexidade:** trivial (config).

### P1-1 — Dividir dense replicado do prefill (q_a/KV/conversões)
- **Evidência:** `(L+W)/single` ~2,0–2,8× em f16 tiled, rms_norm_f16,
  HC expand, conversões e parte de `matvec_q8_0`; ~1,5–3 s extras no
  caminho crítico do F1024.
- **Mecanismo:** row-split de q_a (as queries são por linha; o KV continua
  replicado) e conversões feitas uma vez no produtor; a troca extra seria
  pequena (q_a parcial = 4 KiB/linha? na verdade 1024 f32/linha → 4 KiB ×
  N/2).
- **Ganho plausível:** +3–6 % prefill F1024; ajuda o balanceamento.
- **Risco/complexidade:** médio; exige novo gate ou reuso do ATTN.

### P1-2 — Reduzir bolhas de decode (dispatches/validade)
- **Evidência:** 1534 dispatches e 86 quebras de CB por token; 10,9 ms/token
  de bolhas (12 % do wall); 141 rms_norm (12,7 ms) e 254 f16 (10,8 ms) por
  token.
- **Mecanismo:** fundir normas/conversões do decode (o single-node não tem
  as quebras mas tem os mesmos kernels; a fusão beneficia os dois).
- **Ganho plausível:** 3–8 % decode (não é TP-específico).
- **Risco/complexidade:** alto (shaders novos).

### P2 — Micro
- Reduzir o header TCP do big gate (2 mensagens por gate; ~50 % dele é
  skew, então o ganho é pequeno e só no desenho);
- Agregar/formar menos gates no decode (ex.: 1 gate por 2 layers) é
  **descartado**: adiar reduções muda numerics e o audit §143.55 já proíbe;
- O `matvec_q8_0` com 2,83× de trabalho agregado merece atribuição por
  call-site (não medido) antes de qualquer ação.

---

## 10. Respostas às 9 perguntas

1. **Onde o TP ganha vs single?** Prefill: 19,38 s → 13,9–15,5 s (−3,8 a
   −5,5 s) por dividir experts (L+W ≈ single, ~9,6 s agregados), atenção
   por linhas e shared por linhas.  Decode: 117,8 → 91–94 ms/token
   (−24 a −27 ms) por dividir o head de vocab (×2), heads de atenção (×2),
   grupos de output (×2), shared (×2) e experts (ownership).
2. **Onde devolve o ganho?** Prefill: staging do big gate (1,7 s típico),
   wire (~0,57 s), replicação de dense/HC (~1,5–3 s no líder) e
   desequilíbrio (worker ocioso 4–16 s, que não entra no wall mas limita o
   teto).  Decode: bolhas das 86 quebras de CB (~10,9 ms/token) + espera
   de gate do líder (1,96 ms).
3. **A rede é relevante no critical path?** **Não.**  No prefill a soma
   wire+poll é ~0,57 s de 15,5 s (3,7 %) e o que domina é skew (espera do
   worker, fora do caminho crítico) e staging (CPU).  No decode o RDMA do
   líder é 17 µs/gate (1,5 ms/token, 1,6 %); sem transporte o decode não
   melhora.
4. **Quanto cada rank espera o outro?** F1024 prefill: worker 4,44–6,04 s,
   líder 0,65–2,24 s.  F4096 c2048: worker 19,6 s (16,1 s esperando o
   header do líder), líder 3,6 s.  Decode: worker 12,3 ms/token, líder
   1,96 ms/token.
5. **O que mais caro ainda roda inteiro nos dois ranks?** No prefill, a
   **atenção dos chunks de continuação** (5,2 s/rank/2048 tok, F4096) e os
   estágios f16/HC/norm/conversões (~1,5–3 s no líder).  No decode, o
   rms_norm (12,7 ms), matvec f16 (10,8), q_a/KV/compressor/indexer e o
   shared gate/up (3,4) — cada rank faz a sua metade, mas o custo fixo
   (normas, HC, q_a) é replicado.
6. **Sequência fence/submit/wait repetitiva tipo Qwen?** Sim: 2
   kicks+waits por layer no prefill e **86 kicks por token** no decode,
   cada um terminando o CB e esperando o sinal do service thread.  Custo
   medido no líder: 1,96 ms/token de exchange + ~10,9 ms/token de
   bolhas/latência (~85–95 µs por gate).  Não há waits duplicados nem
   grupos acumulados (o fix §6.1 de 2026-08-17 mantém grupo de tamanho 1).
7. **O TP é limitado por quê?** Prefill: **compute do líder** (65 % dos
   experts) + staging; worker ocioso (desequilíbrio).  Decode: **compute
   do líder** (77 ms de 91) + bolhas de launch; a rede não limita.
8. **Maior ganho realista sem mudar a matemática/quantização?**
   - P0-1 staging (estabiliza e ganha até ~+10 % no F1024);
   - P0-2 row-split de atenção em continuação (+4–6 % F4096/F8192);
   - P0-3 split 60/40 (+3,5 % já medido no F1024; provavelmente mais no
     F4096);
   combinados: **+12–20 % no prefill longo**, sem tocar em decode.
   No decode, nada TP-específico grande; ~3–8 % com fusão de kernels.
9. **Experimento mínimo e reversível para provar o P0?**
   - P0-1: rodar `aud2-tp-f1024-gen1-trace` N vezes e comparar
     `trace rdma staging send` (já mostra a loteria 39 ms vs 1,7 s);
     depois, uma flag `DS4_TP_BIG_STAGE_STREAM=1` que troca o `memcpy` por
     `tp_stage_copy_tx` (2 linhas, kill switch) e A/B com o mesmo prompt —
     esperado: 65 → 72–73 t/s nos runs "azarados".
   - P0-2: flag `DS4_TP_ATTN_SPLIT_CONT=1` que remove o `zero_prefix` da
     condição de split, medindo kernel de atenção por camada/chunk
     (`DS4_VK_TS`) e parity/logits/trajetória; reverter se o drift sair da
     classe aceita.
   - P0-3: `--tp-expert-percent 60` (só CLI), medindo F1024/F4096.

---

## 11. Não medido / hipóteses

- **Mecanismo raiz do staging lento** (por que o `memcpy` de uma página WC
  às vezes roda a 0,6 GB/s e às vezes a 27 GB/s): **não isolado**.
  Hipótese: estado de L2/DRAM do iGPU no momento da cópia + colocação
  física das páginas (variável por alocação/run).  A consequência
  (1,7 s de custo e variância de 11 % no F1024) está medida.
- **Logits half TCP (S9) e comando EVAL (S10)**: **não medidos**
  individualmente; estão dentro dos ~5,4 ms/token de "service thread
  ocioso" do líder.
- **Atribuição de `matvec_q8_0` (2,83×) por call-site**: **não medido**
  (a TS agrega por kernel, não por chamada).
- **Bolhas de ~10,9 ms/token**: atribuídas ao custo das 86 quebras de CB +
  latência de submit/sinal; a separação fina entre launch, driver e
  memória **não foi medida** (o `vk submit gaps` só conta submits de
  `end_commands`, não os kicks).
- **Single F4096 c2048 contemporâneo**: não rodado nesta sessão (risco de
  watchdog já documentado); usa-se o histórico 42,88 t/s e a medição
  contemporânea c1024 (§8).
- O worker rodava binário diferente no início do dia; foi sincronizado
  antes de qualquer medição (registrado em `pre-campaign.txt`).

## 12. Artefatos

- `docs/audits/artifacts/deepseek-tp-audit-20260928/`:
  - `queue-tp-audit*.queue` + `state*/` (status, logs por run, guard);
  - `tp-aud-*-leader.log` / `-worker.log` (logs completos);
  - `analyze_tp_audit.py` (parser de gate/TS/staging/IO);
  - `pre-campaign.txt` (hashes, Mesa, GTT, dmesg);
  - `status-*.txt` (contrato de cada run: hashes, exit codes, ring deltas).
- Comandos exatos em §0 / nos `.queue`; env de cada run nos `status-*.txt`.
