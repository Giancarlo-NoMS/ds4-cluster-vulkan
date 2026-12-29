# HANDOFF — DeepSeek V4 TP-EP: bisseção do hang no F4096 (2026-09-23)

Data: 2026-09-23 (-03). Fecha (com gate) o item §4.1 do
`PROMPT-2026-09-23-deepseek-prefill-final.md`: o par 65/35 rodava F1024 a
55,35 t/s mas travava o worker (ring reset) no F4096, com o binário de
2026-09-22.  Artefatos: `docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/state-tp-bisect/`.

## 1. Montagem

`/tmp/tp-bisect.sh LABEL [TP_ENV] [TP_EXTRA] [NTOK] [CTX] [Q8K]` embrulha o
`/tmp/tp-run.sh` (par RDMA, líder local, worker `root@10.10.10.2`,
split 65/35, prompt `promessi_sposi` de 4096 tokens, `--prefill-chunk
2048`): limpa processos antes/depois, limita o run a 1200 s, mede o delta
de `ring gfx_0.0.0 timeout` no dmesg dos **dois** nós e drena o GTT antes
de retornar.  Cada run ≈ 6-8 min (carga do modelo 80,77 GiB + 2 chunks de
2048).

## 2. Resultados (binário 2026-09-22 `ds4`=`6915d7c7ee16e52b`)

| # | Label | Config | Resultado |
|---|---|---|---|
| 1 | `tp-bisect-attn` | `DS4_VK_ATTN_PREFILL_TILED=0` (denso) | **trava** (reset #8), layer 35 seq 122 |
| 2 | `tp-trace-def` | `DS4_VK_DISPATCH_TRACE=1` (default) | **trava** (reset #9), layer 15; coredump salvo |
| 3 | `tp-bisect-pair` | `DS4_VK_MOE_PAIR_T8=0` | **completa** 37,02 t/s |
| 4 | `tp-bisect-pair-r2` | `DS4_VK_MOE_PAIR_T8=0` (rep) | **trava** (reset #10), chunk 2 — mesmo endereço de fault |
| 5 | `tp-bisect-fp32` | `DS4_VK_MOE_Q8K=0` (experts FP32) | **trava** (reset #11), layer 15 seq 102 — mesmo endereço |
| 6 | `tp-bisect-campA` | `DS4_VK_FILL_IN_CB=0 DS4_VK_COMP_ROPE_BATCH=0` | **completa** 37,59 t/s |
| 7 | `tp-bisect-fill` | `DS4_VK_FILL_IN_CB=0` | **completa** 37,60 t/s |
| 8 | `tp-gate-f4096` | binário com gate TP no fill (sem env), chunk 2048 | **completa 37,59 t/s** |
| 9 | `tp-gate-f1024` | binário com gate, F1024 | **completa 55,09 t/s** (antes 55,30-55,35; −0,4%, ruído/fronteiras de submissão) |
| 10 | `tp-gate-f4096-c1` | binário com gate, chunk default **4096** (1 chunk) | **completa 45,53 t/s** (antes: travava no layer 2) |

O F4096 single-chunk (45,53 t/s) é agora o melhor config do par no
F4096 — a qualificação antiga fazia 40,25 t/s, e o chunk 2048 (workaround
da época) faz 37,6.

Referência: F4096 chunk 2048 no par, tudo default, já havia travado 2/2
(s-f4096 default e s2-f4096c2k) na sessão anterior.

## 3. Diagnóstico do fault (devcoredump do worker)

Os runs 2, 4 e 5 (três configurações de kernel diferentes) falharam com o
**mesmo** page fault:

```
[gfxhub] Page fault observed
Faulty page starting at address: 0x0000800a99cc2000
Protection fault status register: 0x741051
```

- Endereço **idêntico** nas três configs → não é BO liberado (o VA do BO
  liberado mudaria) nem índice aleatório: é um endereço determinístico
  calculado/lenado no caminho comum.
- O endereço **não aparece** em nenhum push constant do único dump de
  dispatch capturado (`tp-trace-def`): é base+offset calculado no shader
  ou lido de um buffer.
- O IB pendente (4984/4920 dwords, `CP_IB1_BASE=0x800100069000`,
  `CP_IB1_CMD_BUFSZ=0x1378`) termina no `vk_add` do bloco HC
  (`grid=(16384,1,1)`, 4 M elementos, in-place em `0x800a0c000000`); os
  dumps `CP_ME_HEADER_DUMP`/`CP_PFP_HEADER_DUMP` mostram o ME/PFP em torno
  desse dispatch, mas o fault pode vir de uma wave de dispatch anterior.
- O **líder nunca falha**; só o worker (90 experts, arena menor, GTT 42
  GiB) → o hang segue a máquina worker, como já documentado em
  `HANDOFF-2026-09-21-...-tp-q8k-qualification.md` §8.
- O que o fault **não é**: atenção tiled (run 1 usa a densa e trava),
  par T8 (run 4 trava com T8=0), experts Q8_K (run 5 usa FP32 e trava),
  down tile Q8_K (não existe no run 5).  Todos os quatro suspeitos do
  prompt caem.

## 4. Fix: fill no CB corrente fora do par (campanha A no TP)

A correlação que sobrou é a mudança da campanha A: `ds4_gpu_tensor_fill_f32`
gravar o `vkCmdFillBuffer` no CB corrente (default desde 2026-09-22) em
vez de submeter o CB antes do fill.  No par, **fill-no-CB trava 5/6 runs;
fill-off passou 2/2** (runs 6 e 7, com e sem o RoPE-off junto).

Fix aplicado em `ds4_vulkan.c` (`ds4_vk_fill_in_cb_enabled`): no mundo TP
(`ds4_vk_tp_world_is_two()`) volta o submit legado antes de cada fill; o
single-node (e o kill switch `DS4_VK_FILL_IN_CB=0`) ficam inalterados.
Custo: o fill-no-CB valia +0,2-0,3% no F1024 single-node — no par ele é
insignificante perto do hang.

**Limitação declarada**: o mecanismo exato não foi isolado (a invariante
de ordenação do fill parece correta; o run 3 passa com fill ligado, então
é uma corrida, não um determinismo puro).  A evidência é estatística
(4/5 travando com fill-no-CB contra 2/2 + 2/2 passando com fill-off, env e
código) e o gate é barato e reversível.  Hipótese de mecanismo: o CB mais longo (fill no CB) muda o
padrão de submissão do protocolo de gate do TP (o audit §S1 já apontava
uma corrida de submissão antecipada); reavaliar depois da reinstalação do
worker (decisão do usuário de 2026-09-21).

Validação do gate no binário final (`ds4`=`027534f7087701da`, worker
sincronizado por hash): F4096 chunk 2048 = 37,59 t/s; F4096 single-chunk
4096 = 45,53 t/s; F1024 = 55,09 t/s; nenhum ring reset no dmesg dos dois
nós (contador do worker ficou em 11).

## 5. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` (com o gate TP no fill) | `027534f7087701da` |
| `ds4-bench` | `9dc7306ae83038b6` |
| `ds4_vulkan.c` | `89c8b681c52aa9ef` |
| `tests/test_vulkan_parity` | `50a863ec38dd6fdd` |
| `tests/test_vk_microbench` | `ce6b8cce8067026e` |

Binário sincronizado no worker (10.10.10.2) e verificado por hash.
