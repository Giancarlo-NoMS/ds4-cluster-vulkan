# HANDOFF — Sessão 2026-08-16: do stall da camada 4 ao decode TP funcionando (2026-08-17 00:25)

> **ESTADO FINAL DA SESSÃO (leia primeiro):** o stall determinístico da camada 4
> do líder está **RESOLVIDO E FECHADO COM CAUSA RAIZ** (push-constant
> misaligned no MoE pair). O prefill TP de 43 camadas roda verde com ZERO page
> faults, e o **decode TP roda pela primeira vez** (~12.5-13 t/s ≈ 1.48× o solo)
> com os gates a 0.0-0.1 ms. A saída do par ("Hello mm, , user") ainda diverge
> do solo ("Hmm, the user just said \"") no meio da geração — **a investigar
> amanhã** (drift de ordem de soma vs bug restante) com o harness de logits
> `tests/logits_dump.c` (está pronto; o último run morreu por shutdown do
> usuário durante a cópia do arena). **NADA foi commitado** — os fixes estão no
> working tree (ver §9).

---

## 1. Resumo executivo do dia

| Item | Estado |
|---|---|
| Stall camada 4 (2/2 runs do audit) | **FECHADO** — GPUVM fault por leitura de experts do peer com ponteiro local; causa raiz = push constant misaligned (pad no struct host) |
| Evidência | journalctl do boot anterior (dmesg liberado): TODAS as runs do par terminam com 10-11 page faults + ring gfx timeout 60 s + reset + wedged |
| Prefill TP (43 camadas) | **VERDE** — arrivals 20-30 ms, zero faults (run 5+ com o fix) |
| Decode TP (8 tokens) | **FUNCIONA** — 12.49-12.97 t/s (solo 8.78-8.84), gates 0.0-0.1 ms, 86 gates/token |
| Paridade | 1793/1793 sempre green após cada mudança |
| Output par vs solo | "Hello mm, , user" vs "Hmm, the user just said \"" — 1º token ("H") e 7º ("user") batem; divergência no meio — **ABERTO** |
| Harness de logits | `tests/logits_dump.c` — compara argmax/top5/hash por passo (par vs solo). 2 bugs do harness resolvidos; o 3º run morreu por shutdown |
| Binário atual | md5 **`6c619399e9c9ecafe0ba29ab894d78fd`** (o worker está com ele) |
| Commits | NENHUM — working tree com os fixes (ds4_vulkan.c, ds4_vk_stubs.c, shaders, harness) |

---

## 2. A descoberta da causa raiz do stall (manhã/ tarde)

### 2.1 Forense com dmesg liberado (journalctl -b -1)
- O audit anterior não tinha dmesg e não viu o mecanismo. Com o journalctl do boot
  anterior (`journalctl -k -b -1`), o padrão ficou claro: **TODA run do par
  (runs 16-27 + runs 1-2) termina com**: 10-11 `[gfxhub] page fault` (cliente
  TCP, ring 24, do ds4) → 60-62 s depois `ring gfx_0.0.0 timeout` → `Starting
  ring reset` → `reset succeeded` → `device wedged` → morte do processo.
- Os "stalls de first-touch" das runs 22-27 (camadas 10-16) eram O MESMO
  fenômeno (fault + wedge), sem dmesg não dava para ver.

### 2.2 Run 3 (reprodução com dmesg ao vivo)
- Reproduziu 3/3: submit da camada 4 em t=1380.252 → **faults em t=1380.273
  (21 ms depois)** — o CS falta a página IMEDIATAMENTE, o ring trava com o
  shader engine idle, o watchdog (60 s) + arrival timeout (60 s) matam a run.
- **VAs dos faults fixos entre runs E entre reboots**: 0x0000800216fb8000
  (região A) e 0x0000800243db8000 (região B) — 2 regiões a 0x2CE00000
  (723.4 MiB) de distância, caminhada de 4 KiB em 4 KiB (leitura de tensor).

### 2.3 Mapeamento VA → tensor (gdb)
- `gdb -batch -x /tmp/dump-spans.gdb --args ./ds4 ...` com breakpoint no fim do
  registro do arena (vk_mem.c:569/571) — dump dos spans (host/bytes/addr).
- O arena = 132 spans (um por chunk, ordem de arquivo; VAs ascendentes =
  ordem de arquivo; spans ordenados por host no registry). Os VAs dos faults
  caem EXATAMENTE no fim de 2 spans (a 8.3591 e 9.0603 GiB de offset).
- Casando com o touch log (file_off por chunk) + parse do GGUF (script
  /tmp/gguf_list.py → /tmp/gguf_tensors.txt): **os 2 spans são os slices
  owned (experts 0-152) de `blk.4.ffn_gate_exps.weight` e
  `blk.4.ffn_up_exps.weight`** — o kernel MoE da camada 4 leu experts do PEER
  (ids ≥ 153) com a base local → caminhou ~212 MiB para fora do slice → gap
  não mapeado → fault. O walk continua nos spans vizinhos (mapeados) — o
  "garbage cascade reading a shard gap" das runs 27.

### 2.4 Por que só a camada 4? Por que o worker não faulta?
- O router é replicado (top-6 igual nos 2 nós). Nas camadas 0-3 o top-6 caiu
  todo em 0-152 (range do líder) → sem fault. Na camada 4 o top-6 incluiu
  ids ≥ 153 → o líder leu para fora do slice dele → fault.
- O worker (slice 153-255, 103 experts): ids ≥ 153 são DELE (ok); ids < 153
  (se houvesse) cairiam dentro do slice dele ou em memória mapeada (garbage,
  sem fault). Por isso o worker nunca faulta.

### 2.5 A CAUSA RAIZ — push constant misaligned (FIX 1)
```
Host pair_args_t (ANTES):   ... clamp@96, n_expert@100, pad@104, tp_base@108, tp_count@112 (116 B)
Shaders pair (todos):       ... clamp@96, n_expert@100, tp_base@104, tp_count@108 (112 B)
```
- O `pad` extra do host deslocou tp_base/tp_count em 4 B. O shader lia
  tp_base = pad (0) e tp_count = tp_base do host (0 no líder) →
  `if (pc.tp_count > 0)` FALSO → o skip de experts do peer nunca ativava.
- Para o worker: tp_count (shader) = tp_base do host (153) → ele PULARIA todos
  os ids ≥ 153 (os DELE!) e leria os < 153 como locais (garbage, sem fault).
- **Fix**: removido o `pad` do `pair_args_t` em ds4_vulkan.c (agora 112 B) +
  comentário explicando o alinhamento obrigatório. O `sum_args_t` (sum6) NÃO
  tinha pad (84 B) — por isso os faults eram só nos slices gate/up, nunca no
  down.

### 2.6 Validação do fix
- Run 5 (líder com fix, worker antigo): **prefill 43 camadas VERDE, 0 page
  faults no dmesg** (o grep achou nada). O decode então bateu no stub
  `ds4_gpu_attention_output_q8_tp_tensor` ("decode failed: cuda decode
  failed").

---

## 3. Implementação dos stubs do decode TP (fase 6.4) — FIX 2

O decode `tp_world==2` (path do par, NÃO o path de tiers `cuda_tp_*` que é
multi-GPU local com split hardcoded 128/128) usa:

| Função | O que faz | Estado |
|---|---|---|
| `ds4_gpu_attention_output_q8_tp_tensor` | attn parcial por rank (low dos grupos owned + expand k-window no slot do gate ATTN) | **IMPLEMENTADA** (2 estágios: vk_matvec_q8_0_groups com w offset por group0 + kslice) |
| `ds4_gpu_matmul_q8_0_kslice_tensor` | matvec Q8_0 sobre k-window de cada row (stride full + k_off) | **IMPLEMENTADA** — shader novo `vk_matvec_q8_0_kslice.comp` (clone escalar do vk_matvec_q8_0 com nb_full/k_off_blocks) |
| `ds4_gpu_matmul_quant_kslice_tensor` | roteia Q8_0 → kslice; outros quants recusa (DS4F é Q8_0) | **IMPLEMENTADA** |
| `ds4_gpu_matmul_q8_0_kslice_hc_expand_add_tensor` | kslice + add peer + hc_expand (path tier; barato) | **IMPLEMENTADA** |
| `ds4_gpu_routed_moe_one_owned_tensor` e variantes | NÃO usados pelo par (o decode usa `routed_moe_one_tensor` não-owned com o split do world) | stubs permanecem (mgpu) |
| `matmul_q8_0_kslice_rows_tensor` / `attention_output_low_q8_rows_exact` | path mgpu prefill (tiers) | stubs permanecem |
| logits-half | `matmul_dense_quant_abs` → `ds4_gpu_matmul_quant_tensor` com offset deslocado | JÁ existia ✓ |
| `matmul_f16_pair_compressor_store_tensor` (stub com warning) | BENIGNO — o Metal também retorna 0 (skip) em não-M3/M5; o caller cai no fallback (vk_kv.comp) | nada a fazer |

Stubs removidos de ds4_vk_stubs.c: matmul_q8_0_kslice, matmul_quant_kslice,
attention_output_q8_tp, matmul_q8_0_kslice_hc_expand_add (senão símbolos
duplicados no link).

Shaders novos/alterados: `vk_matvec_q8_0_kslice.comp` (+spv/+spv.h) e os 3
`vk_moe_sum6*.comp` (addend — ver §4). O warm-up de pipelines (63→64) inclui o
kslice.

---

## 4. FIX 3 — addend do sum6 (shared expert) — INÓCUO na prática mas correto

- O Metal: `down_args.tp_addend = (add_in != NULL)` — o kernel down soma
  `add_in[row]` na saída (`out = value + add_in[...]`, moe.metal:6365).
- O Vulkan ignorava o add_in do `routed_moe_one_tensor` (`(void)add_in`).
- Implementado: campo `uint64_t addend` no `sum_args_t` (84→92 B) + nos 3
  shaders sum6 (plain/ab/ls) + condicional no write (`if (pc.addend != 0ul)
  addv = RefF32(pc.addend).v[...]`).
- **Na prática não muda o output atual**: o `tp_fold_ffn` não está ativo
  (keep_ffn_out) — o shared é somado explicitamente (`add_tensor(tp_out,
  shared_out, routed_out)`, ds4.c:25076). O fix fica para quando o fold ligar.

---

## 5. Runs do dia (binários e resultados)

| Run | Líder md5 | Worker | Resultado |
|---|---|---|---|
| run 3 | e239ea8 (velho) | e239ea8 | stall camada 4 + faults capturados ao vivo (dmesg) |
| run 4 | e239ea8 | — | gdb span dump (sem worker) |
| run 5 | f8c40486 (pad fix) | f8c40486-era | **prefill 43 camadas VERDE, 0 faults**; decode falhou no stub attention |
| run 6 | 000aebcd (+kslice) | 000aebcd-era | decode rodou: "Hello mm, , user" 12.97 t/s |
| run 7 | 6c619399 (+addend) | 6c619399 | idem: "Hello mm, , user" 12.49 t/s (addend não mudou nada — fold inativo) |
| harness runs | 6c619399 + /tmp/logits_dump | CLI 6c619399 | (a) NaN (sem wait da rota); (b) "unknown session 0" (session antes do bind); (c) morto por shutdown na cópia |

- Prefill 1.78-1.79 t/s no par: o "1.78" inclui o fallback RDMA→TCP de 5 s no
  gate 2 (problema conhecido §5.3 do handoff anterior — recorrente em TODA
  run; camadas a ~25 ms depois disso).
- Solo de referência (mesmo binário): prefill 9.21 t/s, gen 8.84 t/s, output
  "Hmm, the user just said \"" (tokens 3, 3955, 361, 582, 3778, 924, 3362,
  582 — ver log/solo-steps-2026-08-16.txt).

---

## 6. Harness de logits — tests/logits_dump.c

Objetivo: comparar os logits POR PASSO do par vs solo (o --dump-logits do CLI
só cobre o prefill). Imprime por passo: token argmax, argmax_logit, hash FNV
dos logits, top5.

```
usage: logits_dump <model> <n> <out.txt> <none|leader> [pct]
build: VCFLAGS="-O2 -g -march=native -std=c99 -D_GNU_SOURCE -DDS4_VULKAN_BUILD -I. -Ivulkan"
       cc $VCFLAGS -o /tmp/logits_dump tests/logits_dump.c ds4_gpu_args.o ds4.o \
       ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o ds4_vulkan.o \
       vk_setup.o vk_mem.o vk_pipeline.o ds4_vk_stubs.o -lm -pthread -lvulkan
```

**Bugs do harness resolvidos (IMPORTANTE para não repetir):**
1. (a) Sem o setup TP, o world nunca vira 2 → arena sharded lida com offsets
   full-model → NaN. O harness precisa de `ds4_tp_create` + `ds4_engine_tp_bind`
   (o engine open NÃO inicia o transporte — o CLI faz isso).
2. (b) **A ORDEM: bind ANTES do `ds4_session_create`** — o register da sessão
   (ds4.c:59018) precisa de `e->tp.active`; bind depois → tp_session_id=0 →
   o worker rejeita o SYNC com "tp worker: unknown session 0 for frame 1"
   (foi exatamente o erro do worker em log/worker.log nesta sessão).
   O harness atual já está corrigido (bind antes do create).

Rodadas do harness:
- Solo: `/tmp/logits_dump ds4flash.gguf 8 /tmp/solo-steps.txt none` → OK
  (log/solo-steps-2026-08-16.txt — referência).
- Par: líder com `/tmp/logits_dump ds4flash.gguf 8 /tmp/pair-steps.txt leader 60`
  + worker CLI normal (mesmo binário). O último run morreu na cópia do arena
  (shutdown do usuário) — **o resultado do par ainda não foi coletado**.

---

## 7. Conclusões da sessão

1. **O stall da camada 4 está FECHADO**: era um bug de push constant (pad de 4 B
   no pair_args_t) que desligava o filtro de ownership do MoE — o kernel lia
   experts do peer com a base local e faultava no gap. O watchdog de 60 s e o
   "busy 99% durante a cópia" do audit eram artefatos/coincidências (o busy
   counter é pouco confiável; os faults eram no submit, não na cópia).
2. **O prefill TP completo funciona** (43 camadas, zero faults).
3. **O decode TP funciona** (12.5-13 t/s ≈ 1.48× solo; gates 0.0-0.1 ms).
4. **A divergência do output** ("Hello mm, , user" vs "Hmm, the user just
   said \"") é a próxima questão: pode ser (a) o drift esperado de ordem de
   soma dos parciais TP (o par soma moe0+moe1+shared em kernels/ordens
   diferentes do solo; flips de argmax quando o top-2 é próximo) ou (b) um
   bug restante no decode TP (attention_output_q8_tp — layout dos heads —
   ou o merge dos logits-half). O harness responde isso com os logits por
   passo (diff > ~1e-4 rel = bug).
5. O `--debug-hash N` do CLI (cross-node hidden-state hash, ds4_tp) não foi
   usado ainda — usar nas próximas runs de validação.

---

## 8. Próximos passos (ordem sugerida)

1. **Coletar o resultado do harness no par** (o run morreu por shutdown):
   - Rebuild: `make vulkan` (se o tree mudou) + build do harness (§6).
   - Líder: `/tmp/logits_dump ds4flash.gguf 8 /tmp/pair-steps.txt leader 60`
   - Worker: CLI normal (binário md5 6c619399 em AMBOS — conferir o md5 do
     worker antes).
   - Comparar com log/solo-steps-2026-08-16.txt: argmax/top5/hash por passo.
   - Se os logits do passo 1+ diferirem > ~1e-4 rel → bug no decode TP
     (suspeitos: (i) attention_output_q8_tp — conferir o layout dos heads
     por rank e os offsets de out_a/out_b; (ii) o merge dos logits-half —
     conferir se o worker envia e o líder recebe na ordem certa; (iii) o
     kslice do shared expert). Se ≤ ~1e-6 → drift documentado (igual ao
     drift CPU↔GPU do audit) — aceitar com o gate local-golden.
2. **Medir o scaling real** (plan §6.5): prefill 1024 + decode 100+ tokens,
   `--debug-hash 10`, alvos: decode ≥1.5× solo, prefill ≥1.8×, gate overhead
   <2% (medir, não chutar). Rodar com DS4_TP_GATE_TRACE=1 e o monitor.
3. **Pendências conhecidas** (não bloqueiam):
   - Fallback RDMA→TCP de 5 s no gate 2 de TODA run (§5.3): `ethtool -S
     enp1s0f0np0 | grep -i pfc` nos 2 nós — decidir UC vs TCP-only.
   - O usuário "nerfou" a memória do worker para 6800 MT/s (8700G+8000 vs
     8600G+7200) — reverter quando quiser; não afeta o bug.
4. **Commitar** (nada foi commitado): ds4_vulkan.c (pad fix + kslice + addend),
   vulkan/ds4_vk_stubs.c, vulkan/shaders/vk_matvec_q8_0_kslice.comp (+spv),
   vulkan/shaders/vk_moe_sum6*.comp (+spv), tests/logits_dump.c, docs
   (este handoff + atualizar AUDIT/HANDOFF anteriores).
5. **Escrever o AUDIT da sessão** (AUDIT-2026-08-16-fase6-layer4-stall → novo
   AUDIT fechando o stall com a causa raiz + o decode TP).

---

## 9. Estado do repo/binários (fim da sessão)

- HEAD: `5f2407d` (docs+test da sessão anterior). **Nada commitado hoje**.
- Working tree modificado:
  - `ds4_vulkan.c` — fix do pad (pair_args_t 112 B) + kslice/attention TP/
    hc_expand_add + addend do sum6 + warm-up com o kslice
  - `vulkan/ds4_vk_stubs.c` — 4 stubs removidos (kslice, quant_kslice,
    attention_output_q8_tp, kslice_hc_expand_add)
  - `vulkan/shaders/vk_matvec_q8_0_kslice.comp` (+ spv/ + spv.h) — NOVO
  - `vulkan/shaders/vk_moe_sum6.comp`, `vk_moe_sum6_ab.comp`,
    `vk_moe_sum6_ls.comp` (+ spv) — campo addend
  - `tests/logits_dump.c` — NOVO (harness; cópia de /tmp)
- Binário local `ds4`: md5 **`6c619399e9c9ecafe0ba29ab894d78fd`** (o worker
  está com ele — CONFERIR o md5 no worker antes de qualquer run).
- Histórico de md5 do dia: e239ea8 (início) → f8c40486 (pad) → 000aebcd
  (kslice) → 6c619399 (addend, atual).
- Logs preservados em `log/`:
  - `worker.log` — worker da última tentativa do harness ("unknown session 0"
    — o bug (b) do §6; o worker em si estava OK)
  - `worker7.log` — worker da run 7 (decode "Hello mm, user")
  - `solo-steps-2026-08-16.txt` — referência solo (8 passos, tokens/top5/hash)
  - `solo-ref-2026-08-16.log` — run solo completa (texto + t/s)
  - `pair-harness-2026-08-16.log` — último run do harness (morto na cópia)
  - `leader-harness-run.log` — leader.log da última tentativa (sobrescrito)
- /tmp (PODE SER LIMPO NO REBOOT — o essencial foi copiado para log/ e tests/):
  - /tmp/logits_dump (binário do harness), /tmp/run-harness.sh (wrapper),
    /tmp/dump-spans.gdb / dump-spans2.gdb / dump-layer4.gdb (gdb dumps),
    /tmp/gguf_list.py, /tmp/gguf_tensors.txt (parse do GGUF),
    /tmp/solo-steps.txt / pair-steps.txt, /tmp/monitor-pair.sh,
    /tmp/dmesg-run*.log (dmesg ao vivo das runs).
- Testes verdes ao fim: parity 1793/1793 (após TODAS as mudanças).

## 10. Comandos úteis (amanhã)

```bash
# líder (harness de logits — PRECISA do worker CLI com o MESMO binário)
cd /home/terminator/ds4 && rm -f /tmp/pair-steps.txt && nohup /tmp/logits_dump \
  ds4flash.gguf 8 /tmp/pair-steps.txt leader 60 > /tmp/pair-harness.log 2>&1 &
# worker (CLI normal, binário md5 6c619399...)
DS4_TP_GATE_TRACE=1 nohup ./ds4 --cuda --role worker --coordinator 10.10.10.1 50052 \
  --tensor-parallel --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -c 512 > /tmp/worker.log 2>&1 &
# comparar
diff <(awk '{print $1,$2,$3,$4}' /tmp/solo-steps.txt) <(awk '{print $1,$2,$3,$4}' /tmp/pair-steps.txt)
# run completa com debug-hash (cross-node hash) + trace
DS4_TP_GATE_TRACE=1 ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 60 \
  --debug-hash 10 -m ds4flash.gguf -p "Hello there" -n 8 --seed 42 -c 512
```
