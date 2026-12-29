# HANDOFF — 2026-09-11 — Qwen TP-EP: auditoria saturada, fix do CLI greedy e lockstep do QSA batched

Status: **correção de produção promovida (CLI) + diagnóstico do TP-EP; nenhuma
alteração no caminho TP.**

- Auditoria completa e revisada:
  [AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md](../audits/AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md)
  (registro normativo em `plan_qwen.md` §143.19).
- Artefatos: `docs/handoffs/artifacts/qwen-tp-ep-audit-20260911/`.

## 1. Resultado principal (binário `7bdc4922…`)

Prompt story truncado para 2012 tokens, ctx 4096, N=32, RDMA estrito:

| config | prefill t/s | generation t/s |
|---|---:|---:|
| world=1 (CLI corrigido / bench) | 24,95 / 25,04 | **14,85 / 14,86** |
| TP-EP p50/p50, QSA batched on | falha por desync | — |
| TP-EP p50/p50, `DS4_QWEN_QSA_BATCHED=0` | 18,53 / 18,57 | **12,50 / 12,25** |
| TP-EP p75/p25, `DS4_QWEN_QSA_BATCHED=0` | 15,81 | **8,98** |

**O TP-EP atual é 0,84× do single-node honesto no p50 e 0,60× no p75.**
A matriz ENSO anterior (world=1 10,95; TP p50 13,37) era artefato de prompt
curto + harness antigo; não usar como ganho.

## 2. Fix de produção — CLI greedy Qwen (promovido)

- `ds4_cli.c`: nos laços de geração raw e chat, `have_greedy_next` era
  declarado e nunca setado; com o Qwen forçado ao caminho de sessão, cada
  token greedy a `--temp 0` chamava `ds4_session_sample` →
  `qwen_vulkan_executor_read_logits` (1 MB de logits + sampling no host).
- Agora, quando `greedy_argmax && ds4_engine_is_qwen4exp(engine)`, o token
  vem do device argmax (`ds4_session_argmax`) após cada `ds4_session_eval`,
  inclusive na inicialização antes do laço. Outros backends inalterados.
- Witness: texto ENSO byte-idêntico ao binário anterior; CLI story2k 14,85
  vs bench 14,86.
- Rollback: reverter o diff de `ds4_cli.c` (volta ao sampling/readback).

## 3. B10 — QSA batched de prefill quebra o lockstep

- Com o caminho batched (default), o prefill longo deriva entre os ranks:
  IDs top-10 iguais, digest de pesos divergente (deriva de ULP). Desync
  observado nos gates 864 e 5586 (posição não-determinística).
- Com `DS4_QWEN_QSA_BATCHED=0`, 3/3 prefills de 2012 tokens completaram sem
  desync (18,5 t/s com 2012 tokens); não há medição limpa do batched-on
  no mesmo workload.
- Correção imediata recomendada: gate `!ds4_gpu_tp_is_active()` em
  `qwen_vulkan_qsa_batched_enabled` (`ds4.c:62772`). Definitiva: achar a
  ordem não-determinística (shaders QSA não usam `atomicAdd`; suspeita de
  barreira/`nobarrier` ou ordem de redução).
- Alternativa de contrato: o digest pode hashear IDs (semântica) e não os
  bits dos pesos, conforme a tolerância da §143.5 — decidir depois de
  entender a deriva.

## 4. Incidente do nó 2

Primeira tentativa de prefill longo (15:14) travou o nó 2 silenciosamente
(sem oops/OOM/GPU fault no journal do boot anterior; log do worker em tmpfs
perdido). Após o reboot, 6+ execuções com monitor de memória de 2 s:
`MemAvailable` nunca abaixo de 19,4 GiB, sem crash. O líder ficou pendurado
29 min após a falha do gate com o worker morto (B9: adicionar deadline no
abort). Hipótese: wedge de GPU/driver UMA, não OOM.

## 5. Próximos passos

1. P0: router/select ownership-aware no device + fast gate do prefill +
   QSA batched off no TP. Gate: TP p50 ≥ 14,85 no story 2000.
2. P1/P2: merge assíncrono no grouped, overlap do shared, cap de prefill.
3. v2 (autorizado): divisão do denso só depois de P0 (teto 1,4–1,6×).
4. Repetir o smoke DeepSeek p65/p35 antes de fechar qualquer promoção.

## 6. Reprodução

```sh
ART=docs/handoffs/artifacts/qwen-tp-ep-audit-20260911
# TP saturado determinístico (QSA off):
PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  TPENV="DS4_QWEN_QSA_BATCHED=0" \
  "$ART/run_tp_rep3.sh" tp-p50-story2k-qsaoff "$ART/ld.log" "$ART/wk.log" --transport rdma
# world=1 honesto:
./ds4 --vulkan --raw -m <Q2-00001.gguf> --prompt-file /tmp/story2k.txt \
  -c 4096 -n 32 --temp 0 --seed 42
# bench:
./ds4-bench -m <Q2-00001.gguf> --prompt-file /tmp/story2k.txt \
  --ctx-start 2000 --ctx-max 2000 --gen-tokens 32
```

---

## 7. Atualização — P0.1 device select promovido (mesma sessão)

Implementado e promovido como default do TP:

- select ownership-aware nos shaders (`expert_base`/`expert_count`, ids
  locais + sentinel, peso 0 para remoto); `expert_count == 0` mantém o
  contrato global.
- M=1 e prefill agrupado do TP usam o select no device (sem readback e sem
  top-k no host); o bridge host antigo fica atrás de
  `DS4_QWEN_TP_EXACT_ROUTE_DIGEST=1` (política de digest registrada no
  audit §12).
- QSA batched desligado quando TP está ativo (B10).

Evidência:

| gate | resultado |
|---|---|
| ilha select global (`DS4_VK_QWEN_ROUTER_BATCH_ONLY=1`) | 34/0 |
| ilha chain global (`DS4_VK_QWEN_MOE_BATCH_ONLY=1`) | 15480/0 |
| ilha remap ownership (`DS4_VK_QWEN_ROUTER_OWNED_ONLY=1`) | 28/0 |
| ENSO TP exato × device | texto byte-idêntico |
| story2k p50 exato | prefill 18,55 / gen 12,75 |
| **story2k p50 device (default)** | **prefill 20,07–22,43 / gen 13,87–14,23** |

Single-node honesto: 14,85. Gap caiu de 16% para ~4-7%.

**Incidente do cap 128:** `DS4_QWEN_VULKAN_PREFILL_CHUNK=128` disparou
`VK_ERROR_DEVICE_LOST` no worker (ring `gfx_0.0.0` timeout, reset
automático; sem OOM). Com o QSA token-wise, um chunk de 128 rows multiplica
os dispatches de QSA dentro do command buffer; o single-node evita via QSA
batched + segmentação (desligada no TP). **Manter cap 16**; P4 bloqueado
por B10.

Próximo: reduzir o wait por camada (P1) e o fast gate do prefill (P0.2).

---

## 8. Atualização — P0.2 fast gate do prefill (promovido) e P1a rejeitado

- Fast gate generalizado para payload de prefill (stride por rows, teto de
  1 MiB, byte_len exato por gate). story70: **288/288 gates fast**, sem
  desync. story2k N=32: prefill 18,56/20,06 e generation **14,11/14,37**;
  gap para o single-node (14,85) em ~3%.
- Bug corrigido no caminho: o grouped device-select estava sem o exchange
  (restaurado; ENSO exato × default byte-idêntico).
- **P1a (async merge no grouped) rejeitado**: o primeiro prefill longo
  travou o nó 2 aos 640/2012 tokens. Revertido; o merge síncrono fica.
- Binário estável `c946c556c2091c4b`; o worker está offline e precisa de
  reboot físico. Próxima sessão: ler o journal do boot anterior
  (amdgpu/gpuvm por volta de 17:12–17:15) antes de retomar.

---

## 9. Terceiro hang do worker e endurecimento do harness (17:27)

O nó 2 voltou após reboot e a verificação do binário estável `c946c556…`
rodou o story2k uma vez (prefill 19,69 / gen 11,30, EOG em 5 tokens). O
worker saiu limpo (`tp worker: leader finished`, 17:26:53) e o run seguinte
subiu 19 s depois; o nó travou antes do SSH responder (último
`MemAvailable` 19,5 GiB; sem nenhuma mensagem de kernel no journal).

Três hangs no total no dia: (1) chunk 2 do prefill com QSA batched, (2)
prefill longo com merge assíncrono, (3) **entre runs**, no relançamento
enquanto a memória do Vulkan/TTM drenava. O #3 não foi durante o compute e
aponta para o dreno como gatilho.

`run_tp_rep3.sh` agora espera piso de memória nos dois nós antes de subir o
par (60 GiB no líder, 38 GiB no worker). Recomendação: power-cycle completo
do nó 2, checar temperatura/firmware do amdgpu e retomar só com prefills
curtos (70/256 tokens); não repetir o prefill de 2012 tokens no TP até a
causa ser isolada.

---

## 10. Pós power-cycle: escalada e o "segundo ciclo longo"

Com o binário estável `c946c556…` e pisos de memória: ENSO ok
(16,40 t/s), story70 ok (15,98), story1k ok (13,81), story2k #1 ok
(**14,20 t/s**) e story2k #2 **travou o worker no chunk 12** com o fast
gate expirando em seq 529 (`timeout waiting Qwen fast RDMA gate`), sem
`SSH_FAIL` no monitor e com 19 GB disponíveis no worker. Ou seja: o
primeiro ciclo longo por boot passa; o segundo trava em pleno prefill.

Próximos diagnósticos (não repetir o ciclo 2 sem instrumentação):
`mem_info_gtt_used`/`vram_used` por run, temperatura/clocks,
`DS4_QWEN_RDMA_FAST_GATE=0` no segundo ciclo e `dmesg -w` do worker
transmitido ao líder. Detalhes no audit §13.5.

---

## 11. Pós-ajustes da máquina: matriz completa verde

Após ajustes do usuário no worker, a escalada completa passou, incluindo o
**segundo** ciclo de 2012 tokens que travava:

- ENSO 16,06 / story70 18,01 / story1k 16,65 (generation t/s);
- story2k ×5: 14,31 / 14,51 / 14,43 / 14,40 / 14,12 (prefill ~20,0);
- GTT pico 25,7 GiB → 60,9 MB no fim (sem leak), temp máx 62 °C,
  `dmesg -w` sem faults, worker online;
- ENSO N=128: TP **14,69** vs single-node **12,30** (+19%);
- ENSO exato × device byte-idêntico; RDMA × TCP N=128 byte-idêntico.

O TP-EP passou de 0,84× para 0,97× (saturado) e 1,19× (ENSO). Falta ~3% no
story2k para o gate formal `>= 14,85`; o prefill segue ~20% atrás por causa
do QSA token-wise (B10). P1a rejeitado; P1b e P4 pendentes.

---

## 12. Reteste do async e prontidão para o denso

O async no grouped foi reaplicado pós-ajustes da máquina (`f07b8198…`) e
passou **5/5** story2k (geração 14,00–14,47, mediana 14,24) + ENSO N=128
(**14,99**), sem faults e com o worker estável. A conclusão anterior de que
o async era o gatilho do hang estava **errada** — era instabilidade da
máquina. Async promovido (`DS4_QWEN_ASYNC_MERGE=0` é o rollback).

Orçamento para a divisão do denso (audit §14): o overhead atual é
~0,21 ms/camada; a v2 deve usar **uma redução combinada por camada**, começar
pelo split de vocabulário do output head (sem gate novo) e seguir por
shared → QSA/GDN → HC.
