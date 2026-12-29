# HANDOFF — 2026-09-11 — Qwen TP-EP v2: output head com split de vocabulário

Status: **código completo (opt-in), gate de ilha verde, par validado em ENSO
(byte-idêntico) e story2k; campanha interrompida por falha de hardware no
worker (NIC mlx5 / resets).** O default `DS4_QWEN_TP_VOCAB_SPLIT=0` segue
byte-idêntico ao caminho v1.

- Plano normativo: `plan_qwen.md` §143.19 e audit §15
  ([AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md](../audits/AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md)).
- Artefatos desta sessão: `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/`.

## 1. O que foi implementado

Opt-in `DS4_QWEN_TP_VOCAB_SPLIT=1` (default 0; precisa ser igual nos dois
ranks — o hello compara `vocab_split` e aborta se divergir). Com o split:

- rank 0 calcula as linhas `[0, n_vocab/2)` do `output.weight` Q4_K
  `[2560, 248320]` e rank 1 as linhas `[n_vocab/2, n_vocab)`;
- o caminho **greedy troca 8 bytes** (`{int32 índice global, float valor}`),
  nunca half-logits: cada rank faz o argmax local na sua metade e o
  coordenador funde os dois candidatos;
- sampling/logprobs/save buscam a metade do peer **lazy**: um novo frame
  `DS4_TP_FRAME_LOGITS_REQUEST` é enviado só quando `read_logits()` é de
  fato chamado, e o worker responde com o frame `DS4_TP_FRAME_LOGITS`
  (o mesmo half do DeepSeek). Nenhum tráfego de logits no caminho greedy;
- a arena do modelo passa a mapear só a metade do rank (map slice do output).

### 1.1 Decisões de desenho (revisão do plano §15)

1. **Greedy = 8 bytes, não half-logits.** O plano original previa enviar
   0,5 MB/token de logits; medido o custo evitado (materialização no device
   + readback + control socket) e implementado o exchange de 8 bytes. O
   sampling continua exato porque o vetor completo é montado sob demanda.
2. **Tie-break explícito.** `ds4_tp_argmax_merge_half()` resolve empate para
   o rank 0, isto é, o menor índice global — idêntico ao argmax cheio
   (shader `vk_argmax`: `subgroupMin` de `(index,lane)`; host: varredura
   com `>`). Coberto por gate com empate exato entre as metades.
3. **Arena recalculada.** `output.weight` Q4_K tem
   248320 × 1440 B = 341,0 MiB; a metade é 170,5 MiB. Medido no par:
   25,16 → **24,99 GiB por rank** (delta 0,17 GiB ≈ 174 MiB/rank) — o
   "0,64 GiB" do plano estava ~2× errado.

### 1.2 Pontos de código

- `ds4_tp.h`: `DS4_TP_FRAME_LOGITS_REQUEST`/`DS4_TP_FRAME_ARGMAX`,
  `ds4_tp_argmax_merge_half()` (linha ~233), protótipos de send/recv e
  `ds4_tp_qwen_vocab_split_requested()`.
- `ds4_tp.c:799` env helper; `:3673` send/recv argmax; `:3694` request de
  logits; `:133` hello aceita `vocab_split <= 1` para Qwen; `:3893`
  identidade do worker; `:3987` handler do `LOGITS_REQUEST`;
  `:3859` dispatch do pós-sync.
- `ds4.c`: `qwen_vulkan_output_half_view()` (`:64716`); executor M=1
  (`~:64911`) e batch (`~:65351`) com view/argmax local/valor; branch lazy
  em `qwen_vulkan_executor_read_logits` (`:65714`); merge no
  `ds4_session_eval_probe_tp` (`~:80145`) e no `ds4_session_sync`;
  helpers `ds4_session_qwen_tp_send_argmax`/`_send_logits_half`/
  `ds4_session_tp_worker_send_logits` (`:65775`/`:65810`/`:65794`);
  slice do output em `qwen4exp_model_map_sharded_spans` (`:8254`, call
  site `:74972`); `e->tp.vocab_split` por família/env no bind.
- `ds4_cli.c:2399`: identidade do líder usa o mesmo helper.
- `tests/test_vulkan_parity.c`: gate `DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1`.

## 2. Evidência

Binários:
- par validado funcionalmente: `8a1b37b80cae963d…` (build sem debug logging);
- build final da sessão: `7b3ac60519a4b2b5ad2fdcc9…` (só difere do validado
  pelo allowlist dos envs novos e pelo debug gated por
  `DS4_QWEN_TP_VOCAB_SPLIT_DEBUG`; o gate de ilha foi repetido nele);
- `tests/test_vulkan_parity`: `c42bd4b2d34505f2…`.

### 2.1 Ilha (líder, 780M)

```
DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1 ./tests/test_vulkan_parity
→ 30 checks, 0 failures
```

- matvec da meia-matriz **bit-idêntico** às linhas correspondentes do
  matmul cheio (as duas metades, `memcmp` == 0);
- `ds4_gpu_argmax_tensor` local + merge == argmax cheio, incluindo empate
  exato `7.25 == 7.25` entre as metades (vence o menor índice);
- gates existentes sem regressão: router batch 34/0, MoE batch 15480/0,
  router owned 28/0.

### 2.2 Par (RDMA, p50/p50, ctx 4096, binário `8a1b37b8…`)

| run | prefill t/s | generation t/s | obs |
|---|---:|---:|---|
| split=1 ENSO N=32 (`v2h`) | 15,19 | **14,69** | rc=0 |
| split=0 ENSO N=32 (`v2h`) | 17,91 | **15,52** | rc=0, ruído |
| split=1 story2k 2012 tok (`v2h`) | 18,94 | **14,49** | rc=0, 5 tokens até EOG |
| split=0 story2k (`v2h`) | — | — | falhou na RDMA (NIC), abortado |
| split=1 ENSO N=32 (`v2f`/`v2g`) | 15,35 | 14,57 | rc=0 |
| split=0 ENSO N=32 (`v2`, primeira) | 15,41 | 13,46 | rc=0 |

**Byte-identidade:** ENSO split=0 × split=1 com stdout/stderr separados
(`run_tp_rep3_v2s.sh`) deu `cmp` limpo — streams greedy idênticos. O harness
normal (stdout+stderr no mesmo log) foi usado nos números de t/s.

**Arena** (`Vulkan model arena spans`): split=0 25,16 GiB / 146 ranges;
split=1 24,99 GiB / 147 (líder) e 146 (worker).

### 2.3 Onde a campanha parou (hardware do worker)

Depois dos runs bem-sucedidos acima, o worker degradou:

- **NIC mlx5 `rocep1s0f0` intermitente**: `RX timeout`, `Failed to get min
  RX wqes`, `NETDEV WATCHDOG: transmit queue 0 timed out` (a cada ~16 s,
  inclusive parado) e SSH caindo ("No route to host"/timeout) **com a
  máquina de pé** (boot id inalterado).
- **Hang no bring-up do TP**: líder e worker param em `worker/leader
  connected, transport=rdma`, antes de `tensor parallelism bound` e antes
  de qualquer código do split rodar (sem linhas `ds4-split:`). É o registro
  do slab / MR no mlx5 (`ds4_tp_attach_slab` / `ds4_gpu_tp_init`).
- Com o NIC nesse estado, o primeiro gate falha com
  `timeout draining RDMA receive window (0/16)` e cai para TCP
  (`RDMA disabled for the session`); no story2k o batch exchange TCP também
  falhou (`routed batch exchange failed at layer 0 (rows=5)`).
- **Resets anteriores** (20:35–20:46): `clocksource: Watchdog remote CPU
  read timed out` em todos os boots, sem oops/amdgpu/OOM/MCE; os boots
  duraram 1–3 min. Depois de um power-cycle completo a máquina ficou de
  pé, mas a NIC continuou falhando.

Conclusão: o bloqueio é a NIC/energia do nó 2; o split não executa nesse
ponto. O worker precisa de power-cycle/reload da mlx5
(`modprobe -r mlx5_ib mlx5_core && modprobe mlx5_core`) ou do caminho
alternativo pela Realtek 192.168.0.0/24 com `--transport tcp`.

## 3. Gates pendentes

1. Repetir o A/B ENSO+story2k **com o binário final** `7b3ac605…` (par
   saudável) e fechar a byte-identidade do story2k (o split=0 falhou por
   NIC).
2. 5 repetições de story2k split=1 estáveis (o worker resetava antes de
   completar a série).
3. Cross-check TCP (`--transport tcp`) além do RDMA (o fallback TCP parcial
   já apareceu nos logs, mas sem run limpo).
4. Medir o ganho do output stage (trace / t/s com N alto) e o gate de
   promoção do v1 (`>= 14,85` no story2k).
5. Smoke DeepSeek p65/p35 (binário DeepSeek separado) antes de qualquer
   promoção.
6. Validar sampling com o split: `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`
   e `ds4_session_sample`/`top_logprobs` (devem disparar o
   `LOGITS_REQUEST` uma vez por token e reconstruir o vetor).

## 4. Reprodução

```sh
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911
# ilha
DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1 ./tests/test_vulkan_parity

# par, greedy byte-idêntico (stdout separado em .stdout)
PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  TPENV="DS4_QWEN_TP_VOCAB_SPLIT=1" \
  "$ART/run_tp_rep3_v2s.sh" v2-split1-story2k "$ART/l.log" "$ART/w.log" --transport rdma
PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  TPENV="DS4_QWEN_TP_VOCAB_SPLIT=0" \
  "$ART/run_tp_rep3_v2s.sh" v2-split0-story2k "$ART/l0.log" "$ART/w0.log" --transport rdma
cmp "${ART}/l.stdout" "${ART}/l0.stdout" && echo BYTE-IDENTICAL

# debug do exchange (gated)
TPENV="DS4_QWEN_TP_VOCAB_SPLIT=1 DS4_QWEN_TP_VOCAB_SPLIT_DEBUG=1" ...
```

Notas de segurança do harness: `run_tp_rep3_v2.sh`/`_v2s.sh` escrevem o log
do worker em `/home/giancarlo/qwen-tp-v2-worker.log` (disco, sobrevive a
reboot; o `_v2s` separa stdout do líder em `.stdout`). O piso de memória
(60/38 GiB) e o cap de 900 s seguem os originais.

## 5. Rollback

`DS4_QWEN_TP_VOCAB_SPLIT=0` (ou ausente) restaura identidade, mapa cheio e
executor v1 sem recompilar; os frames novos não são emitidos.

## 6. Próximo item da v2

Se o split do output fechar os gates: shared expert com **uma única redução
combinada por camada** (QSA + GDN + shared no mesmo payload), conforme o
orçamento de 0,05–0,2 ms/camada do audit §14.
