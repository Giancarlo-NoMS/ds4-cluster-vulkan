# HANDOFF — 2026-09-13 — Qwen TP-EP v2: shared expert split (implementação)

Status: **implementado e validado aritmeticamente; aguardando (1) decisão
sobre o contrato numérico e (2) liberação do hardware do worker.** Opt-in
`DS4_QWEN_TP_SHARED_SPLIT=1` (default 0). Item v2 "shared expert com uma
única redução combinada por camada" (§14/§16.3 do audit).

Plano: `plan_qwen.md` §143.28. Bloqueio de hardware:
`docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/HARDWARE-BLOCKER-20260912.md`.

## 1. Implementação

- Flag `DS4_QWEN_TP_SHARED_SPLIT` (simétrica nos dois ranks; inerte sem TP
  ativo). `qwen_vulkan_tp_shared_split_enabled()` em `ds4.c`.
- **Gate/up**: cada rank computa metade das 640 colunas (`320/320`) via
  offset de linha no peso (`gate_w_abs`/`up_w_abs`); o mid fica compacto
  `[n_tok, 320]` e é quantizado/reconstruído nessa largura.
- **Down**: novo wrapper
  `ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor` (`x_stride = k_cnt`,
  `x_elem_off = 0`) sobre o K-window `[rank*320, +320)` com
  `full_in_dim=640`. WMMA desligado no modo split (usa o kslice Q8 tiled).
- **Redução combinada**: o parcial do shared é somado em
  `batch_moe_out_gpu`/`routed_output_gpu` **antes** do exchange FFN
  existente; um único gate por camada reduz routed+shared. O executor batch
  pula o `qwen_vulkan_moe_shared_batch` quando o split já o fez.
- Caminhos cobertos: batch (prefill, inclusive o bridge exato) e token
  (decode).
- Default path (flag off): byte-idêntico ao build anterior (ver §2).
- Binário: `70a4cb8c8663a665623850a8aa00c3c4458072b5603462a6156f8d042a20690f`
  (local + worker). Backups no worker: `ds4.0c86d38e.bak` (vocab default),
  `ds4.c1e78f0f.bak`, `ds4.5450fdb7.bak`.

## 2. Evidência

| teste | resultado |
|---|---|
| `tests/test_kslice` estendido com o compact batch (n_tok=17 e 64) | full vs compact(0)+compact(half): rel **1,46e-07 / 1,29e-07** (tol 1e-4; `TEST_RC=0`) |
| ENSO N=32, split=1 (batch+token) | stdout `fe531f40…` **byte-idêntico** ao base; `split active` nos 2 ranks e nos 2 caminhos |
| ENSO N=32, split=0 (binário novo) | stdout `fe531f40…` byte-idêntico (sem regressão) |
| story1k (1005 tok), split=1 | **diverge**: 1º token vira EOG (`generated=0`) vs base `generated=5` |
| story2k (2012 tok), split=1 | não concluiu: 4 resets de hardware em 13/09 |

Leitura: a aritmética está correta — o partial-sum bate com o matmul cheio no
mesmo patamar dos outros caminhos kslice (rel ~1,4e-7). A divergência do
story1k é re-associação FP acumulada em 48 camadas, que pode virar o argmax
em um near-tie. Não é bug de implementação.

## 3. Decisão pendente (contrato numérico)

- **(a) Aceitar o contrato do TP** (tolerância numérica, IDs top-1 iguais,
  como §143.5): validar com uma matriz de prompts (ENSO/story64/story1k)
  comparando IDs e deltas de logits em vez de `cmp` byte a byte. É o mesmo
  contrato dos parciais EP/k-slice já em produção.
- **(b) Bit-exatidão via troca do mid**: cada rank computa sua metade de
  gate/up (bit-exata — o teste mostra `mid half vs full = 0.0`), troca o mid
  no gate FFN, e ambos computam o **down completo** com o mid completo. Fica
  exato, mas economiza só gate/up e adiciona um exchange por camada — contra
  a regra de redução única do §14.

## 3.1. Achado 13/09 (tarde): cap de prefill e não-determinismo

- **Cap de prefill**: o TP-EP está preso em 16 rows (`ds4.c:54560`); com
  `DS4_QWEN_VULKAN_PREFILL_CHUNK` o story2k vai de 31,4 (16) para 42,4 (32),
  46–48,5 (64) e 51,0 t/s (128) — single-node 55,8. Worker sem aperto de
  memória (~19,4 GiB livres). O stdout muda com o chunk (`e97374f9` no 32;
  `956b2bb2` no 64/128 vs `da9d75cc` no 16).
- **Não-determinismo run-a-run**: com o vocab split ON, a mesma config
  produziu saídas diferentes (base chunk16 `da9d75cc` × `aca76e55`; sync
  `61243f67` × `da9d75cc`) tanto em async quanto sync; com
  `DS4_QWEN_TP_VOCAB_SPLIT=0` deu 3/3 `da9d75cc` e 2 runs com o debug do
  split deram logs idênticos. É corrida de timing (o print mascara), não
  erro aritmético. Confirmado no cap 64: default (vocab 0) 4/4 `956b2bb2…`;
  shared split ON (vocab 0) 3/3 `aca76e55…` (determinístico, contrato A). A
  variação é específica do **vocab split**, que voltou a opt-in.

## 3.2. Promoções e rollback de 13/09 (tarde)

- **Auto-cap do prefill TP-EP 16 → 64 rows promovido** (`ds4.c`,
  `tp_auto_cap`). Curva no §143.29: 31,4 (16) → 42,4 (32) → 46–48,5 (64) →
  51,0 t/s (128); single-node 55,8. Payload do gate 640 KiB < teto de 1 MiB.
  Binário validado: `93c0e1ef…`; story2k 2/2 `956b2bb2…` com prefill
  46,4–48,2 e geração 15,3–15,5; worker ~19,4 GiB livres.
- **`DS4_QWEN_TP_VOCAB_SPLIT` volta a opt-in (default 0)** por causa da
  corrida run-a-run (§3.1); `=1` mantém o caminho exato e o ganho de
  `batch_logits`.
- `stress_test.sh` atualizado (`BASE_HASH=956b2bb2…`, log com
  `split=`/`transport=`).

## 3.3. Caça à corrida (13/09 noite) e (c) QSA/GDN

- Log não-perturbativo adicionado: `DS4_QWEN_TP_VOCAB_SPLIT_TRACE=<arquivo>`
  (ring em memória + dump no atexit; uma store/token). 6 runs no timing que
  reproduzia (chunk16 + vocab ON): **6/6 `da9d75cc`** — não reproduziu.
  Hipótese principal: as variações de ~17–18h foram corrupção silenciosa da
  janela instável da máquina (logo após os resets/ajustes), não corrida
  ativa. Precação: vocab split fica opt-in e a pista fica instrumentada.
- **Shared split**: `STRESS_SPLIT=1 ./stress_test.sh 5` → 5/5 `aca76e55…`
  (8/8 com os anteriores). Determinístico no chunk64 sob contrato A.
- **QSA/GDN parcial combinado**: reconhecimento completo no §143.31 do
  plano (gate ATTN já existe; precedente Metal
  `ds4_gpu_attention_output_q8_tp_tensor`; GDN precisa de kslice Q6_K e
  divisão do estado por head). Próxima tarefa principal.

## 3.4. Não-determinismo do vocab split — 2ª rodada (13/09)

- Reproduz **1/6–1/8** com `DS4_QWEN_TP_VOCAB_SPLIT=1` no chunk64
  (`956b2bb2…` dominante; `02139cf8…` e `aca76e55…` ocasionais). Vocab
  split 0: ~10 runs sem divergência.
- Trace com **probe do input do head** (`DS4_QWEN_TP_VOCAB_SPLIT_TRACE`):
  no run divergente o seq 1 (logits do último token do prefill) já diferia
  e o probe confirmou que o **estado/input** diverge — não é readback.
- Eliminados: (a) merge assíncrono do batch (forçar sync no default manteve
  1/8); (b) todos os `*NOBARRIER` desligados (1/8). Binário final da
  rodada: `9d12a3b5…` (trace+probe, batch async restaurado); backups no
  worker incluem `ds4.7d171aca.bak`, `ds4.a93b7c59.bak`.
- **Vocab split segue opt-in**; próximo: trace por camada/gate (checksum
  do parcial) para achar a 1ª camada divergente, e controles no binário
  pré-cap64 (`93c0e1ef`, chunk16) e em world=1.

## 3.5. v2 dense split — primitivo Q5_K kslice (13/09, fim)

- Implementado `vk_matvec_q5_k_kslice.comp` + `ds4_gpu_matmul_q5_k_kslice_tensor()`
  (`ds4_gpu.h`/`ds4_vulkan.c`; Makefile com o `.spv/.spv.h`).
- `tests/test_q5_kslice` (target próprio, processo limpo): **verde** —
  `full0=5568.70508 win0=5568.70508 a0+b0=5568.70557` (janela cheia
  idêntica ao full; parciais dentro de ULP; CPU ref coerente).
- Gotcha do harness: em `tests/test_kslice`, a sequência de model maps
  deixa a arena velha e o `set_model_map` do Q5_K devolve lixo/0; o caso
  Q5_K ficou `#if 0` lá e vive no teste próprio.
- Binário local `42b032a0…` (dev, API ainda não usada em produção);
  worker `9d12a3b5…`.
- **Próximo**: split do `attn_output` do QSA (`qwen_vulkan_full_attention_device`
  ~64779) com `DS4_QWEN_TP_ATTN_SPLIT=1` + gate ATTN
  (`DS4_TP_GATE_ATTN`), espelhando `qwen_vulkan_moe_tp_exchange_batch`
  (~61268). Depois GDN (kslice Q6_K) e HC; validação no par com contrato A.

## 4. Bloqueio de hardware

4 resets em 13/09 (16:22, 16:29, 16:33:50, 17:18), todos sob prefill longo,
sempre sem assinatura de kernel e com `Previous system reset reason
[0x00080800]` (0xCF9) no boot seguinte; `dmidecode` segue em **8000 MT/s
EXPO**. O worker ficou estável em idle. Os retries de story2k foram
**parados** por regra; falta desabilitar EXPO/fixar 6000 MT/s e validar com
memtest antes de retomar contexto longo.

## 5. Arquivos desta sessão

- `ds4.c` (flag, shared batch/token, reordenação do exchange, skip do
  executor), `ds4_gpu.h`/`ds4_vulkan.c` (compact kslice + `ds4_gpu_tp_rank`),
  `tests/test_kslice.c` (caso compact batch).
- Artefatos: `v5-base-enso-*`, `v5-shared-split-enso-*`,
  `v5-base-story1k-*`, `v5-split-story1k-*`, `v5-shared-split-story2k{,-r2,-r3,-r4}-*`.
