> **Superado**: ver HANDOFF-2026-09-29-dspark-rework-etapas0-3.md (Etapas 0–3).

# HANDOFF — retrabalho DSpark DeepSeek/TP, Etapa 0 (+ A11, A09, A12)

Data: 2026-09-29 (sessão contínua, após o baseline TP e a auditoria).
Binário de trabalho **`ds4`=`f6686a547911bf1d`** (build Vulkan incremental
sobre a árvore WIP do decode C1; o binário de produção
`028e002e9edbdb8a` está preservado em `ds4.028e002e9edbdb8a.bak`).
**Nada commitado.**  Worker 10.10.10.2 continua fora da rede.

Documento-fonte: [AUDIT-2026-09-29-dspark-deepseek-tp-rework.md](
../audits/AUDIT-2026-09-29-dspark-deepseek-tp-rework.md).
Artefatos: `docs/audits/artifacts/dspark-rework-20260929/`
(`resolved-matrix.txt`, `validation.txt`, `queue-dspark-rework-smoke.queue`
+ `.state/`).

## 0. O que foi implementado

Etapa 0 do audit (A01 + A12 + diagnóstico) e os dois itens de contrato
seguros da Etapa 1/3 (A11 e A09).  O que é P0 mas depende do par (A03) e
da qualificação numérica (A06) **não foi implementado de propósito**; a
ordem do audit coloca a paridade antes do commit tipado, e o worker está
fora do ar.

| item | estado | onde |
|---|---|---|
| A01 gate TP do líder DeepSeek + estado resolvido | feito | `ds4.c` (`ds4_dspark_report_resolved`, `support_tp_allowed`) |
| A12 fixture por contrato + ABORT/FAIL/SKIP | feito | `tests/dspark_acceptance_fixture.sh` |
| A12 README com os 3 contratos | feito | `README.md` §DSpark |
| A11 EOS interior truncado antes do verify | feito | `ds4.c` `ds4_session_eval_dspark_speculative_argmax` |
| A09 break-even medido no replay-safe | feito | `ds4.c` `ds4_session_dspark_scheduler_note` |
| Etapa 0 perfil do verify por operação | feito | `DS4_DSPARK_VERIFY_STAGE_PROFILE` + contadores de dispatch |
| Etapa 0 curva V(B) com tokens forçados | feito | `DS4_DSPARK_FORCE_B` |
| A03 FULL/PREFIX/ROLLBACK em TP | **pendente (paridade A06 primeiro)** | — |
| A04 MoE agrupado no verify TP | pendente | — |
| A05 dense Q8/atenção para B=2–5 | pendente | — |
| A06 paridade end-to-end do estado batch | pendente (exige par/dumps) | — |
| A07 Markov GPU (wrapper Vulkan) | pendente | shader já existe; wrapper é stub |
| A08 alinhamento/confiança + escala da telemetria | pendente | — |
| A10 seed fusion (B=6, 5 slots) | pendente (depois de A03–A06/A08) | — |

## 1. A01 — TP líder e contrato observável

- `support_tp_allowed` passou a aceitar o líder DeepSeek com `--dspark`
  (`dspark_target && opt->dspark`), preservando o gate Qwen e o bypass de
  sharding do support (`ds4_vulkan.c`, `is_support_moe`).  É exatamente o
  caminho provado pela build diagnóstica do baseline (28/28 OK) mais a
  restrição de família.
- Uma linha por rank, no open normal **e** no `--inspect`:

  ```
  ds4: DSpark resolved: rank=single support=DSpark loaded=1 runtime=active
    reason=active commit=replay-safe tp=none residency=local
    tensors=81 missing=0 invalid=0
  ```

  `reason` nomeia todo bypass: `support-not-loaded`, `support-not-dspark`,
  `missing---dspark`, `quality-mode`, `strict-mode`,
  `worker-mirrors-leader`.  `commit` usa a mesma semântica do runtime
  (`DS4_DSPARK_DIRECT_COMMIT` vazio/0 = replay-safe).  O worker reporta
  `support=none ... commit=leader-decides residency=leader-only`.
- O aviso de MTP legado no TP virou fallback explícito (DSpark é o caminho
  especulativo suportado no par).  O worker com `--mtp`/`--dspark` recebe
  mensagem de que não carrega support.

Evidência (`resolved-matrix.txt`): matriz completa single/leader/worker e
`DS4_DSPARK_DIRECT_COMMIT` `''`/`0`/`1`.

## 2. A11 — EOS interior

`drafts[0]==eos` virou varredura: o bloco é truncado **no primeiro EOS,
inclusive**, antes do snapshot/verify e antes do envio TP.  Assim o avanço
do checkpoint é igual ao número de tokens emitidos em full, partial e
reject, nos dois ranks.  O caminho antigo só cobria EOS na primeira row e
podia instalar estado além da saída no commit direto.

## 3. A09 — break-even no replay-safe

`measured_unprofitable` exigia `saved_ms > 0`; no replay-safe `saved` é 0
por construção, então a proteção econômica era inalcançável.  Agora, com
`DS4_DSPARK_SCHEDULER_MAX_EXTRA_SAVED_RATIO_MILLI` e
`DS4_DSPARK_SCHEDULER_BREAK_EVEN_WINDOW` configurados, `saved==0` e
`extra>0` já pausam a especulação (o replay-safe não pode pagar o
verificador).  Defaults continuam 0 (sem mudança de comportamento).

## 4. Etapa 0 — diagnóstico do verify

- `DS4_DSPARK_VERIFY_STAGE_PROFILE=1`: emite `ds4: DSpark verify stage
  layer=<il> pos=<start> rows=<B> attn|ffn=<ms>` por camada (fronteira
  entre atenção e FFN, dentro do comando do verify) e um resumo
  `ds4: DSpark verify profile start=<start> rows=<B> attn_dense=...
  attn_tiled=... attn_cm=... attn_skip=... q8_cm=... dispatches=...`.
  É opt-in e sincroniza a GPU por camada (muda scheduling; usar só para
  atribuição).
- `DS4_DSPARK_FORCE_B=1..5`: encurta o bloco oferecido antes do verify,
  permitindo medir V(B) com tokens forçados em vez de inferir B pelo
  número aceito.  0/ausente não muda nada.

## 5. A12 — fixture e README

- Fixture: `DS4_DSPARK_FIXTURE_CONTRACT=safe|direct` (default `safe`;
  `direct` reintroduz `REQUIRE_DIRECT`).  Ela agora exige
  `runtime=active` e o `commit` do contrato, separa **ABORT** (exit != 0),
  **FAIL** (runtime/contrato/trajetória) e **SKIP** (arquivos ausentes), e
  reporta `saved`/`net_saved`.  Validada com stub CPU (`validation.txt`):
  safe passa; runtime inativo falha; exit != 0 aborta; `contract=direct`
  com commit replay-safe falha.
- README: os três contratos (comum/strict, diagnóstico seguro, direct
  legado), com `saved=0` explicado e o commit direto marcado como não
  promovido; exemplos de TP líder e dos diagnósticos.

## 6. Validação executada

- `make -j16 vulkan-incremental`: limpo (warnings pré-existentes).
- `make test-tp-verify-protocol`: `ALL OK` (framing CPU, sem GPU).
- `--inspect` com o support real (81 tensores, 0 missing/invalid) para a
  matriz de contrato e os papéis single/leader/worker.
- Fixture com stub (5 casos, `saved`/`net_saved`, ABORT/FAIL).
- **Não executado**: run de modelo.  O smoke single-node DSpark precisa de
  ~74 GiB (modelo) + 5,6 GiB (support) + KV; com o Xorg e o Firefox vivos
  isso fica fora do envelope conhecido (F1024 sem support já pico 80,9 GiB
  contra teto 82).  A fila está pronta em
  `queue-dspark-rework-smoke.queue` (3 labels: base, dspark, dspark+perfil
  com `FORCE_B=2`) e roda com `VK_QUEUE_ALLOW_DESKTOP=1` só depois de
  fechar o browser, ou no par quando o worker voltar.

## 7. Próximos passos (ordem do audit)

1. **A06** — localizar a primeira divergência batch×decode (dumps por
   layer/row em hidden HC, attn_norm, KV raw, contadores comprimidos,
   indexer, router, MoE e logits) com B=1..5 forçado.  A infra existente
   (`DS4_METAL_GRAPH_DUMP_*`, `DS4_DSPARK_VERIFY_AB`,
   `DS4_DSPARK_VERIFY_STAGE_PROFILE`, `DS4_DSPARK_FORCE_B`) é o ponto de
   partida; exige par e/ou headless.
2. **A03** — depois de A06: bump de protocolo do hello (hoje v12) com
   capability `PREFIX_COMMIT`, `send_verify_commit` com modo
   FULL/PREFIX(k)/ROLLBACK_REPLAY(k), `capture_prefix1=true` no worker e
   `spec_frontier_commit_prefix(k)` nos dois ranks.  O worker não tem
   support e não deve exigir captura hidden DSpark.  Não interpretar
   modo 2 como booleano no worker antigo: negociar e recusar.
3. **A04/A05** — MoE agrupado por experts no shard e dispatch dense Q8/
   atenção para B pequeno; gate em V(B) medido (orçamento §3.1).
4. **A07/A08/A09** — Markov GPU, alinhamento/confiança e scheduler por
   custo.
5. **A10** — seed fusion com 5 slots e B=6.

Critérios de conclusão seguem o §7 do audit (≥20% em código favorável,
fallback auto com regressão ≤3%, comparações ABBA, operação por fila).
