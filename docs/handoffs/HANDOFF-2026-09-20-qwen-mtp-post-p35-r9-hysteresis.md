# HANDOFF — Qwen MTP pós-P3.5: R9 histerese do AUTO (2026-09-20, retomada pós-SIGILL)

Continuação da auditoria `AUDIT-2026-09-19-qwen-mtp-post-p35-optimization`
(item 7, P6/R9) e da sessão `HANDOFF-2026-09-20-qwen-mtp-post-p35-r2-r1`.
A sessão anterior caiu com SIGILL às ~11:44 depois de rodar a campanha
`s10-auto-ep2` (líder+worker) e iniciar a inspeção da decisão AUTO para
avaliar histerese.  Esta sessão retomou do ponto exato: a campanha havia
terminado limpa (rc=0 nas 4 células); a árvore/hashes eram os do handoff
r2-r1 (nenhuma edição pós-crash).  O diário completo segue em
`IMPLEMENTATION-2026-09-19-qwen-mtp-post-p35-audit.md`.

## 1. Estado a confiar (fim desta sessão)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `6acad7812479c1e5` |
| `ds4.c` | `9b0b3cd07583c573` |
| `ds4.h` | `42ba4e6b61d68382` (inalterado) |
| `ds4_cli.c` | `fe9d8a032840c114` (inalterado) |
| `ds4_vulkan.c` | `3dd583ce75991649` (inalterado) |
| `tests/test_qwen_mtp_session` | `ab898577f9dcf825` (inalterado) |
| `vulkan/vk_pipeline.c` | `ccc691f9cde3a5de` (inalterado) |
| `vulkan/vk_pipeline.h` | `c8a1caaf7451d796` (inalterado) |

Pré-mudança (r2-r1): `ds4 4ab51d85c027fd95`, `ds4.c bf6843c6fa48d736`.
Reconfirmado com rebuild `make -j16` (rc=0); somente `ds4.c` mudou.
`CONFIRM=1` restaura a política exatamente como estava em `bf6843c6`.

## 2. Campanha `s10-auto-ep2` (concluída; resultado do crash)

4 células EP, todas rc=0 (11:33–11:44).  O 8k, que ficara incompleto no
incidente do worker, completou:

| célula | gen t/s | AUTO | k0 | corpo md5 |
|---|---:|---|---:|---|
| 2k128-r2 | 16,22 | keep (71 ciclos) | 0 | `cad717e7e931` |
| 2k ON controle | 16,05 | — | 0 | `cad717e7e931` |
| 8k128 | 15,54 | fallback(prompt 8024>4096) | 22 | `74f8374bc8b6` |
| 8k256 | 15,43 | fallback(prompt) | 22 | `74f8374bc8b6` |

O 2k AUTO re-rodado **manteve MTP e bateu o golden `cad717e7e931`**,
enquanto a rodada 1 (`s10-auto-2k128`) caíra em `fallback@20` e produzira
`e066f03790ab`.  A rodada 1 não é regressão de exatidão (o caminho OFF puro
tem golden histórico `6f58ba7b`; a divergência em near tie é conhecida),
mas expôs o flapping da decisão AUTO no 2k.

## 3. R9 — replay offline da política e o achado da streak

`artifacts/qwen-mtp-post-p35-r1/check_auto_hysteresis.py` reimplementa o
estimador exato do `qwen_mtp_auto_note_cycle` (target = EMA(0.5) de
`verify_ms/m_rows × 1.25`; cum e janela de 12 como somas de ms/tokens) e
reproduz **exatamente** as quatro decisões reais registradas:

| trace | decisão real | streak no disparo |
|---|---|---:|
| `s10-auto-2k128` | fallback@20 `absolute` (cum 62,10 / win 66,77 / tgt 60,12) | **1** |
| `s10-auto-enso` | fallback@15 `absolute` (62,54 / 61,31 / 60,51) | **1** |
| `s10-auto-2k256` | fallback@30 `trend` (59,86 / 66,26 / 62,40) | **1** |
| `p6-2k-auto` | fallback@21 `trend` (70,66 / 79,80 / 68,83) | **1** |

Achado: **todos os fallbacks reais foram cruzamentos de um único ciclo de
avaliação**, com margens de 3,3–6,2 % — dentro da incerteza do próprio
estimador (o `band_factor` 1,25 foi medido na faixa 1,21–1,28, ±3 %).
O contrafactual também é borderline: no 2k128 EP, ON/OFF medidos foram
15,13/15,73 (p01) e 16,13/15,84 (p3.4) t/s — break-even.  No enso, ON
14,38 vs OFF puro 15,92 t/s — perda real (~10 %), onde o fallback precisa
acontecer.

## 4. Mudança implementada (R9 histerese, promovida dentro do AUTO)

`ds4.c` (única mudança):
- `DS4_QWEN_MTP_AUTO_CONFIRM` (default **3**, faixa 1–64): os gatilhos
  marginais `absolute`/`trend` só promovem o fallback sticky após N ciclos
  de avaliação consecutivos; `extreme` (≥1,25×) continua imediato;
- contador `auto_hyst_streak` no estado da sessão, zerado por
  `qwen_mtp_auto_reset` (época/sequência) e quando a condição recua;
- trace `pending cycle=… streak=N/confirm=M reason=…` no período de
  carência e `FALLBACK … streak=… confirm=…` na decisão;
- `DS4_QWEN_MTP_AUTO_BAND_FACTOR`, `_MAX_PROMPT` e `_CONFIRM` incluídos na
  lista de flags conhecidas (não emitem mais "unknown flag");
- comentário do estimador corrigido (não há mais amostras target-only; o
  alvo vem do verify com band factor).

## 5. Validação EP (K=1, full-exact, binário `6acad781…`)

| célula | decisão AUTO | pending/fire | gen t/s | corpo md5 |
|---|---|---|---|---:|---|
| 2k128 ON (controle) | — | — | 16,19 | `cad717e7e931` |
| 2k128 `CONFIRM=1` | fallback `trend`@30, streak 1 | — | 16,09 | `cad717e7e931` |
| 2k128 `CONFIRM=3` | **keep** (71 ciclos) | 29: 1/3, 30: 2/3, recuou | **16,51** | `cad717e7e931` |
| enso `CONFIRM=3` | fallback `absolute`@17, streak 3/3 | 15: 1/3, 16: 2/3 | 15,37 | `5093c24a9714` |
| 2k256 `CONFIRM=3` | **keep** (141 ciclos) | 91: 1/3, recuou | **16,58** | `d84a117f4594` |

Leituras:
- o 2k128 `=1` caiu num cruzamento de 1 ciclo; o `=3` viu o mesmo evento
  (ciclos 29–30) mas **recuou antes de confirmar** e manteve MTP — +2,6 %
  de geração vs `=1` (16,51 vs 16,09; runs únicas, ruído ~±3 %);
- o enso, onde MTP é perda real, **continua caindo** (streak 3/3 no
  ciclo 17); a histerese custa 2 ciclos (~0,2 s);
- o 2k256 manteve MTP (141 ciclos) e ainda assim bateu o mesmo corpo do
  fallback histórico (`d84a117f`), com 16,58 t/s vs 15,82 da rodada com
  fallback (cross-run);
- **exactness**: os corpos EP são byte-idênticos aos goldens históricos das
  células (2k `cad717e7`, enso `5093c24a`, 2k256 `d84a117f`), inclusive
  nos casos em que o ponto de fallback mudou;
- o checker sintético antigo da auditoria
  (`qwen-mtp-post-p35-impl/check_auto_policy.py`) continua passando
  (contraexemplo `trend` não dispara).

## 6. Decisão

| Item | Decisão |
|---|---|
| R9 histerese `confirm` | **promovida** (default 3 dentro do `AUTO=1`; knob para 1) |
| AUTO como um todo | permanece **opt-in**; sem promoção a default |
| Calibração do `band_factor` por hardware/modo/contexto/tier | pendente (próximo marco do R9; knobs já existem) |
| Contabilidade de startup na decisão | pendente |
| Testes de alternância EOG/rollback com continuação longa | pendente |
| 8k (`>4096`) | prompt gate inalterado; `fallback(prompt)` nos dois N |

## 7. Reprodutibilidade

- campanha retomada: `artifacts/qwen-mtp-post-p35-r1/s10-auto-ep2.{log,out}`
  (`/tmp/s10-auto-ep2.sh`), células `s10-auto-2k128-r2-*`,
  `s10-on-2k128-control-*`, `s10-auto-8k{128,256}-*`.
- replay: `artifacts/qwen-mtp-post-p35-r1/check_auto_hysteresis.py`
  (offline, sem GPU; lê os traces reais e o caso `p6-2k-auto`).
- validação EP: `/tmp/r9hyst.sh`, log
  `artifacts/qwen-mtp-post-p35-r1/r9hyst.log`; células `r9hyst-*`
  (leader/worker logs, stdouts, snapshots e telemetria no diretório).
- build: `make -j16` em `/tmp/auto-hyst-build.log` (rc=0).

## 8. Próximos passos (retomando a ordem do prompt original)

1. R9 restante: calibrar o estimador OFF por hardware/modo/contexto/tier
   (usar `DS4_QWEN_MTP_AUTO_BAND_FACTOR` e contrafactuais por banda);
   contabilizar startup; alternância EOG/rollback em continuação longa.
2. §10 estendida (coding longo, prosa/instrução em outros idiomas,
   repetição/copiar, 128/2k/8k, saídas curtas/longas) com AUTO=1 e o novo
   `CONFIRM`.
3. P5/R3 (IQ4 down pair etc.), §8.2 WMMA do prime, R5 restante, R4
   overlap condicional — itens ainda abertos do plano.
