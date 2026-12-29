# HANDOFF — Qwen MTP pós-P3.5: R9 calibração do estimador, startup e gate de prime (2026-09-20)

Continuação do `HANDOFF-2026-09-20-qwen-mtp-post-p35-r9-hysteresis.md`
(item 7, P6/R9) e do `IMPLEMENTATION-2026-09-19-qwen-mtp-post-p35-audit.md`.
Fechados nesta rodada: calibração do estimador OFF (band factor), contabilidade
de startup/break-even e um bug real do gate de prompt que fazia sessões
gated pagarem o prime inteiro do preditor.  Diário: IMPLEMENTATION, seção
P6/R9; artefatos em `docs/handoffs/artifacts/qwen-mtp-post-p35-r9/`
(`SUMMARY.md`).

## 1. Estado a confiar (fim desta sessão)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `d23b5e15933646df` |
| `ds4.c` | `e0c468eb1d92e78d` |
| `ds4.h` | `42ba4e6b61d68382` (inalterado) |
| `ds4_cli.c` | `fe9d8a032840c114` (inalterado) |
| `ds4_vulkan.c` | `3dd583ce75991649` (inalterado) |
| `tests/test_qwen_mtp_session` | `ab898577f9dcf825` (inalterado) |
| `vulkan/vk_pipeline.c` | `ccc691f9cde3a5de` (inalterado) |
| `vulkan/vk_pipeline.h` | `c8a1caaf7451d796` (inalterado) |

Estado anterior (histerese): `ds4 6acad7812479c1e5`, `ds4.c 9b0b3cd07583c573`.
Rebuild `make -j16` rc=0 (`/tmp/r9gate-build.log`).

## 2. `band_factor` — calibração (offline, sem GPU)

`analyze_band_factor.py` pareia 13 runs ON/OFF por fixture/contexto:
`factor = (1000/off_gen_tps) / mean(verify_ms/m_rows)`.

Faixa **1,206–1,297**, média **1,266**, σ **0,026** (n=13).  O default 1,25
está 1,3 % abaixo da média e dentro do spread; o extremo baixo é o 8k256
(1,21–1,22), que na prática é prompt-gated.  **Decisão: manter o default
1,25**; registrar 1,27 como valor calibrado EP via
`DS4_QWEN_MTP_AUTO_BAND_FACTOR`.  Não há dependência de contexto/modo forte
o bastante para justificar default por célula.

## 3. Startup e break-even de geração (`analyze_startup.py`)

`delta = OFF_ms/tok − ON_ms/tok`; startup visível = TTFT(ON) − TTFT(OFF).

| par | delta ms/tok | startup host ms | TTFT visível ms | break-even |
|---|---:|---:|---:|---:|
| coding-s10 | +9,25 | 14,9 | +189 | ~20 tok |
| instr-s10 | +7,48 | 4,3 | +204 | ~27 tok |
| enso-r9 | −2,25 | 4,2 | +164 | nunca |
| 2k128-r9 | +1,81 | 301,8 | +137 | ~76 tok |
| 2k256-r9 | +2,94 | 299,2 | +404 | ~138 tok |
| 8k128-gated | +0,63 | 1208,5 | +1060 | — (sem draft) |

O prime cresce com o prompt (2k ≈ 300 ms, 8k ≈ 1,2 s); o break-even de
geração é relevante no 2k (76–138 tokens).  Follow-up recomendado (não
implementado): gate opcional por orçamento de geração (`max_tokens`).

## 4. Bug do gate de prime — corrigido e validado

**Causa:** em `qwen4exp_session_sync`, `qwen_mtp_auto_prompt_gate` era
chamado antes de `if (!prefix) qwen4exp_reset_session_state(s)`.  O reset
chama `qwen_mtp_auto_reset`, que limpa `auto_fallback`/gate.  Logo, um
prompt acima de `max_prompt` era gateado, destravado, primava o preditor
inteiro na prefill (8023 passos) e só era gateado de novo no decode — o
comentário "gated session pays neither the predictor prime..." era falso.

**Fix:** a chamada do gate foi movida para depois do reset (e antes de
qualquer prime), mantendo o check de frontier no bloco anterior.

**Validação EP full-exact:**

| célula | prime antes | prime depois | prefill antes→depois | corpo |
|---|---:|---:|---|---|
| 8k128 gated | 1208,5 ms / 8023 | **0 / 0** | 134,36 → 132,71 s | `74f8374bc8b6` |
| 8k256 gated | 1203,0 ms / 8023 | **0 / 0** | 134,26 → 132,73 s | `74f8374bc8b6` (r2/r3) |
| 2k128 ON (controle) | — | 360,8 ms / 2081 (normal) | 31,78 s | `cad717e7e931` |

- O gate imprime `FALLBACK(prompt)` **uma** vez (antes: duas).
- O 8k256 r1 produziu `7c9dbd2ccc2e` (20 tokens, divergência no 2º token)
  e as repetições r2/r3 voltaram à sequência histórica de 22 tokens
  (`74f8374bc8b6`) — é o não-determinismo EP run-to-run documentado, não
  efeito do fix.  Corpos e tokens idênticos aos goldens históricos.
- O controle 2k não-gated manteve o prime normal e o golden — o fix não
  afeta o caminho comum.

## 5. Decisões

| item | decisão |
|---|---|
| band_factor | default 1,25 mantido; EP calibrado 1,27 via knob |
| startup | medido; gate por orçamento de geração recomendado (follow-up) |
| gate de prime | **promovido** (fix incondicional dentro do AUTO) |
| AUTO | permanece opt-in; histerese `confirm=3` da rodada anterior mantida |
| exactness | preservado (2k `cad717e7`, 8k `74f8374b`) |

## 6. Reprodutibilidade

- `artifacts/qwen-mtp-post-p35-r9/SUMMARY.md` com as tabelas completas.
- `analyze_band_factor.py`, `analyze_startup.py` (offline).
- EP: `/tmp/r9gate.sh`, `/tmp/r9gate-r2.sh` → `r9gate.log` e células
  `r9gate-8k128*`, `r9gate-8k256*`, `r9gate-2k128-on` (leader/worker logs,
  stdouts, snapshots, telemetria).
- Build: `/tmp/r9gate-build.log`.

## 7. Próximos passos

1. R9: gate opcional por orçamento de geração (`max_tokens`/break-even);
   testes de alternância EOG/rollback em continuação longa.
2. §10 estendida com AUTO=1/`CONFIRM=3` (coding longo, outros idiomas,
   repetição/copiar, 128/2k/8k, saídas curtas/longas); matriz EP de 14
   células.
3. Itens ainda abertos do plano: P5/R3 (IQ4 down pair etc.), §8.2 WMMA do
   prime, R5 restante (sigmoid shared scalar, buffers persistentes),
   R4 overlap condicional (PLE ~9 ms/banda exposto).
