# Artifacts — auditoria TP-EP Qwen (2026-09-11)

Auditoria: `docs/audits/AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md`
(registro normativo em `plan_qwen.md` §143.19).

## Identidade

- Binário (líder e worker): `73088db28586fa8c34c0937519a43819b08a507fb2e9ebc394e79d024f5b2c53`
  (o worker foi atualizado do build de 06/09 para este; backup em
  `/home/giancarlo/ds4/ds4.sep06.bak`).
- Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`, hashes do
  reference lock (`a4f3b21e…`, `2e3bf1ee…`, `ec8c1067…`).
- Prompt: `Explique brevemente o sistema ENSO, El Niño, La Niña e neutralidade.`,
  `--temp 0 --seed 42`, `--raw`, `-n 32`, RDMA estrito (`rocep1s0f0`, GID 4,
  porta 50052).

## Resultado

| config | ctx | prefill t/s | generation t/s |
|---|---:|---:|---:|
| world=1 (5 runs) | 4096 | 11,74 (p50) | 10,95 (p50) |
| TP-EP p50/p50 (4 runs) | 4096 | 13,93 (p50) | 13,37 (p50) |
| TP-EP p50/p50 | 32768 | 13,52 | 13,52 |
| TP-EP p75/p25 (2 runs) | 4096 | 15,55/15,96 | 10,74/10,73 |
| TP-EP p75/p25 | 32768 | 12,55 | 10,03 |

Ganho p50: +22%/+23% na geração. p75: regressão vs world=1.
Sem faults (`dmesg` delta vazio), sem NaN/desync/fallback. Todas `exit=0`.

## Arquivos

- `measurements.csv` — tabela consolidada por log.
- `world1-run{1..5}.log`, `world1-c32768-run1.log` — baseline single-node.
- `tp-rdma-run{1,2,3}-{leader,worker}.log` — TP p50 c4096.
- `tp-rdma-p50-c4096-run4-*` — TP p50 c4096 (4ª repetição).
- `tp-rdma-c32768-*` — TP p50 c32768.
- `tp-rdma-p75-c4096-run{1,3}-*`, `tp-rdma-p75-c32768-*` — TP p75.
- `tp-trace-p50-*`, `tp-trace-p75-*` — `DS4_QWEN_TP_EP_TRACE=1`, N=4.
- `tp-rdma-run1-FAILED-race-*` — corrida de subida (worker antes do líder).
- `snapshot-00/01/02-*.txt` — snapshots de sessão pré-run.
- `dmesg-before/after-*` — snapshots de fault (deltas vazios).
- `run_tp_rep2.sh`, `run_tp_rep3.sh` — harness de subida/coleta
  (use `run_tp_rep3.sh`; o rep2 tem bug de caminho de log remoto).

## Reprodução

```sh
ART=docs/handoffs/artifacts/qwen-tp-ep-audit-20260911
PCT=50 CTX=4096 N=32 "$ART/run_tp_rep3.sh" tp-rdma-runX "$ART/ld.log" "$ART/wk.log" --transport rdma
PCT=75 CTX=32768 N=32 "$ART/run_tp_rep3.sh" ...
PCT=50 N=4 TPENV="DS4_QWEN_TP_EP_TRACE=1" "$ART/run_tp_rep3.sh" ...
```

O harness sobe o coordenador primeiro e o worker depois; a ordem inversa
falha na janela de retry.
