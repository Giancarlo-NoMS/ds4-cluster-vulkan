# Artefatos — Qwen TP-EP v2 output split (11/09/2026)

Handoff: [../../../HANDOFF-2026-09-11-qwen-tp-v2-output-split.md](../../../HANDOFF-2026-09-11-qwen-tp-v2-output-split.md).

## Harnesses

| arquivo | uso |
|---|---|
| `run_tp_rep3.sh` | cópia do harness da campanha anterior (worker log em tmpfs) |
| `run_tp_rep3_v2.sh` | worker log em `/home/giancarlo/qwen-tp-v2-worker.log` (disco) |
| `run_tp_rep3_v2s.sh` | como o `_v2`, e stdout do líder em `<log>.stdout` (para `cmp`) |
| `run_tp_tcp_v2.sh` | variante para tentar TP via Realtek/TCP (não usada; UFW bloqueou) |

## Runs principais (binário `8a1b37b8…`, RDMA)

| prefixo | o que é | resultado |
|---|---|---|
| `v2-split0-enso-*` | split=0 ENSO N=32 | rc=0, prefill 15,41 / gen 13,46 |
| `v2-split1f-enso-*` / `v2-split1g-enso-*` | split=1 ENSO N=32 | rc=0, 15,35 / 14,57 |
| `v2h-split1-enso-*` | split=1 ENSO N=32 (stdout separado) | rc=0, 15,19 / 14,69 |
| `v2h-split0-enso-*` | split=0 ENSO N=32 (stdout separado) | rc=0, 17,91 / 15,52 |
| `v2h-split1-enso-leader.stdout` × `v2h-split0-enso-leader.stdout` | gate greedy | **`cmp` byte-idêntico** |
| `v2h-split1-story2k-*` | split=1 story 2012 tok | rc=0, 18,94 / 14,49 (5 tokens até EOG) |
| `v2h-split0-story2k-*` | split=0 story 2012 tok | falhou: RDMA gate seq 1873 → fallback; abortado |

Arena medida: split=0 `25.16 GiB / 146 ranges`; split=1
`24.99 GiB / 147 (líder) e 146 (worker)` — delta ~174 MiB/rank.

## Falhas de infraestrutura (worker)

| prefixo | sintoma |
|---|---|
| `v2i-split1-enso128-*`, `v2j-split1-enso128-*`, `v2k-split1-enso128-*` | hang no bring-up do TP após `connected` (sem linha `ds4-split:`): registro MR no mlx5; `v2k` ainda mostra `timeout draining RDMA receive window (0/16)` e o fallback TCP |
| `v2-split1b/c/d` | worker reiniciou durante o load (boot list 20:35–20:46); logs do worker perdidos no tmpfs antes do `_v2` |

Nenhum `amdgpu`/oops/OOM nos boots que resetaram; `clocksource: Watchdog
remote CPU read timed out` em todos os boots. A NIC mlx5 apresentou
`RX timeout`/`NETDEV WATCHDOG` também com a máquina ociosa. Ver handoff §2.3.

## Campanha v4 (12/09/2026)

Retomada do split sobre o binário com prefill promovido
(`5450fdb7…`), com harness instrumentado
(`v4-20260912/run_with_monitor.sh`: `dmesg -w` + telemetria 2 s + `tail -F`
do worker, tudo no líder). Logs em `v4-20260912/`.

| gate | resultado |
|---|---|
| ilha split | 30/30 (`v4-20260912/island-split-final-v4.log`) |
| ENSO split0×1 | byte-idêntico `fe531f40…` |
| story2k split0×1 | byte-idêntico `da9d75cc…` |
| 5 reps story2k split=1 | gen 15,67–16,00 t/s (mediana 15,76), stdout idêntico |
| output stage (GPU coarse) | `batch_logits` 3,423 → 1,718 ms/token |
| TCP cross-check (build c1e78f0f, 13/09) | rc=0, `transport=tcp`, stdout `da9d75cc…` byte-idêntico ao RDMA do `5450fdb7` (`v4-tcp-split1-story2k-r2-*`) |
| sampling lazy LOGITS_REQUEST (13/09) | rc=0, `generated=32`, 32× request/received no líder e 32× sending no worker (`v4-sample-split-*`) |
| smoke DeepSeek p65/p35 (13/09) | rc=0, 86/86 row gates `ok=1` por rank, RDMA, `generated=2` (`v4-deepseek-p65-smoke-*`) |
| promoção do vocab split a default (13/09) | default ON com rollback `=0`; build `0c86d38e…`; ilha 30/30 (`island-split-promo-v5.log`); default × rollback com stdout `da9d75cc…` (`v4-promo-default-story2k-*`, `v4-promo-rollback0-story2k-*`) |

Os gates 1–3 foram re-rodados em 13/09 com o build pós-prefill `c1e78f0f…`
nos dois ranks (backup `ds4.5450fdb7.bak` no worker); o
`run_with_monitor.sh` ganhou o override `DS4_TP_HARNESS_OVERRIDE` e o smoke
DeepSeek usa `../run_tp_deepseek_v2s.sh`.

Bloqueio de hardware do worker (NVMe HS-SSD-E2000R + resets espontâneos sem
log, suspeita DDR5-8000 EXPO) e o incidente de GTT documentados em
[`v4-20260912/HARDWARE-BLOCKER-20260912.md`](v4-20260912/HARDWARE-BLOCKER-20260912.md).
Handoff:
[`../../HANDOFF-2026-09-12-qwen-tp-v2-v4.md`](../../HANDOFF-2026-09-12-qwen-tp-v2-v4.md).
