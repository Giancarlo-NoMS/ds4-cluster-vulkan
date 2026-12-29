# Session checkpoint — 2026-09-12 — Qwen TP-EP v2 campanha v4 (split)

Date: 2026-09-12
Workspace: `/home/terminator/ds4`
Status: **campanha v4 quase fechada; bloqueada por resets de hardware do
worker.** Nada em voo; nenhum processo `ds4` nos dois nós.

## 1. Binário e baseline

- `ds4` local e worker: `5450fdb71bf56fe10f3c1aba3beb81c4954f65de93195121bd99e5abd7f99805`
  (build 12/09 15:40). **Inclui as promoções de prefill de 12/09** (Q5/Q6
  token-tiled, QSA H4, MoE IQ4 R16B) — não é o `7b3ac605…` do split original.
- `tests/test_vulkan_parity`: `bd8ee0ae…` (30/30 no gate do split).
- Rollbacks: `DS4_QWEN_TP_VOCAB_SPLIT=0` (default), `DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0`,
  `..._Q6_TOKTILE=0`, `DS4_QWEN_MOE_IQ4_R16B=0`, `DS4_QWEN_QSA_ATTN_H4=0`.

## 2. Fechado nesta sessão

| gate | resultado |
|---|---|
| ilha split | 30 checks, 0 failures |
| ENSO split0×1 | byte-idêntico (`fe531f40…`); 16,26/15,19 vs 17,34/15,12 |
| story2k split0×1 | byte-idêntico (`da9d75cc…`); 27,31/15,72 vs 27,45/15,35 |
| 5 reps story2k split=1 | 15,67–16,00 t/s (mediana 15,76); stdout idêntico; ≤57 °C; 0 faults |
| escalonamento 21→70→1024→2012 | 17,69 / 22,52 / 26,60 / 27,46 t/s de prefill, sem faults |
| output stage (GPU coarse) | `batch_logits` 3,423 → 1,718 ms/token; `batch_output_hc` inalterado |

Autoridade de decode no par: **15,76 t/s** (story2k, split=1) contra gate v1
de 14,85 — fechado.

## 3. Pendências (ordem de retomada)

1. TCP cross-check story2k split=1 (`--transport tcp`) + `cmp` com
   `v4-split1-story2k-leader.stdout` (`da9d75cc…`).
2. Sampling com split: `--temp 0.7` + `DS4_QWEN_TP_VOCAB_SPLIT_DEBUG=1` +
   `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`; conferir `LOGITS_REQUEST` uma
   vez por token.
3. Smoke DeepSeek p65/p35 RDMA (`86/86` gates, `exit=0`).
4. Só então decidir a promoção de `DS4_QWEN_TP_VOCAB_SPLIT=1` a default e
   seguir para o próximo item da v2 (shared expert, redução combinada).

## 4. Bloqueio de hardware (worker)

- **NVMe HS-SSD-E2000R** caiu (16:38): controller down, reset `-19`, Btrfs
  emergency shutdown. Mitigação no Limine: `nvme_core.default_ps_max_latency_us=0
  pcie_aspm=off pcie_port_pm=off`.
- **GTT**: `limine-update` removeu `amdttm.pages_limit=11010048 ttm.pages_limit=11010048`;
  GTT caiu para 23,08 GiB < arena 24,99 GiB → falhas `amdgpu_vm_validate`.
  Corrigido; GTT atual **42 GiB** (`43008M`). Backups em
  `/etc/default/limine.bak{,2}-20260912` e `/boot/limine.conf.bak-20260912`.
- **Resets espontâneos** às 16:54:50 e 17:02:23, sem MCE/panic/thermal/watchdog/
  NVMe/amdgpu no journal. Suspeito: **DDR5-8000 EXPO 2×24 GiB** no 8700G +
  B850M FORCE. Usuário rodando OCCT no worker desde ~17:05.
- Antes de relançar: esperar ~2 min pós-boot e conferir
  `cat /sys/class/drm/card1/device/mem_info_gtt_total` = 45097156608 (42 GiB).

## 5. Harness

`docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/run_with_monitor.sh`
é o padrão: `dmesg -w`, telemetria 2 s e `tail -F` do worker transmitidos ao
líder. Todos os logs da v4 estão no mesmo diretório; o bloqueio completo em
`HARDWARE-BLOCKER-20260912.md` e o handoff em
`docs/handoffs/HANDOFF-2026-09-12-qwen-tp-v2-v4.md`.
