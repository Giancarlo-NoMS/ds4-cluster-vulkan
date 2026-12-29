# BASELINE OFICIAL PRÉ-MTP — 2026-09-17

Baseline congelado da campanha Qwen para servir de referência antes do
trabalho de MTP. Todas as medições usaram o binário promovido
(`412b5f7a…`) nos dois ranks, com a configuração de produção EP
(expert_mode=ep, shared split ON, vocab split ON, staging WC ON,
FAST_MAX_ROWS=64, FAST_RING=4, GTT-only).

## 0. Congelamento

| item | valor |
|---|---|
| binário (líder e worker) | `412b5f7afc02bde6cf7e4e28d4faad7875d4e698bd269a4bd4c45d9150c148b3` |
| backup | `ds4.pre-mtp-baseline.bak` (sha `412b5f7a…`) nos dois ranks; `ds4.412b5f7a.bak` mantido |
| git HEAD | `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` (worktree não commitado) |
| fontes | ds4.c `e452b0f6…`, ds4_tp.c `04f7ce24…`, ds4_vulkan.c `832fc29d…`, ds4_gpu.h `0f2675cc…`, ds4.h `1024fd31…`, Makefile `26c129f6…` |
| sampling | greedy `--temp 0 --seed 42` |
| memória | `DS4_VK_MEM_NO_DEVICE_LOCAL=1` (GTT-only) |

O congelamento completo está em
`baseline-pre-mtp-20260917/FREEZE.txt`; os 28 manifests das runs
confirmam `412b5f7a…` (nenhuma run com outro binário).

## 1. Prompts e goldens

Prompts fixos em `baseline-pre-mtp-20260917/`:

| prompt | bytes | tokens | uso |
|---|---:|---:|---|
| `prompt-enso.txt` | 70 | 21 | pergunta curta (thinking) |
| `prompt-instruction.txt` | 110 | 23 | instrução de código |
| `prompt-2k.txt` | 9060 | 2025 | contexto ~2k (story) |
| `prompt-8k.txt` | 36000 | 8008 | story 8k **termina em parágrafo → EOG imediato** |
| `prompt-8k-gen.txt` | 36084 | 8024 | story 8k + sufixo "continue a cena" → gera |

Goldens (stdout greedy, byte a byte) em `baseline-pre-mtp-20260917/goldens/`:

| golden | modo | md5 |
|---|---|---|
| `ep-enso.stdout` | EP | `ef4b74111d7cfc473f96c56bd1c77798` |
| `enso-single.stdout` | single | `23a233c471bc38f0690a6eb54ea29622` |
| `ep-instruction.stdout` | EP | `c96fd4a5a81d69507526cc90e6548811` |
| `instruction-single.stdout` | single | `c96fd4a5a81d69507526cc90e6548811` |
| `ep-2k.stdout` | EP | `6904d2abd9bdbc8b85851adac31f4f83` |
| `single-2k.stdout` | single | `54c577ec9c0926a195702d20951078ed` |
| `ep-8k-gen.stdout` | EP | `4f70d0d2238817292e3aa9d06beda9b0` |
| `single-8k-gen.stdout` | single | `cf7f9cb7a8b69f4bd95f2c1bf41a0245` |

Determinismo: as rodadas 1 e 2 de cada célula produziram **o mesmo md5
por modo** (6/6 células); EP e single divergem em alguns prompts
(reassociação/executor diferente, como já registrado na campanha) — cada
modo tem seu golden.

## 2. Throughput e TTFT (mediana das rodadas; ttft_est = tokens/prefill)

| prompt | ctx | N | mode | prefill t/s | gen t/s | ttft_est s | stdout md5 |
|---|---:|---:|---|---:|---:|---:|---|
| enso | 4096 | 64 | ep | 29.28 | 15.81 | nan | ef4b7411 |
| enso | 4096 | 64 | single | 24.93 | 15.12 | nan | 23a233c4 |
| instruction | 4096 | 128 | ep | 29.93 | 15.61 | nan | c96fd4a5 |
| instruction | 4096 | 128 | single | 24.62 | 15.15 | nan | c96fd4a5 |
| 2k | 4096 | 128 | single | 52.42 | 14.83 | 38.63 | 54c577ec |
| 2k | 4096 | 128 | ep | 63.94 | 15.14 | 31.67 | 6904d2ab |
| 2k | 4096 | 256 | single | 52.44 | 14.89 | 38.62 | f0b6bf22 |
| 2k | 4096 | 256 | ep | 63.75 | 15.17 | 31.77 | 99bd8d81 |
| 8k | 9216 | 128 | single | 50.26 | 0.00 | 159.33 | d41d8cd9 |
| 8k | 9216 | 128 | ep | 60.09 | 0.00 | 133.27 | d41d8cd9 |
| 8k | 9216 | 256 | single | 50.26 | 0.00 | 159.33 | d41d8cd9 |
| 8k | 9216 | 256 | ep | 60.05 | 0.00 | 133.36 | d41d8cd9 |
| 8k-gen | 9216 | 128 | ep | 60.06 | 14.94 | 133.60 | 4f70d0d2 |
| 8k-gen | 9216 | 128 | single | 50.24 | 14.84 | 159.71 | cf7f9cb7 |
| 8k-gen | 9216 | 256 | ep | 60.05 | 14.94 | 133.63 | 4f70d0d2 |
| 8k-gen | 9216 | 256 | single | 50.22 | 14.79 | 159.76 | 76a74bb4 |

Razão EP/single (medianas pareadas):

| prompt | N | prefill ratio | gen ratio |
|---|---:|---:|---:|
| 2k | 128 | **1.220×** | 1.021× |
| 2k | 256 | **1.216×** | 1.019× |
| 8k-gen | 128 | **1.195×** | 1.007× |
| 8k-gen | 256 | **1.196×** | 1.010× |

TTFT: EP 31,7 s vs single 38,6 s em 2k (**1,22×**); EP 133,6 s vs
single 159,7 s em 8k (**1,20×**).

## 3. p50/p95 de latência por token (`DS4_QWEN_PROFILE=1`, N=128)

| prompt | mode | tokens | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| 2k | single | 128 | 66.74 | 75.83 |
| 2k | ep | 128 | 65.45 | 74.73 |
| 8k-gen | single | 128 | 67.14 | 74.95 |
| 8k-gen | ep | 47 | 65.64 | 73.11 |

(PROFILE liga o readback do query pool e infla levemente o wall; os
valores são comparáveis entre braços, não com o throughput da §2.)

## 4. Memória (mín. MemAvailable / máx. GTT agregados por célula)

| prompt | N | mode | avail_min GiB | gtt_max GiB |
|---|---:|---|---:|---:|
| enso | 64 | EP leader | 62.1 | 25.97 |
| enso | 64 | EP worker | 18.2 | 25.94 |
| enso | 64 | single | 38.7 | 47.65 |
| instruction | 128 | EP leader | 62.2 | 25.97 |
| instruction | 128 | EP worker | 18.2 | 25.94 |
| instruction | 128 | single | 38.8 | 47.65 |
| 2k | 128 | single | 32.2 | 47.67 |
| 2k | 128 | EP leader | 57.6 | 25.98 |
| 2k | 128 | EP worker | 18.2 | 25.95 |
| 2k | 256 | single | 39.9 | 47.67 |
| 2k | 256 | EP leader | 62.1 | 25.98 |
| 2k | 256 | EP worker | 18.2 | 25.95 |
| 8k-gen | 128 | single | 35.1 | 47.86 |
| 8k-gen | 128 | EP leader | 61.3 | 26.16 |
| 8k-gen | 128 | EP worker | 18.0 | 26.14 |
| 8k-gen | 256 | single | 33.5 | 47.86 |
| 8k-gen | 256 | EP leader | 61.9 | 26.16 |
| 8k-gen | 256 | EP worker | 18.0 | 26.14 |

O worker é o rank apertado (piso ~18 GiB livres, GTT ~26 GiB); o single
usa ~47,9 GiB de GTT e mantém ≥33 GiB livres. Os mínimos incluem as
rodadas com `DS4_QWEN_PROFILE=1` (buffers extras).

## 5. Comportamento de EOS / stop reason

| prompt | N | mode | stop | generated | token |
|---|---:|---|---|---:|---|
| enso | 64 | ep | limit | 64 |  |
| enso | 64 | single | think-repeat-guard | 48 | 89 |
| instruction | 128 | ep | think-repeat-guard | 17 | 77 |
| instruction | 128 | single | think-repeat-guard | 17 | 77 |
| 2k | 128 | single | limit | 128 |  |
| 2k | 128 | ep | limit | 128 |  |
| 2k | 256 | single | think-repeat-guard | 238 | 30019 |
| 2k | 256 | ep | limit | 256 |  |
| 8k | 128/256 | single/ep | **eog** | 0 | 248046 (`<|im_end|>`) |
| 8k-gen | 128/256 | ep | think-repeat-guard | 47 | 76 |
| 8k-gen | 128 | single | limit | 128 |  |
| 8k-gen | 256 | single | think-repeat-guard | 146 | 77 |

Notas:
- O story 8k terminando em fim de parágrafo faz o modelo emitir
  `<|im_end|>` **imediatamente** (0 tokens); por isso o decode em 8k usa
  `prompt-8k-gen.txt`.
- `think-repeat-guard` é o guard de repetição do modo thinking (produção);
  não é erro. Ele dispara em prompts curtos/loops e é determinístico.
- Único `eog` natural observado: fim do story 8k.

## 6. Reprodução

```bash
cd /home/terminator/ds4
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
BASE=$ART/baseline-pre-mtp-20260917

# um braço single (exemplo 2k, N=128):
env DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EFFECTIVE_TRACE=1 \
  ./ds4 --vulkan --raw -m <model-part1.gguf> \
  -c 4096 -n 128 --temp 0 --seed 42 --prompt-file $BASE/prompt-2k.txt

# um braço EP (exemplo 2k, N=128):
tpenv="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep \
  DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4 \
  DS4_QWEN_EFFECTIVE_TRACE=1"
PCT=50 CTX=4096 N=128 TPENV="$tpenv" TPENV_WORKER="$tpenv" \
  "$ART/run_with_monitor.sh" premtp-repro $BASE/prompt-2k.txt

# matriz completa (goldens|round1|round2|round8k|profile):
$BASE/run_baseline_pre_mtp.sh goldens
```

## 7. Artefatos desta baseline

- `baseline-pre-mtp-20260917/FREEZE.txt` — hashes e configuração.
- `baseline-pre-mtp-20260917/prompt-*.txt` — prompts fixos.
- `baseline-pre-mtp-20260917/goldens/` — stdouts golden + `md5sums.txt` + manifests.
- `baseline-pre-mtp-20260917/baseline-matrix-summary.txt` — 28 runs (linhas mode=).
- `baseline-pre-mtp-20260917/baseline-tables.txt` — tabelas acima.
- `baseline-pre-mtp-20260917/run_baseline_pre_mtp.sh` — runner reproduzível.
- Runs individuais: `premtp-*` neste diretório (single) e no diretório pai (EP, via `run_with_monitor.sh`), com logs/telemetria/dmesg por run.

**Próximo:** MTP. Reusar este baseline para isolar o efeito do MTP
(comparar contra estes mesmos prompts/N/ctx, single e EP).
