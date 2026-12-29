# HANDOFF — 2026-09-12 — Qwen TP-EP v2: campanha v4 (split de vocabulário)

Status: **campanha v4 com os gates 1–3 fechados em 13/09/2026; falta apenas a
decisão de promoção do split.** O bloqueio de hardware do worker não
reproduziu nesta retomada. O binário vigente dos gates passou a ser o
`c1e78f0f…` (pós-prefill round-2/3), com o `5450fdb7…` preservado como backup
no worker — ver §7. O binário original do split era o `7b3ac605…`.

- Plano normativo: `plan_qwen.md` §143.20 (novo) e §143.19.
- Handoff original do split: `HANDOFF-2026-09-11-qwen-tp-v2-output-split.md`.
- Artefatos/logs: `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`.
- Bloqueio de hardware: `.../v4-20260912/HARDWARE-BLOCKER-20260912.md`.

## 0. Baseline: o que mudou desde a sessão do split (importante)

O split foi implementado sobre o binário `7b3ac605…`. Entre aquela sessão e
esta, a campanha de prefill de 12/09 promoveu três defaults que **entraram no
binário atual** e rodam também no caminho TP:

| promoção | rollback | o que muda no TP |
|---|---|---|
| Q5_K/Q6_K token-tiled GEMM | `DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0` / `..._Q6_TOKTILE=0` | GDN qkv/z/ssm_out; ativa com `n_tok>=16` (o cap TP é 16 rows) |
| QSA online attention H4 (GQA sharing) | `DS4_QWEN_QSA_ATTN_H4=0` | atenção batch; o TP no prefill continua token-wise, então é principalmente single-node |
| MoE IQ4_NL down rows16 (R16B) | `DS4_QWEN_MOE_IQ4_R16B=0` | grouped down do MoE roteado, incluindo o caminho ownership-aware do TP |

Consequências que precisam ficar registradas:

1. **Os números do handoff de 11/09 (story2k 18,94/14,49) não são comparáveis
   aos de hoje** (27,31/15,72 com split=1). O prefill do par subiu pela
   promoção, não pelo split.
2. Os gates da v2 foram **re-rodados no binário atual** (não nos antigos).
3. O gate de promoção do v1 (story2k `>= 14,85` de geração) fecha agora com
   folga; a autoridade single-node de decode também mudou (15,33 steady na
   sessão de prefill), então o próximo a declarar promoção deve usar a
   autoridade vigente, não a de 11/09.

Binários e hashes desta campanha:

| artefato | SHA-256 |
|---|---|
| `ds4` local e worker | `5450fdb71bf56fe10f3c1aba3beb81c4954f65de93195121bd99e5abd7f99805` |
| `tests/test_vulkan_parity` (reconstruído) | `bd8ee0aef3eb6b0832a5476735287b07fd948be26fe84b8d97caf08311115f6c` |

No worker, backups preservados: `ds4.sep06.bak`, `ds4.sep11.bak` (build da
tentativa v3 da manhã) e `ds4.tp-v2-7b3ac605.bak` (split original).

## 1. Gates fechados

### 1.1 Ilha

```
DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1 ./tests/test_vulkan_parity
→ 30 checks, 0 failures        (island-split-final-v4.log)
```

### 1.2 Par — A/B ENSO e story2k (RDMA, p50/p50, ctx4096, N=32, greedy)

| run | prefill t/s | gen t/s | stdout |
|---|---:|---:|---|
| `v4-split1-enso` | 16,26 | 15,19 | `fe531f40…` |
| `v4-split0-enso` | 17,34 | 15,12 | `fe531f40…` (idêntico) |
| `v4-split1-story2k` | 27,31 | 15,72 | `da9d75cc…` |
| `v4-split0-story2k` | 27,45 | 15,35 | `da9d75cc…` (idêntico) |

`cmp` byte-idêntico nos dois sentidos, com stdout separado
(`run_tp_rep3_v2s.sh`).

### 1.3 Série de estabilidade 5/5 — story2k split=1 (com monitor)

| rep | prefill t/s | gen t/s |
|---|---:|---:|
| esc-story2k | 27,46 | 15,72 |
| rep2 | 27,49 | 15,76 |
| rep3 | 27,44 | 15,79 |
| rep4 | 27,40 | 15,67 |
| rep5 | 27,48 | 16,00 |

Todos com stdout `da9d75cc…`, rc=0, temp de pico do worker ≤ 57 °C, zero
faults de GPU/NVMe durante os runs. Mediana de geração **15,76 t/s** (gate v1:
≥ 14,85 fechado).

### 1.4 Escalonamento de prefill (regra de segurança §4.5, agora com telemetria)

| prompt | tokens | prefill t/s | gen t/s |
|---|---:|---:|---:|
| ENSO (default) | 21 | 17,69 | 15,32 |
| story64 | ~70 | 22,52 | 15,53 |
| story1k | ~1024 | 26,60 | 15,77 |
| story2k | ~2012 | 27,46 | 15,72 |

### 1.5 Ganho do output stage (perfil GPU coarse, ENSO N=32)

`DS4_QWEN_GPU_PROFILE=1 DS4_QWEN_PROFILE=1`, 33 pares por estágio:

| estágio | split=0 | split=1 |
|---|---:|---:|
| `batch_logits` (matvec head + argmax) | 112,967 ms → **3,423 ms/token** | 56,686 ms → **1,718 ms/token** |
| `batch_output_hc` | 0,115 ms/token | 0,116 ms/token |
| geração no próprio run | 15,23 t/s | 15,65 t/s |

O ganho medido (~1,7 ms/token) é exatamente o previsto pelo plano
(3,4 → 1,7 ms) e explica o ganho de t/s dentro do ruído.

## 2. Gates pendentes (retomar exatamente aqui)

1. **TCP cross-check.** A tentativa de 16:53 chegou à geração, mas o worker
   reiniciou sozinho às 16:54:50 (stdout truncado em 128 B, sem linha
   `prefill:`). Repetir e comparar com o stdout RDMA:
   ```sh
   ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
   PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt TPENV="DS4_QWEN_TP_VOCAB_SPLIT=1" \
     "$ART/run_with_monitor.sh" v4-tcp-split1-story2k /tmp/story2k.txt --transport tcp
   cmp "$ART/v4-tcp-split1-story2k-leader.stdout" "$ART/v4-split1-story2k-leader.stdout" \
     && echo BYTE-IDENTICAL
   ```
   (o `/tmp/story2k.txt` é `head -c 9060 tests/long_context_story_prompt.txt`;
   recriar se não existir.)
2. **Sampling com o split (lazy `LOGITS_REQUEST`).** Rodar o par ENSO com
   temperatura > 0 e debug:
   ```sh
   TPENV="DS4_QWEN_TP_VOCAB_SPLIT=1 DS4_QWEN_TP_VOCAB_SPLIT_DEBUG=1 \
          DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1" \
   ... run_with_monitor.sh v4-sample-split - --transport rdma --temp 0.7
   ```
   Esperado: no líder, `ds4-split: request peer logits half` e
   `peer logits half received` uma vez por token amostrado; no worker,
   `ds4-split: sending logits half rank 1`; rc=0 e sem desync. O
   `--temp 0.7` no fim sobrepõe o `--temp 0` do harness (last-wins).
3. **Smoke DeepSeek p65/p35 (regressão do transporte).**
   Modelo: líder `/home/terminator/ds4/ds4flash.gguf` (symlink) e worker
   `/home/giancarlo/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix/…gguf`.
   Usar os comandos canônicos do `plan_qwen.md` §143.15.1 com
   `--tp-expert-percent 65`, `-c 64`, `-n 2`; esperado `86/86` row gates
   RDMA `ok=1` por rank, `exit=0`, sem fallback.
4. **Decisão de promoção** de `DS4_QWEN_TP_VOCAB_SPLIT=1` a default (hoje 0)
   depois de 1–3; e só então seguir para o próximo item da v2 (shared expert
   com redução combinada por camada, orçamento §14 do audit).

## 3. Bloqueio de hardware do worker (o que impede fechar agora)

Resumo; evidência completa em `HARDWARE-BLOCKER-20260912.md`.

- **NVMe** HS-SSD-E2000R caiu às ~16:38 (`controller is down;
  CSTS=0xffffffff`, reset `-19`, Btrfs `emergency shutdown`, rootfs
  read-only). Mitigação aplicada no Limine:
  `nvme_core.default_ps_max_latency_us=0 pcie_aspm=off pcie_port_pm=off`.
- **GTT**: um `limine-update` meu removeu os parâmetros
  `amdttm.pages_limit=11010048 ttm.pages_limit=11010048`; o GTT caiu para
  23,08 GiB < arena 24,99 GiB e o amdgpu passou a falhar
  (`amdgpu_vm_validate() failed` / `Not enough memory for command
  submission`), derrubando a sessão Xorg. **Corrigido e validado**:
  cmdline com os dois conjuntos de parâmetros e `43008M of GTT memory ready`
  (42 GiB). Backups: `/etc/default/limine.bak{,2}-20260912` e
  `/boot/limine.conf.bak-20260912`.
- **Resets espontâneos** às 16:54:50 e 17:02:23, sem MCE, panic, thermal,
  watchdog ou erro de NVMe/amdgpu no journal — corte de energia/VRM/RAM.
  Suspeito principal: **2×24 GiB DDR5-8000 EXPO** no Ryzen 7 8700G +
  Gigabyte B850M FORCE. O usuário está rodando OCCT no worker desde ~17:05
  para validar a estabilidade.
- Regra nova: após boot do worker, **esperar ~2 min e conferir
  `mem_info_gtt_total` (42 GiB) antes de lançar o par**. Lançar 13 s após o
  boot já produziu falha de VM do amdgpu neste mesmo dia.

## 4. Harness com monitoramento (usar sempre)

`v4-20260912/run_with_monitor.sh <label> <prompt|-> [extras...]`

- Faz `dmesg -w`, telemetria a cada 2 s (mem, GTT, VRAM, temp, pids) e
  `tail -F` do log do worker, tudo **transmitido ao líder** — um freeze não
  apaga mais a evidência (a rep1 de 16:09 deixou o log do worker com 0 bytes).
- Wrapper do `run_tp_rep3_v2s.sh` (piso de memória 60/38 GiB e cap de 900 s
  originais).
- `pkill -f` com padrão que casa a própria linha de comando mata o shell —
  já aconteceu; evitar.

## 5. Reprodução / ambiente

```sh
# build e sync (o `vulkan` usa -B e reconstrói; no dia 12/09 o build das 15:40 era o vigente)
make vulkan -j8
rsync -a --partial ./ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4
sha256sum ./ds4; ssh root@10.10.10.2 sha256sum /home/giancarlo/ds4/ds4   # 5450fdb7…

# ilha
DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1 ./tests/test_vulkan_parity                # 30/30

# par A/B (RDMA), com monitor
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt TPENV="DS4_QWEN_TP_VOCAB_SPLIT=1" \
  "$ART/run_with_monitor.sh" v4-split1-story2k /tmp/story2k.txt --transport rdma
# split=0: TPENV="DS4_QWEN_TP_VOCAB_SPLIT=0"
# TCP:    ... v4-tcp-split1-story2k /tmp/story2k.txt --transport tcp
```

Rollback do split continua `DS4_QWEN_TP_VOCAB_SPLIT=0` (default). Rollbacks do
prefill: `DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0`, `DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE=0`,
`DS4_QWEN_MOE_IQ4_R16B=0`, `DS4_QWEN_QSA_ATTN_H4=0`.

## 6. Arquivos-chave desta sessão

- `v4-20260912/island-split-final-v4.log`
- `v4-20260912/v4-split{0,1}-{enso,story2k}-*` (A/B byte-idêntico)
- `v4-20260912/v4-esc-{enso,story64,story1k,story2k}-*` (escalonamento)
- `v4-20260912/v4-story2k-s1-rep{2,3,4,5}-*` (série 5/5)
- `v4-20260912/v4-prof-split{0,1}-*` (perfil GPU do output stage)
- `v4-20260912/v4-tcp-split1-story2k-*` (tentativa TCP interrompida)
- `v4-20260912/run_with_monitor.sh` (harness instrumentado)
- `v4-20260912/HARDWARE-BLOCKER-20260912.md`

## 7. Addendum 13/09/2026 — gates pendentes fechados (build pós-prefill)

Os três gates do §2 foram fechados sobre o build vigente
`c1e78f0feb50bc8a1012d2c84715024f5c7aca24022ce5c7b7d87ece9cc6e414` (13/09
14:32, pós-prefill round-2/3: PLE direct reader, QSA Q6/BF16 tiled, IQ2
threshold 4, IQ4 transient WMMA threshold 8), sincronizado no líder e no
worker. O `5450fdb7…` foi preservado no worker como `ds4.5450fdb7.bak`.

| gate | resultado | artefatos |
|---|---|---|
| TCP cross-check story2k split=1 | rc=0, `transport=tcp` nos dois ranks, stdout `da9d75cc…` **byte-idêntico** ao baseline RDMA do `5450fdb7`; prefill 28,58 / gen 15,19 t/s; 0 faults | `v4-tcp-split1-story2k-r2-*` |
| sampling lazy (`LOGITS_REQUEST`) ENSO N=32 `--temp 0.7` | rc=0, `generated=32`; líder 32× `request peer logits half` + 32× `peer logits half received`; worker 32× `sending logits half rank 1`; sem desync | `v4-sample-split-*` |
| smoke DeepSeek p65/p35 `-c 64 -n 2` RDMA | rc=0, 86/86 row gates `ok=1` em cada rank, `transport=rdma`, `generated=2`, stdout `#`, sem fallback | `v4-deepseek-p65-smoke-*` |

O cross-check TCP também fecha, de forma mais forte, a bit-exatidão do
prefill novo no caminho TP-EP: o stdout story2k é idêntico ao do `5450fdb7`
mesmo com o build novo nos dois ranks. Nenhum reset/fault de hardware durante
os três runs (worker up desde 11:28, GTT 42 GiB, pico ≤ 53 °C). O smoke
DeepSeek usou o harness novo `../run_tp_deepseek_v2s.sh` com o
`run_with_monitor.sh` (override `DS4_TP_HARNESS_OVERRIDE`).

**Promoção executada (13/09).** `DS4_QWEN_TP_VOCAB_SPLIT` virou default ON
(rollback `=0`/`false`/`off`/`no`). Build promovido
`0c86d38e62f064953feb5dcfb10a7249c76edcd8f93775dd7f66a440db4a5b63`,
sincronizado nos dois ranks (backups `ds4.c1e78f0f.bak` e
`ds4.5450fdb7.bak` no worker). Validação: ilha 30/30
(`island-split-promo-v5.log`); story2k RDMA **sem env** = split ativo (190
linhas `ds4-split:`) com stdout `da9d75cc…` byte-idêntico ao validado
(`v4-promo-default-story2k-*`); rollback `=0` com 0 linhas de split e o
mesmo stdout (`v4-promo-rollback0-story2k-*`); rc=0, sem desync/faults.
Próximo item da v2: shared expert com uma única redução combinada por
camada (§14/§16.3 do audit).
