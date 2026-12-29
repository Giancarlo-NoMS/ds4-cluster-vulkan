# Campanha A — compressor batching + submission (DeepSeek prefill single-node)

Base: `PROMPT-2026-09-22-deepseek-prefill-next-phase.md` (single-node primeiro;
validação TP-EP depois). Build de partida: `ds4`=`36694949506fbb08` (inclui a
promoção do continuation chunk TP do `HANDOFF-2026-09-22-deepseek-tp-adaptive-chunk.md`;
single-node inalterado) — ver `hashes-baseline.txt`.

## Baseline (medido em 2026-09-22, pré-crash da sessão)

| Run | t/s | artefato |
|---|---:|---|
| F1024 r1/r2/r3 | 31,52 / 31,54 / 31,54 | `base-F1024-r{1,2,3}.csv` |
| F4096 r1/r2/r3 | 24,83 / 24,70 / 24,70 | `base-F4096-r{1,2,3}.csv` |

Reproduz a campanha 5 (31,53 / 24,86) → a promoção TP não mexeu no single-node.
O r3 do F4096 fechou sem `.postrun` do guard: o Xorg abortou durante o run e a
sessão de login foi derrubada; o `ds4-bench` (setsid) sobreviveu e escreveu o
CSV. O t/s é consistente com r2.

## Post-mortem do crash (2026-09-22)

- GTT total da máquina = **88 GiB**; os runs planjam **85,19 GiB** (model 80,76 +
  graph 3,99) e pico observado **83,7 GiB**. Sobra ~4 GiB de RAM para o desktop.
- `dmesg`: `amdgpu ... Not enough memory for command submission!` às 13:00,
  13:06 e 13:52; Xorg SIGABRT às 13:00:23, 13:06:11, 13:52:26/36/49 → cai a
  sessão de login e com ela o terminal + **processo do pi**. Foi o segundo crash
  de sessão do dia (o primeiro às ~13:00).
- Os runs usaram `GTT_LIMIT_GIB=95 MEM_FLOOR_MIB=1200`: 95 GiB > RAM total e o
  piso 1200 MiB não protege o desktop → o guard existia mas estava, na prática,
  desligado.
- O `ds4-bench` sobreviveu porque o guard o lança com `setsid`; o guard/bash do
  runner, por pertencer à sessão, morreu quando o Xorg caiu.

## Protocolo à prova de queda (usar daqui pra frente)

1. **Toda bateria de runs passa pelo `scripts/vk-queue.sh`** (detached,
   sequencial, retomável). Ele:
   - recusa iniciar com outro run de modelo vivo, GTT > 8 GiB de run anterior,
     `MemAvailable` < 12 GiB ou browser residente (feche o Firefox antes!);
   - usa default de guard seguro: `GTT_LIMIT_GIB=87`, `MEM_FLOOR_MIB=3000`;
   - grava `state-<fila>/LABEL.{log,rc,done,fail}` e `.done` faz a retomada
     pular o que já deu certo.
2. **Retomada numa sessão nova** (após queda, sem repetir nenhum run):
   ```sh
   scripts/vk-queue.sh --status --state docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/state-ts \
       docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/queue-ts.queue
   scripts/vk-queue.sh --detach --state ... (mesmo comando de novo)
   ```
3. **O processo do pi**: se o Xorg cair, o TUI morre junto (a sessão de login é
   derrubada). Opções: `scripts/pi-safe.sh` (tmux fora da sessão; requer
   `tmux`) ou, sem tmux, retomar depois com **`pi -c`** — o JSONL preserva a
   conversa.
4. O guard agora loga `swap_used_mib`/`psi_full10` por amostra e aceita
   `PSI_FULL_LIMIT` (avg10 %, 0=off) como backstop para calibrar o limiar de
   "desktop prestes a morrer" sem outro crash.

## Fila em andamento

`queue-ts.queue` — perfil por kernel (`DS4_VK_TS=1`) de baixa perturbação,
F1024 e F4096, build atual (fecha a etapa "baseline + perfil" do prompt).
