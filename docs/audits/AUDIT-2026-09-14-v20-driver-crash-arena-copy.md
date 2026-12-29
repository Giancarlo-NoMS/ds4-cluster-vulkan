# AUDIT — 2026-09-14 — Crash do driver no v20 (Qwen TP-EP pair, arena copy/touch)

Status: **incidente registrado a partir dos artefatos do par v20 (binário
`9f376065f9162130`, EP controle, story2k, ctx 4096, pct 50). O processo ds4
do líder morreu às 19:52:01 com `amdgpu: Not enough memory for command
submission!`; o Xorg/xfwm4 caíram junto e a sessão X foi reiniciada às 19:52.
Sem reboot; worktree, packs e artefatos intactos; worker saiu limpo. O
snapshot pré-voo do protocolo EXISTE (`v20-snap-before-leader.txt`, 19:48) e
foi o que permitiu reconstruir o "antes".**

Este documento não é uma causa-raiz fechada: é o registro do incidente, a
evidência e a mitigação exigida antes do próximo teste Vulkan pesado.

## 1. Linha do tempo (UTC-3)

| Hora | Evento |
|---|---|
| 19:42 | build local `9f376065` (revisão R01–R12); binário `ds4` mtime 19:42:06 |
| 19:46 | worker sincronizado com `9f376065` (backup `ds4.0e097ca1.bak` criado no worker) |
| 19:48:19 | snapshot pré-voo: VRAM 151 MB/2 GiB, GTT 170 MB, MemAvailable 89,1 GiB, sem assinatura de fault |
| 19:50:22 | manifest v20 (`leader_bin_sha256=9f376065…`, worker `9f376065…`) |
| 19:50:2x | harness valida memória (líder ≥60 GiB, worker ≥38 GiB) e inicia coordinator + worker |
| 19:51:54 | telemetria líder: `ds4=226564` aparece; GTT 8,6 GiB; **VRAM 2,13 GiB** |
| 19:51:56 | telemetria líder: GTT 25,2 GiB; VRAM 2,13 GiB; MemAvailable 67,5 GiB |
| 19:52:01 | kernel: 2× `amdgpu 0000:0f:00.0: [drm] *ERROR* Not enough memory for command submission!` |
| 19:52:02–03 | `VM memory stats … non-zero when fini` para xfwm4, Xorg e ds4(226564) (processos encerrados) |
| 19:52:54+ | X reiniciado (novo Xorg pid 226707, xfwm4 227495); sem reboot (uptime preservado) |
| 19:58:39 | snapshot pós-crash (`v20-post-crash-leader.txt`): VRAM 253 MB, GTT 46 MB, MemAvailable 91,8 GiB, sem fault residual |

## 2. Evidência

- `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`
  - `v20-snap-before-leader.txt` (pré-voo, 19:48:19) e `-worker.txt`;
  - `v20-base-story2k-r1-manifest.txt` (shas do binário/fontes/modelo + config efetiva);
  - `v20-base-story2k-r1-leader.log` — termina em `vulkan model arena copy: 24.00 / 25.16 GiB`;
  - `v20-base-story2k-r1-leader-telemetry.log` — amostras até `1789426320`;
  - `v20-base-story2k-r1-worker-{logstream,telemetry,dmesg}.log` — worker executou
    e terminou com `tp worker: leader finished`.
- `v20-post-crash-leader.txt` (snapshot pós-crash, criado por este audit).
- `journalctl -k --since "2026-09-14 19:40"`: as duas linhas de `Not enough
  memory for command submission!` + os três `VM memory stats … when fini`.
  Nenhum `ring timeout`, `GPU reset` ou `device lost` no log.

## 3. Comparação v19 × v20 (mesmo modelo, mesma arena 25,16 GiB)

| | v19 single (17:46) | v20 pair (19:50) |
|---|---|---|
| binário líder | `0e097ca1` | `9f376065` |
| Modo | single (sem worker) | par EP (pct 50) |
| Pico `mem_info_vram_used` | 2.140.901.376 B (99,7% de 2 GiB) | 2.137.296.896 B (99,5%) |
| Pico `mem_info_gtt_used` | 26,38 GB | 25,23 GB |
| Fase do fim do log | `arena page touch chunk 1/146` em diante | morre após `copy 24.00 / 25.16 GiB` |
| Resultado | decode 14,93 t/s (3/3 determinístico) | abortado; sem medição |

O pico de VRAM do v20 foi **menor** que o do v19. Não há evidência de que o
binário novo use mais VRAM; o que existe é uma margem estrutural de ~6–10 MB
sobre um carveout de 2 GiB, com o workload inteiro rodando no limite nos dois
casos. O v20 perdeu a corrida da alocação.

## 4. Leitura do mecanismo

1. A seleção de memória do driver (`vulkan/vk_setup.c`, bloco
   `driver_mem_type`) prefere o tipo `HOST_VISIBLE|HOST_COHERENT` com bônus
   `DEVICE_LOCAL` e maior heap. Neste RADV (780M, Mesa 26.1.3) isso cai num
   tipo do heap 1 `DEVICE_LOCAL` (60 GiB) — o TTM tende a assentar esses BOs
   primeiro no carveout de VRAM de 2 GiB e transbordar para GTT.
2. A arena do modelo é alocada nesses spans e a cópia + `arena page touch`
   (146 dispatches de `vk_touch.comp`, um por chunk) lotam a VRAM
   (`mem_info_vram_used` ≈ 2,13 GiB). A primeira submissão que precisar de
   qualquer memória no domínio VRAM com o carveout cheio falha no
   `amdgpu_cs_ioctl` (mensagem `Not enough memory for command submission!`).
3. GTT (25/88 GiB) e RAM de sistema (67 GiB disponíveis no pico) **não**
   estavam esgotadas. O domínio do fault é o carveout de 2 GiB, não a
   memória do sistema.
4. `v19` sobreviveu com 6 MB de VRAM livre; não é um limite seguro. O crash
   do v20 é o sintoma; a causa estrutural é não reservar folga de VRAM para
   o display/driver.

## 5. Mitigação exigida antes do próximo teste pesado

1. **Protocolo (obrigatório, user 2026-09-14):** rodar
   `scripts/vk-session-snapshot.sh <arquivo> "<label>"` SEMPRE imediatamente
   antes de qualquer teste Vulkan/GPU e guardar o snapshot ao lado dos
   artefatos; parear com `dmesg` pós-run. Nesta sessão o script foi usado no
   v20 (pré-voo) e de novo às 19:58 (pós-crash).
2. **Folga de VRAM:** qualificar um override opt-in para o tipo de memória
   do driver preferir heap `HOST_VISIBLE|HOST_COHERENT` **sem**
   `DEVICE_LOCAL` (GTT-only; sem default novo). Candidato:
   `DS4_VK_MEM_NO_DEVICE_LOCAL=1`. A hipótese é que os BOs da arena deixem
   de disputar o carveout de 2 GiB e a submissão pare de falhar.
3. **Smoke curto antes do par:** subir o mesmo binário em modo EP com o
   override (ou config reduzida) e conferir `mem_info_vram_used` estável
   (~150–250 MB) durante cópia/touch; só depois repetir o v20.
4. **Critério de aborto:** se `mem_info_vram_used` encostar no teto
   (>2,05 GiB) durante o smoke, parar e reduzir a arena/pct antes de repetir.
5. Registrar no manifesto da run a presença do override (R07/manifest já
   captura `DS4_*`; adicionar a nova env quando existir).

## 6. Em aberto

- Se o override GTT-only (heap 0, 30 GiB reportados) comporta a arena de
  25,16 GiB + contexto/caches (~27–28 GiB observados no v19) sem
  `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
- Se a falha é TTM sem memória no carveout ou um parser de CS corrompido; a
  mensagem do kernel cobre os dois casos de `amdgpu_cs_parser_init`.
- Se o `arena page touch` deve ler o budget de VRAM (`VK_EXT_memory_budget`)
  e recusar o touch quando a folga for < margem; hoje ele não consulta VRAM.
