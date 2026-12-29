# AGENTS.md — instruções obrigatórias deste repositório

**Primeiro passo de qualquer sessão (especialmente após queda):**
1. ler `docs/handoffs/RESUME.md` (ponto de retomada vivo);
2. rodar `scripts/pi-resume.sh` (filas, runs vivos, GTT/mem, Xorg, git);
3. ler `docs/AGENT.md` (notas de engenharia acumuladas);
4. ler o `PROMPT` vigente em `docs/handoffs/PROMPT-*.md` e o último
   `HANDOFF-*.md` da campanha.

## Segurança de sessão (causa de quedas repetidas em 2026-09-22)

Runs DeepSeek single-node alocam ~81 GiB (ctx ≤ 2048) ou ~83,7 GiB (ctx 4096)
de GTT num total de 88 GiB. Com o Xorg vivo, pico > ~82 GiB faz o amdgpu
falhar o *command submission* do Xorg → SIGABRT → a sessão de login cai e
leva o terminal + o pi. Regras:

- **Runs de modelo só via `scripts/vk-queue.sh --detach`** (fila sequencial
  destacada, estado por label, retomável). Nunca rodar bateria longa dentro de
  um tool call.
- **`--ctx-max`/`--ctx-start` > 2048 com Xorg vivo é proibido**; a fila pula
  esses labels sozinha. Eles vivem em `queue-*-headless.queue` e só rodam com
  o X parado (ex.: `sudo systemctl stop lightdm`).
- Guard desktop: `GTT_LIMIT_GIB=82`, `MEM_FLOOR_MIB=5000`. Headless
  (sem Xorg): 85 GiB / 3000 MiB.
- TUI do pi: `scripts/pi-safe.sh` (tmux local em `~/.local/bin/tmux`); se o
  Xorg morrer, `tmux attach -t pi` continua exatamente onde estava.
- Um run por vez; nunca iniciar com GTT da run anterior drenando.
- Manter `docs/handoffs/RESUME.md` atualizado a cada etapa concluída.

O restante das regras de engenharia, metas e histórico está em `docs/AGENT.md`.
