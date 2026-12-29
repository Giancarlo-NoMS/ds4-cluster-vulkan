#!/usr/bin/env bash
# pi-safe.sh — sobe o pi (ou outro comando) dentro de um tmux destacado.
#
# Motivo (2026-09-22): numa queda do Xorg/desktop a sessão de login é
# derrubada e leva junto todo processo que pertence a ela (terminal + pi).
# Processos que fizeram setsid sobrevivem (é o caso dos testes via
# vk-queue.sh/setsid), mas o TUI do pi não tem como "voltar" sem um
# multiplexador.  Com o tmux, o servidor fica fora da sessão de login: se o
# Xorg morrer, é só abrir um terminal novo e `tmux attach -t pi` — o pi
# continua vivo exatamente onde estava.
#
# Uso:
#   scripts/pi-safe.sh                 # abre/retoma a sessão tmux 'pi'
#   scripts/pi-safe.sh -c              # ... rodando `pi -c` (continua a última)
#   PI_SAFE_SESSION=outro scripts/pi-safe.sh
#
# Pré-requisito: tmux instalado (sudo pacman -S tmux).  Sem ele, o fallback é
# `pi -c` depois da queda (o JSONL da sessão é preservado).
set -u
SESSION="${PI_SAFE_SESSION:-pi}"
# tmux local (extraído do pacote Arch para ~/.local/bin, 2026-09-22): PATH
# pode não incluí-lo em sessões antigas.
if ! command -v tmux >/dev/null 2>&1 && [ -x "$HOME/.local/bin/tmux" ]; then
    PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v tmux >/dev/null 2>&1; then
    cat >&2 <<'EOF'
pi-safe: tmux não está instalado — não dá para reattachar o TUI depois de
uma queda do Xorg.  Instale (sudo pacman -S tmux) ou, sem ele, retome a
sessão perdida com:  pi -c   (o histórico fica no JSONL e é restaurado).
EOF
    exit 1
fi
# Ergonomia de leitura: com `mouse on` o wheel entra em copy-mode e rola o
# histórico (sem isso o emulador de terminal só tem snapshots da tela do
# tmux e não dá para ler o que passou); o pi regular não captura mouse,
# então não conflita.  history-limit vale para panes NOVOS (o pane atual
# mantém o que nasceu).  Também coberto por ~/.tmux.conf; aplicado aqui para
# funcionar mesmo sem o config do usuário.
TMUX_BIN="$(command -v tmux)"
"$TMUX_BIN" start-server \; \
    set-option -g mouse on \; \
    set-option -g history-limit 200000 \; \
    set-option -g mode-keys vi 2>/dev/null || true
exec "$TMUX_BIN" new-session -A -s "$SESSION" -- "${PI_BIN:-pi}" "$@"
