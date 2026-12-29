#!/usr/bin/env bash
# memtest_stress.sh — roda o teste de RAM do host e mostra os erros.
#
# Uso:
#   ./memtest_stress.sh [-g GiB] [-t threads] [-s segundos] [-k] [-h]
#
#   -g GiB      memoria a testar (default 12; ajustado automaticamente para
#               nao estourar a RAM: mantem headroom de 12 GiB, ou 20 GiB se
#               houver um ds4 rodando)
#   -t threads  threads de estresse (default: min(8, nproc/2))
#   -s segundos duracao (default 600 = 10 min; 0 = sem limite)
#   -k          keep-going: continua depois do 1o erro e conta todos
#   -h          ajuda
#
# O teste escreve um padrao pseudoaleatorio e le de volta em loop, em
# paralelo. Qualquer divergencia e um bit errado de RAM. Ao final imprime um
# resumo com os erros decodificados (offset, GiB, xor, bit). Log completo em
# memtest-stress-<timestamp>.log ao lado do script.
# Exit codes: 0 = sem erros no periodo; 2 = erros encontrados; 1 = erro de uso.
set -u -o pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC="$SCRIPT_DIR/memtest_stress.c"
CC=${CC:-cc}
command -v "$CC" >/dev/null 2>&1 || CC=gcc
BIN="${TMPDIR:-/tmp}/memtest_stress.$(id -u)"
LOG="$SCRIPT_DIR/memtest-stress-$(date +%Y%m%d-%H%M%S).log"

GIB=12
THREADS=$(( $(nproc) / 2 ))
[ "$THREADS" -gt 8 ] && THREADS=8
[ "$THREADS" -lt 1 ] && THREADS=1
SECS=600
KEEP=0

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
}

while getopts "g:t:s:kh" opt; do
    case "$opt" in
        g) GIB="$OPTARG" ;;
        t) THREADS="$OPTARG" ;;
        s) SECS="$OPTARG" ;;
        k) KEEP=1 ;;
        h) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done
case "$GIB" in ''|*[!0-9]*) echo "ERRO: -g invalido: $GIB"; exit 1 ;; esac
case "$THREADS" in ''|*[!0-9]*) echo "ERRO: -t invalido: $THREADS"; exit 1 ;; esac
case "$SECS" in ''|*[!0-9]*) echo "ERRO: -s invalido: $SECS"; exit 1 ;; esac
[ "$GIB" -lt 1 ] && GIB=1
[ "$THREADS" -lt 1 ] && THREADS=1

# --- seguranca de memoria: nunca chegar perto do OOM ---
avail_gib=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
headroom=12
if pgrep -x ds4 >/dev/null 2>&1; then
    headroom=20
    echo "AVISO: ds4 ativo (usa ~45 GiB) -> headroom ${headroom} GiB"
fi
if [ $((GIB + headroom)) -gt "$avail_gib" ]; then
    new=$((avail_gib - headroom))
    if [ "$new" -lt 1 ]; then
        echo "ERRO: MemAvailable=${avail_gib} GiB; sem espaco para o memtest."
        exit 1
    fi
    echo "AVISO: -g ${GIB} excede o disponivel (${avail_gib} GiB); ajustando para ${new} GiB"
    GIB=$new
fi

# --- compila a fonte C se necessario ---
if [ ! -f "$SRC" ]; then
    echo "ERRO: fonte nao encontrada: $SRC"
    exit 1
fi
if [ ! -x "$BIN" ] || [ "$SRC" -nt "$BIN" ]; then
    echo "compilando $SRC -> $BIN"
    "$CC" -O2 -pthread -o "$BIN" "$SRC" || { echo "ERRO: falha ao compilar"; exit 1; }
fi

touch "$LOG"
echo "==============================================================="
echo " memtest stress  RAM do host"
echo "  memoria : ${GIB} GiB   threads: ${THREADS}   duracao: ${SECS}s"
echo "  modo    : $([ "$KEEP" = 1 ] && echo 'keep-going (conta todos)' || echo 'para no 1o erro')"
echo "  log     : ${LOG}"
echo "  MemAvailable antes: ${avail_gib} GiB"
echo "==============================================================="

if [ "$SECS" -gt 0 ]; then
    RUN=(/usr/bin/timeout "$SECS" "$BIN" "$GIB" "$THREADS")
else
    RUN=("$BIN" "$GIB" "$THREADS")
fi
[ "$KEEP" = 1 ] && RUN+=("keep")

# stream: grava tudo no log, destaca ERRO em vermelho, resto normal.
"${RUN[@]}" 2>&1 | awk -v lg="$LOG" '
    { print >> lg }
    /MEMTEST ERRO/ { printf "\033[1;31m%s\033[0m\n", $0; fflush(); next }
    { print; fflush() }
'
rc=${PIPESTATUS[0]}

errors=$(grep -c "MEMTEST ERRO" "$LOG" 2>/dev/null || true)
[ -z "$errors" ] && errors=0
iters=$(grep -o "iter=[0-9]*" "$LOG" | tail -1 | cut -d= -f2)
[ -z "$iters" ] && iters=0

echo
echo "==================== RESUMO ===================="
echo "config : ${GIB} GiB x ${THREADS} threads por ${SECS}s"
echo "iters  : ${iters} passadas por thread (aprox.)"
echo "erros  : ${errors}"
if [ "$errors" -gt 0 ]; then
    echo "------------------- erros ---------------------"
    grep "MEMTEST ERRO" "$LOG"
    echo "-----------------------------------------------"
    echo "VEREDITO: MEMORIA INSTAVEL — bits errados detectados."
    echo "Acoes: baixar a RAM (EXPO off / JEDEC / 6400), testar pente a pente,"
    echo "       e repetir este teste. Log completo: ${LOG}"
    exit 2
fi
if [ "$rc" = 124 ]; then
    echo "VEREDITO: nenhum erro em ${SECS}s (nao prova estabilidade; aumente"
    echo "          -s e/ou -g para um teste mais forte)."
    exit 0
fi
echo "VEREDITO: sem erros no periodo."
exit 0
