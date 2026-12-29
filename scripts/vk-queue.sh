#!/usr/bin/env bash
# vk-queue.sh — fila de runs GPU sequencial, destacada e retomável.
#
# Por que existe (2026-09-22): runs single-node do DeepSeek planejam ~85 GiB
# numa máquina de 92 GiB; o Xorg fica sem GTT e aborta (SIGABRT), a sessão X
# cai e leva o terminal + o pi junto.  O run em si sobrevive (setsid), mas o
# agente não.  Esta fila resolve as duas pontas:
#   1. roda DESTACADA (--detach / setsid): queda do pi ou do Xorg não a mata;
#   2. grava estado por label: uma sessão nova retoma e pula o que já deu
#      certo, sem repetir run (caro) nem perder medição.
#
# Uso:
#   scripts/vk-queue.sh [--detach] [--state DIR] [--log FILE] [--list|--status] QUEUE
#
# Formato do QUEUE (uma linha por run, separador = TAB):
#   LABEL<TAB>COMMAND
#   # comentário e linha vazia são ignoradas
# LABEL: [A-Za-z0-9._-]+ (vira nome de arquivo no STATE).
# COMMAND roda com cwd = raiz do repo.  Por default ela é embrulhada em
# scripts/vk-test-guard.sh; use o prefixo "raw: " para rodar sem guard.
#
# Estado em $STATE/:
#   $LABEL.log    saída completa (guard + teste)
#   $LABEL.rc     exit code
#   $LABEL.done   presente se rc==0      -> retomada pula
#   $LABEL.fail   presente se rc!=0
#   $LABEL.guard* snapshot/memlog/postrun do vk-test-guard
#   queue.log     progresso append-only (use --log para escolher)
#   .lock         flock do runner (impede duas filas no mesmo STATE)
#
# Env (defaults seguros p/ DeepSeek single-node nesta máquina):
#   GTT_LIMIT_GIB=78        teto conservador com Xorg (GTT total = 88 GiB).
#                           O teto antigo 82/5000 permitiu erros de submissão
#                           a 80,56 GiB e MemAvailable de ~8 GiB em 2026-10-11.
#                           78/10000 acrescenta margem; não prova um limiar
#                           físico exato e continua junto da admissão do ds4.
#                           Sem Xorg (headless) o runner sobe para 85/3000.
#   MEM_FLOOR_MIB=10000     piso de MemAvailable do guard com Xorg vivo.
#   PSI_FULL_LIMIT=0        repasse opcional ao guard (0=off)
#   VK_QUEUE_MIN_AVAIL_MIB=24000   pré-checagem de memória antes de começar
#   VK_QUEUE_ALLOW_DESKTOP=1       permite iniciar com browser residente
#   VK_QUEUE_FORCE=1               re-executa labels já marcados .done
#
# Modo desktop/headless (2026-09-22): com Xorg vivo, labels cujo comando usa
# --ctx-max/--ctx-start > 2048 são PULADOS (precisam rodar sem X; ver
# queue-*-headless.queue).  Sem isso, o run aloca ~84 GiB de GTT e derruba o
# Xorg mesmo com o guard ligado — a alocação inicial leva ~3 s e nenhum
# watchdog de 1 Hz chega antes.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

DETACH=0
MODE=run
STATE=""
LOG=""
QUEUE=""
# parser simples de pares --opt valor
while [ "$#" -gt 0 ]; do
    case "$1" in
        --detach) DETACH=1; shift ;;
        --list)   MODE=list; shift ;;
        --status) MODE=status; shift ;;
        --state)  STATE="${2:-}"; shift 2 ;;
        --log)    LOG="${2:-}"; shift 2 ;;
        -h|--help) sed -n '2,45p' "$SELF"; exit 0 ;;
        -*) echo "vk-queue: opção desconhecida: $1" >&2; exit 2 ;;
        *) QUEUE="$1"; shift ;;
    esac
done
[ -n "$QUEUE" ] || { echo "vk-queue: faltou o arquivo QUEUE (use --help)" >&2; exit 2; }
QUEUE="$(cd "$(dirname "$QUEUE")" && pwd)/$(basename "$QUEUE")"
[ -r "$QUEUE" ] || { echo "vk-queue: não consigo ler $QUEUE" >&2; exit 2; }
[ -n "$STATE" ] || STATE="${QUEUE%.*}.state"
STATE="${STATE%/}"
[ -n "$LOG" ] || LOG="$STATE/queue.log"
mkdir -p "$STATE"

list_labels() { grep -vE '^[[:space:]]*(#|$)' "$QUEUE" | cut -f1; }

if [ "$MODE" = list ]; then
    list_labels
    exit 0
fi

if [ "$MODE" = status ]; then
    printf '%-28s %-8s %s\n' LABEL STATE DETAIL
    while IFS= read -r l; do
        if   [ -f "$STATE/$l.done" ]; then st=DONE
        elif [ -f "$STATE/$l.fail" ]; then st=FAIL
        elif [ -f "$STATE/$l.rc" ];   then st=STOPPED
        else st=PENDING; fi
        rc=""; [ -f "$STATE/$l.rc" ] && rc="rc=$(cat "$STATE/$l.rc")"
        tps=""; [ -f "$STATE/$l.log" ] && tps="$(grep -E 'prefill: [0-9.]+ t/s' "$STATE/$l.log" | tail -1)"
        printf '%-28s %-8s %s %s\n' "$l" "$st" "$rc" "$tps"
    done < <(list_labels)
    exit 0
fi

# ---- detach: re-executa em setsid, fora do grupo/sessão do chamador ----
if [ "$DETACH" = 1 ] && [ "${VK_QUEUE_DETACHED:-0}" != 1 ]; then
    # shellcheck disable=SC2086
    VK_QUEUE_DETACHED=1 setsid nohup "$SELF" --state "$STATE" --log "$LOG" "$QUEUE" \
        >>"$STATE/runner.log" 2>&1 &
    pid=$!
    echo "vk-queue: rodando destacado (pid $pid)"
    echo "vk-queue: progresso  -> $LOG"
    echo "vk-queue: status     -> $SELF --status --state $STATE $QUEUE"
    exit 0
fi

cd "$ROOT" || exit 1

# ---- lock: uma fila por STATE ----
exec 9>"$STATE/.lock"
if ! flock -n 9; then
    echo "vk-queue: já existe um runner nesta fila ($STATE/.lock)" >&2
    exit 1
fi

# ---- env do guard (defaults seguros; respeita override explícito) ----
# Xorg vivo = ~1 GiB de reserva obrigatória para o CS do driver; sem Xorg o
# headless pode usar o envelope completo medido (F4096 pico 83,8 GiB).
if pgrep -x Xorg >/dev/null 2>&1; then
    VK_QUEUE_DESKTOP_LIVE=1
    export GTT_LIMIT_GIB="${GTT_LIMIT_GIB:-78}"
    export MEM_FLOOR_MIB="${MEM_FLOOR_MIB:-10000}"
else
    VK_QUEUE_DESKTOP_LIVE=0
    export GTT_LIMIT_GIB="${VK_QUEUE_HEADLESS_GTT_LIMIT_GIB:-${GTT_LIMIT_GIB:-85}}"
    export MEM_FLOOR_MIB="${VK_QUEUE_HEADLESS_MEM_FLOOR_MIB:-${MEM_FLOOR_MIB:-3000}}"
fi
export PSI_FULL_LIMIT="${PSI_FULL_LIMIT:-0}"

logrun() { echo "$*" | tee -a "$LOG" >&2; }

preflight() {
    local busy="" p avail gtt_gib browsers b
    for p in ds4 ds4-bench ds4-server ds4-eval ds4-agent; do
        if pgrep -x "$p" >/dev/null 2>&1; then busy="$busy $p"; fi
    done
    [ -n "$busy" ] && { echo "vk-queue: já existe run de modelo residente:$busy" >&2; exit 1; }

    avail="$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)"
    if [ "$avail" -lt "${VK_QUEUE_MIN_AVAIL_MIB:-24000}" ]; then
        echo "vk-queue: MemAvailable ${avail} MiB < piso ${VK_QUEUE_MIN_AVAIL_MIB:-24000} MiB" >&2
        exit 1
    fi

    gtt_gib=$(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | sort -n | tail -1) / 1073741824 ))
    if [ "$gtt_gib" -gt 8 ]; then
        echo "vk-queue: GTT já em ${gtt_gib} GiB — memória de run anterior ainda drenando" >&2
        exit 1
    fi

    if [ "${VK_QUEUE_ALLOW_DESKTOP:-0}" != 1 ]; then
        browsers=""
        for b in firefox firefox-bin firefox-esr chrome chromium brave brave-browser; do
            if pgrep -x "$b" >/dev/null 2>&1; then browsers="$browsers $b"; fi
        done
        if [ -n "$browsers" ]; then
            echo "vk-queue: browser residente:$browsers — feche antes (ou VK_QUEUE_ALLOW_DESKTOP=1)" >&2
            echo "vk-queue: o run DeepSeek ocupa ~85/88 GiB de GTT e o Xorg morre com browser aberto" >&2
            exit 1
        fi
    fi
    sync || true
}

trap 'logrun "=== vk-queue: runner encerrado $(date "+%F %T") ==="' EXIT
logrun "=== vk-queue: START $(date "+%F %T") queue=$QUEUE state=$STATE gtt_limit=${GTT_LIMIT_GIB} mem_floor=${MEM_FLOOR_MIB} ==="
preflight
logrun "vk-queue: preflight ok (MemAvailable $(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo) MiB, GTT $(numfmt --to=iec < /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1))"

n_ok=0; n_fail=0; n_skip=0
while IFS=$'\t' read -r label cmd; do
    case "$label" in ''|\#*) continue ;; esac
    if ! printf '%s' "$label" | grep -qE '^[A-Za-z0-9._-]+$'; then
        logrun "vk-queue: label inválido (ignorado): '$label'"; continue
    fi
    if [ -z "${cmd:-}" ]; then
        logrun "vk-queue: linha sem COMMAND para '$label' (ignorada)"; continue
    fi
    if [ -f "$STATE/$label.done" ] && [ "${VK_QUEUE_FORCE:-0}" != 1 ]; then
        n_skip=$((n_skip+1)); logrun "vk-queue: SKIP $label (já .done)"; continue
    fi
    # F4096/F8192 com Xorg vivo: pico de GTT ~84 GiB derruba o Xorg antes de
    # qualquer watchdog de 1 Hz agir.  Só roda headless (ou com override
    # explícito de quem assumiu o risco).
    if [ "${VK_QUEUE_DESKTOP_LIVE:-0}" = 1 ] &&
       [ "${VK_QUEUE_ALLOW_DESKTOP_BIGCTX:-0}" != 1 ]; then
        ctx_req="$(printf '%s' "$cmd" | sed -n 's/.*--ctx-max[= ]\([0-9]\+\).*/\1/p')"
        [ -n "$ctx_req" ] || ctx_req="$(printf '%s' "$cmd" | sed -n 's/.*--ctx-start[= ]\([0-9]\+\).*/\1/p')"
        if [ -n "$ctx_req" ] && [ "$ctx_req" -gt 2048 ] 2>/dev/null; then
            n_skip=$((n_skip+1))
            logrun "vk-queue: SKIP $label (ctx=$ctx_req exige headless; Xorg vivo — use queue-*-headless.queue com o X parado)"
            continue
        fi
    fi
    rm -f "$STATE/$label.rc" "$STATE/$label.done" "$STATE/$label.fail"
    rm -f "$STATE/$label.guard" "$STATE/$label.guard.memlog" "$STATE/$label.guard.postrun" \
          "$STATE/$label.guard.gtt_peak" "$STATE/$label.guard.mem_min"
    t0=$(date +%s)
    logrun "=== vk-queue: START $label $(date '+%F %T') ==="
    logrun "vk-queue: cmd: $cmd"
    if [ "${cmd#raw: }" != "$cmd" ]; then
        bash -lc "${cmd#raw: }" >"$STATE/$label.log" 2>&1
        rc=$?
    else
        "$ROOT/scripts/vk-test-guard.sh" "$STATE/$label.guard" "$label" -- \
            bash -lc "$cmd" >"$STATE/$label.log" 2>&1
        rc=$?
    fi
    dt=$(( $(date +%s) - t0 ))
    echo "$rc" > "$STATE/$label.rc"
    if [ "$rc" -eq 0 ]; then
        touch "$STATE/$label.done"; n_ok=$((n_ok+1)); status=OK
    else
        touch "$STATE/$label.fail"; n_fail=$((n_fail+1)); status=FAIL
    fi
    tps="$(grep -E 'prefill: [0-9.]+ t/s' "$STATE/$label.log" | tail -1)"
    logrun "=== vk-queue: END $label rc=$rc ${dt}s $status ${tps} ==="
done < "$QUEUE"

logrun "=== vk-queue: DONE ok=$n_ok fail=$n_fail skip=$n_skip $(date '+%F %T') ==="
[ "$n_fail" -eq 0 ]
