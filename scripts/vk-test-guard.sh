#!/usr/bin/env bash
# vk-test-guard.sh — run a GPU/Vulkan test with a pre-flight session snapshot
# and a memory watchdog.
#
# Why this exists: on 2026-09-17 a phase-7b GPU run exhausted system/GTT
# memory and amdgpu failed Xorg's command submission ("Not enough memory for
# command submission!"), killing the desktop and the pi session while the
# test process kept running.  The snapshot alone preserves evidence; this
# guard also stops the test before the desktop starves.
#
# Usage:
#   scripts/vk-test-guard.sh SNAPSHOT_FILE LABEL -- cmd args...
#
# Always:
#   1. writes SNAPSHOT_FILE via scripts/vk-session-snapshot.sh (labeled);
#   2. samples mem_info_gtt_used, MemAvailable, swap used and PSI memory
#      full avg10 once per second, logging every sample to
#      SNAPSHOT_FILE.memlog;
#   3. SIGTERM (then SIGKILL after 3 s) the test's process group when
#      GTT used > GTT_LIMIT_GIB (default 78, conservative desktop stop),
#      MemAvailable < MEM_FLOOR_MIB (default 10000), or PSI_FULL_LIMIT > 0
#      and memory PSI
#      full avg10 > PSI_FULL_LIMIT (percent; 0 = off);
#   4. appends a post-run dmesg fault/summary block to SNAPSHOT_FILE.postrun.
#
# 2026-09-22: calibração real nesta máquina (GTT total 88 GiB): F1024 pico
# ~80,9 GiB / MemAvailable mínimo 5,5-6,4 GiB nunca derrubou o Xorg; F4096
# pico ~83,2-83,8 GiB / mínimo 3,8-4,4 GiB derruba SEMPRE ("Not enough
# memory for command submission", Xorg SIGABRT => sessão de login + pi
# juntos). O limite antigo 82/5000 não impediu os erros de submissão de
# 2026-10-11 (pico amostrado 80,56 GiB, MemAvailable mínima ~8 GiB). O novo
# padrão 78/10000 adiciona margem sem afirmar um limiar seguro exato; a
# admissão do modelo continua sendo a primeira defesa. O guard usa 78/10000
# MiB (desktop) e o
# vk-queue pula runs com --ctx-max > 2048 enquanto o Xorg está vivo.  A
# rampa de alocação leva ~3 s até o pico (~74 GiB no 1o segundo), então o
# watchdog de 1 Hz não é a primeira linha de defesa: a admissão é.
#
# One model process per node still applies.  The floor is deliberately above
# the ~51.5 GiB GTT peak measured for the frozen Qwen MTP session runs.

set -u

OUT="${1:-}"
if [ -z "$OUT" ]; then
    echo "usage: $0 SNAPSHOT_FILE LABEL [-- cmd args...]" >&2
    exit 2
fi
shift || true
LABEL="${1:-unspecified}"
if [ "$#" -gt 0 ]; then shift; fi
if [ "${1:-}" = "--" ]; then shift; fi
if [ "$#" -eq 0 ]; then
    echo "vk-test-guard: no command given" >&2
    exit 2
fi

GTT_LIMIT_GIB="${GTT_LIMIT_GIB:-78}"
MEM_FLOOR_MIB="${MEM_FLOOR_MIB:-10000}"
PSI_FULL_LIMIT="${PSI_FULL_LIMIT:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

"$ROOT/scripts/vk-session-snapshot.sh" "$OUT" "$LABEL" -- "$@"

gtt_used_bytes() {
    local max=0 v
    for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
        [ -r "$f" ] || continue
        v="$(cat "$f" 2>/dev/null)" || continue
        [ -n "$v" ] && [ "$v" -gt "$max" ] 2>/dev/null && max="$v"
    done
    echo "$max"
}
mem_avail_mib() {
    awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo
}
swap_used_mib() {
    awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{print (t>0)?int((t-f)/1024):0}' /proc/meminfo
}
psi_full10() {
    awk '/^full /{for(i=1;i<=NF;i++) if($i ~ /^avg10=/){sub("avg10=","",$i); print $i; exit}}' \
        /proc/pressure/memory 2>/dev/null || echo 0
}

WATCH_PID=""
COMMAND_PID=""
: > "$OUT.memlog"
echo 0 > "$OUT.gtt_peak"
echo 0 > "$OUT.mem_min"

cleanup_watch() {
    if [ -n "$WATCH_PID" ]; then
        kill -TERM "$WATCH_PID" 2>/dev/null || true
        wait "$WATCH_PID" 2>/dev/null || true
    fi
}
trap cleanup_watch EXIT

# Run the test in its own process group so the watchdog can kill the whole
# tree (leader, worker children, samplers) with one signal.
setsid "$@" &
COMMAND_PID=$!

(
    killed=0
    peak=0
    min_avail=$((1<<30))
    write_stats() {
        echo "$peak" > "$OUT.gtt_peak"
        echo "$min_avail" > "$OUT.mem_min"
    }
    trap 'write_stats; exit 0' TERM INT
    while :; do
        if ! kill -0 "$COMMAND_PID" 2>/dev/null; then break; fi
        gtt="$(gtt_used_bytes)"
        avail="$(mem_avail_mib)"
        swp="$(swap_used_mib)"
        psi="$(psi_full10)"
        echo "$(date +%s) gtt=$gtt mem_avail_kb=$avail swap_used_mib=$swp psi_full10=$psi" >> "$OUT.memlog"
        [ "$gtt" -gt "$peak" ] 2>/dev/null && peak="$gtt"
        [ "$avail" -lt "$min_avail" ] 2>/dev/null && min_avail="$avail"
        if [ "$killed" -eq 0 ]; then
            if [ "$gtt" -gt $((GTT_LIMIT_GIB * 1073741824)) ]; then
                echo "vk-test-guard: GTT $((gtt/1073741824)) GiB > ${GTT_LIMIT_GIB} GiB (peak) — TERM pgid $COMMAND_PID" >&2
                kill -TERM -- "-$COMMAND_PID" 2>/dev/null || true
                killed=1
            elif [ "$avail" -lt "$MEM_FLOOR_MIB" ]; then
                echo "vk-test-guard: MemAvailable ${avail} MiB < ${MEM_FLOOR_MIB} MiB — TERM pgid $COMMAND_PID" >&2
                kill -TERM -- "-$COMMAND_PID" 2>/dev/null || true
                killed=1
            elif [ "$PSI_FULL_LIMIT" -gt 0 ] && awk -v p="$psi" -v l="$PSI_FULL_LIMIT" 'BEGIN{exit !(p>l)}'; then
                echo "vk-test-guard: PSI memory full avg10 ${psi}% > ${PSI_FULL_LIMIT}% — TERM pgid $COMMAND_PID" >&2
                kill -TERM -- "-$COMMAND_PID" 2>/dev/null || true
                killed=1
            fi
        fi
        sleep 1
    done
    if [ "$killed" -eq 1 ]; then
        sleep 3
        if kill -0 "$COMMAND_PID" 2>/dev/null; then
            echo "vk-test-guard: test survived TERM — KILL pgid $COMMAND_PID" >&2
            kill -KILL -- "-$COMMAND_PID" 2>/dev/null || true
        fi
    fi
    write_stats
) &
WATCH_PID=$!

wait "$COMMAND_PID"
rc=$?

cleanup_watch
PEAK_GTT="$(cat "$OUT.gtt_peak" 2>/dev/null || echo 0)"
MIN_AVAIL="$(cat "$OUT.mem_min" 2>/dev/null || echo 0)"

{
    echo
    echo "=== vk-test-guard post-run ==="
    echo "exit:            $rc"
    echo "gtt_peak_bytes:  $PEAK_GTT ($((PEAK_GTT / 1073741824)) GiB, limit ${GTT_LIMIT_GIB} GiB)"
    echo "mem_avail_min:   $MIN_AVAIL MiB (floor ${MEM_FLOOR_MIB} MiB)"
    echo "psi_full_min/max (avg10 %, se disponível):"
    awk '{for(i=1;i<=NF;i++) if($i ~ /^psi_full10=/){sub("psi_full10=","",$i); if(n==0||$i<mn)mn=$i; if($i>mx)mx=$i; n++}}
         END{if(n>0) printf "  min=%s max=%s
", mn, mx; else print "  n/a"}' \
        "$OUT.memlog" 2>/dev/null || true
    echo "memlog samples:  $(wc -l < "$OUT.memlog" 2>/dev/null || echo 0)"
    echo "dmesg GPU faults:"
    dmesg 2>/dev/null | grep -iE 'gpuvm|ring timeout|device lost|gpu reset|not enough memory for command submission|amdgpu.*(error|fault|reset)' | tail -20 || true
    echo "dmesg tail:"
    dmesg 2>/dev/null | tail -12 || true
} >> "$OUT.postrun" 2>&1

echo "vk-test-guard: exit=$rc gtt_peak=$((PEAK_GTT / 1073741824))GiB mem_avail_min=${MIN_AVAIL}MiB (report: $OUT.postrun)"
exit "$rc"
