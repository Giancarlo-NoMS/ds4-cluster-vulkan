#!/usr/bin/env bash
# run_with_monitor.sh OUTDIR NAME -- command args...
# Runs the command, samples /proc/$PID, captures stdout/stderr separately,
# and records pre/post memory + PLE page-cache residency.
set -u
OUTDIR="${1:?outdir}"; shift
NAME="${1:?name}"; shift
[ "${1:-}" = "--" ] && shift
mkdir -p "$OUTDIR"
LOG="$OUTDIR/$NAME.log"
STDOUT="$OUTDIR/$NAME.stdout"
MON="$OUTDIR/$NAME.monitor"

M2="/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf"
PLE_OFF=364584960
PLE_LEN=28800138240
TOOLS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

{
  echo "cmd: $*"
  echo "start: $(date -Is)"
  echo "--- meminfo before ---"
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|Dirty|Committed_AS):' /proc/meminfo
  echo "--- gtt before ---"
  cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null
  echo "--- PLE page cache before ---"
  "$TOOLS/pageres" resident "$M2" "$PLE_OFF" "$PLE_LEN"
} > "$OUTDIR/$NAME.pre"

"$@" > "$STDOUT" 2> "$LOG" &
PID=$!
echo "$PID" > "$OUTDIR/$NAME.pid"
"$TOOLS/monitor_proc.sh" "$PID" "$MON" 0 1 &
MONPID=$!
wait "$PID"; RC=$?
kill "$MONPID" 2>/dev/null
wait "$MONPID" 2>/dev/null

{
  echo "rc: $RC"
  echo "end: $(date -Is)"
  echo "--- meminfo after ---"
  grep -E '^(MemTotal|MemFree|MemAvailable|Cached|Dirty|Committed_AS):' /proc/meminfo
  echo "--- gtt after ---"
  cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null
  echo "--- PLE page cache after ---"
  "$TOOLS/pageres" resident "$M2" "$PLE_OFF" "$PLE_LEN"
} > "$OUTDIR/$NAME.post"

echo "rc=$RC name=$NAME log=$LOG"
exit "$RC"
