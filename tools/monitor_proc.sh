#!/usr/bin/env bash
# monitor_proc.sh PID OUT [DURATION_S] [INTERVAL_S]
#
# Low-perturbation sampler.  IMPORTANT: reading /proc/PID/smaps_rollup while
# a Vulkan model process is generating costs ~20% throughput on this host
# (the rollup walks the ~79 GB mapping and contends with GPU page faults).
# smaps sampling is therefore opt-in: set DS4_MON_SMAPS=1 for a diagnostic
# run that is NOT used as a benchmark.
set -u
PID="${1:?pid}"
OUT="${2:?out}"
DUR="${3:-0}"
INT="${4:-1}"
SAMPLE_SMAPS="${DS4_MON_SMAPS:-0}"
mkdir -p "$(dirname "$OUT")"
: > "$OUT"

gtt_path=""
for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    [ -r "$f" ] && gtt_path="$f" && break
done

t0=$(date +%s.%N)
echo "# t_s VmRSS RssAnon RssFile RssShmem VmSize VmHWM VmPeak VmData VmSwap minflt majflt rchar wchar read_bytes write_bytes Rss Pss PD PC SC SD MemAvailable_kB Cached_kB GTT smaps=$SAMPLE_SMAPS" >> "$OUT"
while kill -0 "$PID" 2>/dev/null; do
    now=$(date +%s.%N)
    t=$(awk -v a="$now" -v b="$t0" 'BEGIN{printf "%.3f", a-b}')
    status=$(awk '
        /^VmPeak:/      {vp=$2}
        /^VmSize:/      {vs=$2}
        /^VmRSS:/       {vr=$2}
        /^RssAnon:/     {ra=$2}
        /^RssFile:/     {rf=$2}
        /^RssShmem:/    {rs=$2}
        /^VmHWM:/       {vh=$2}
        /^VmData:/      {vd=$2}
        /^VmSwap:/      {vw=$2}
        END {printf "%s %s %s %s %s %s %s %s %s", vr, ra, rf, rs, vs, vh, vp, vd, vw}
    ' /proc/$PID/status 2>/dev/null)
    statf=$(awk '{print $10, $12}' /proc/$PID/stat 2>/dev/null)
    iof=$(awk '/^rchar:/ {rc=$2} /^wchar:/ {wc=$2} /^read_bytes:/ {rb=$2} /^write_bytes:/ {wb=$2} END {printf "%s %s %s %s", rc, wc, rb, wb}' /proc/$PID/io 2>/dev/null)
    sm="0 0 0 0 0 0"
    if [ "$SAMPLE_SMAPS" = "1" ]; then
        sm=$(awk '/^Rss:/ {rss=$2} /^Pss:/ {pss=$2} /^Private_Dirty:/ {pd=$2} /^Private_Clean:/ {pc=$2} /^Shared_Clean:/ {sc=$2} /^Shared_Dirty:/ {sd=$2} END {printf "%s %s %s %s %s %s", rss, pss, pd, pc, sc, sd}' /proc/$PID/smaps_rollup 2>/dev/null)
        [ -z "$sm" ] && sm="0 0 0 0 0 0"
    fi
    ma=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null)
    ca=$(awk '/^Cached:/ {print $2}' /proc/meminfo 2>/dev/null)
    gtt=$(cat "$gtt_path" 2>/dev/null || echo 0)
    echo "$t $status $statf $iof $sm $ma $ca $gtt" >> "$OUT"
    if [ "$DUR" != "0" ]; then
        stop=$(awk -v n="$now" -v b="$t0" -v d="$DUR" 'BEGIN{print (n-b>=d)?1:0}')
        [ "$stop" = "1" ] && break
    fi
    sleep "$INT"
done
echo "# end $(date -Is)" >> "$OUT"
