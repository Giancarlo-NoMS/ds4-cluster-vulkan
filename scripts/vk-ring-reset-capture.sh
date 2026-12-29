#!/usr/bin/env bash
# vk-ring-reset-capture.sh LABEL -- CMD...
#
# A12 (AUDIT-2026-09-23 §6): capture the context around a suspected ring
# reset / GPUVM fault so the mechanism can be separated instead of being
# merged into one "the GPU hung" story.  The tool records boot_id, uptime,
# GTT and the amdgpu dmesg DELTA classified by fault family (watchdog ring
# timeout, GPUVM page fault, command-submission OOM, job reset), plus the
# host/worker PIDs of the command.  It is diagnostic only: the exit status
# is the wrapped command's status.
#
# Usage:
#   scripts/vk-ring-reset-capture.sh LABEL -- ./ds4 ... 
#   DS4_CAPTURE_REMOTE=root@10.10.10.2 scripts/vk-ring-reset-capture.sh ...
#
# Output: $OUT_DIR/capture-$LABEL-<date>.txt (default: cwd).
set -u
LABEL=${1:?usage: vk-ring-reset-capture.sh LABEL -- CMD...}
shift
[ "${1:-}" = "--" ] && shift
OUT_DIR=${OUT_DIR:-$PWD}
DMESG_CMD=${DS4_DMESG_CMD:-dmesg}
REMOTE=${DS4_CAPTURE_REMOTE:-}
STAMP=$(date +%Y%m%d-%H%M%S)
REPORT=$OUT_DIR/capture-$LABEL-$STAMP.txt

gtt_path() {
    for c in /sys/class/drm/card*/device/mem_info_gtt_used; do
        [ -r "$c" ] && { cat "$c"; return; }
    done
    echo unknown
}

snapshot() { # snapshot HOST
    local host=$1
    {
        echo "== $host snapshot =="
        echo "date=$(date -Is) boot_id=$(cat /proc/sys/kernel/random/boot_id)"
        echo "uptime=$(cut -d' ' -f1 /proc/uptime)s"
        echo "gtt_used=$(gtt_path)"
        echo "mem_available_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
        if [ -n "$REMOTE" ] && [ "$host" = remote ]; then
            timeout 30 ssh -o BatchMode=yes "$REMOTE" \
                'echo "date=$(date -Is) boot_id=$(cat /proc/sys/kernel/random/boot_id)"; \
                 echo "uptime=$(cut -d" " -f1 /proc/uptime)s"; \
                 for c in /sys/class/drm/card*/device/mem_info_gtt_used; do [ -r "$c" ] && echo "gtt_used=$(cat $c)"; done; \
                 echo "mem_available_kb=$(awk "/MemAvailable/{print \$2}" /proc/meminfo)"' 2>/dev/null
        fi
    } >> "$REPORT"
}

dmesg_dump() {
    if [ -n "$REMOTE" ] && [ "$1" = remote ]; then
        timeout 30 ssh -o BatchMode=yes "$REMOTE" "$DMESG_CMD 2>/dev/null" 2>/dev/null
    else
        $DMESG_CMD 2>/dev/null
    fi
}

classify() { # classify FILE
    local f=$1
    local entry re label n
    for entry in \
        'ring gfx_[0-9.]+ timeout;watchdog/ring timeout' \
        'GPUVM fault;GPUVM page fault' \
        'Not enough memory for command submission;command submission OOM' \
        'amdgpu.*reset;amdgpu job/ring reset' \
        'Xorg;Xorg/desktop abort' \
        'VM_L2_PROTECTION_FAULT;protection fault' \
        'fence timeout;fence timeout'; do
        re=${entry%%;*}
        label=${entry#*;}
        n=$(grep -Eic "$re" "$f" || true)
        echo "  $label: $n"
    done
}

: > "$REPORT"
echo "# vk-ring-reset-capture LABEL=$LABEL cmd=$*" >> "$REPORT"
echo "# host=$(hostname) remote=${REMOTE:-none}" >> "$REPORT"
snapshot host
[ -n "$REMOTE" ] && snapshot remote
PRE_LINES=$(dmesg_dump host | wc -l)
PRE_REMOTE_LINES=0
[ -n "$REMOTE" ] && PRE_REMOTE_LINES=$(dmesg_dump remote | wc -l)

T0=$(date +%s)
"$@" >> "$REPORT" 2>&1
RC=$?
T1=$(date +%s)
echo "== command: rc=$RC wall=$((T1 - T0))s ==" >> "$REPORT"

POST=$(mktemp)
dmesg_dump host | tail -n "+$((PRE_LINES + 1))" > "$POST"
echo "== host dmesg delta ==" >> "$REPORT"
classify "$POST" >> "$REPORT"
cat "$POST" >> "$REPORT"
if [ -n "$REMOTE" ]; then
    POSTR=$(mktemp)
    dmesg_dump remote | tail -n "+$((PRE_REMOTE_LINES + 1))" > "$POSTR"
    echo "== remote dmesg delta ==" >> "$REPORT"
    classify "$POSTR" >> "$REPORT"
    cat "$POSTR" >> "$REPORT"
    rm -f "$POSTR"
fi
rm -f "$POST"

snapshot host
[ -n "$REMOTE" ] && snapshot remote
echo "report: $REPORT" >&2
exit "$RC"
