#!/bin/sh
# Run one explicitly selected GPU test with a recoverable evidence bundle.
#
# Usage:
#   DS4_GPU_TEST_TIMEOUT_SEC=120 ./scripts/cluster_gpu_logged_test.sh \
#       parity ./tests/test_vulkan_parity
#
# The caller must perform the device-health check and choose the command. This
# wrapper never launches a model or enables a backend by itself.

set -u

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
LOG_ROOT=${DS4_GPU_LOG_ROOT:-"$ROOT/logs"}
TIMEOUT_SEC=${DS4_GPU_TEST_TIMEOUT_SEC:-120}
LABEL=${1:-}

if [ -z "$LABEL" ] || [ "$#" -lt 2 ]; then
    echo "usage: $0 LABEL COMMAND [ARGS...]" >&2
    exit 64
fi
shift

case "$LABEL" in
    *[!A-Za-z0-9._-]*)
        echo "invalid label: $LABEL" >&2
        exit 64
        ;;
esac

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$LOG_ROOT/${STAMP}-${LABEL}"
PRE="$OUT/context-pre.txt"
POST="$OUT/context-post.txt"
RUN="$OUT/stdout-stderr.log"
META="$OUT/command.txt"

umask 077
mkdir -p "$OUT"

collect_context() {
    file=$1
    {
        printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf 'hostname='; hostname
        printf 'id='; id
        printf 'uname='; uname -a
        printf '\n[device]\n'
        ls -l /dev/dri /dev/kfd 2>&1 || true
        for f in /sys/class/drm/card*/device/{uevent,driver/module/version}; do
            if [ -r "$f" ]; then
                printf '\n--- %s ---\n' "$f"
                cat "$f"
            fi
        done
        printf '\n[memory]\n'
        grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>&1 || true
        printf '\n[processes]\n'
        ps -eo pid,ppid,stat,etime,cmd --sort=pid 2>&1 || true
        printf '\n[kernel-warnings]\n'
        dmesg --level=err,warn --ctime 2>&1 | tail -120 || true
        printf '\n[relevant-environment]\n'
        env | LC_ALL=C sort | grep -E '^(DS4_|VK_|RADV_|AMD_|MESA_|ROCR_)' 2>&1 || true
        printf '\n[limits]\n'
        ulimit -a 2>&1 || true
        printf '\n[artifacts]\n'
        for f in \
            "$ROOT/tests/test_vulkan_parity" \
            "$ROOT/tests/test_vk_tp" \
            "$ROOT/tests/test_tp_verify_protocol"; do
            if [ -f "$f" ]; then sha256sum "$f"; fi
        done
    } >"$file" 2>&1
}

{
    printf 'root=%s\n' "$ROOT"
    printf 'log_dir=%s\n' "$OUT"
    printf 'timeout_sec=%s\n' "$TIMEOUT_SEC"
    printf 'command:'
    for arg in "$@"; do printf ' %s' "$arg"; done
    printf '\n'
} >"$META"

collect_context "$PRE"

trap '
    rc=$?
    collect_context "$POST"
    printf "exit_code=%s\n" "$rc" >>"$META"
    exit "$rc"
' EXIT HUP INT TERM

ulimit -c unlimited 2>/dev/null || true
set +e
timeout --foreground --signal=TERM --kill-after=10s "$TIMEOUT_SEC" "$@" >"$RUN" 2>&1
rc=$?
set -e
exit "$rc"
