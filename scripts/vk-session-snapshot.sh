#!/usr/bin/env bash
# vk-session-snapshot.sh — pre-flight session state snapshot before any
# Vulkan/GPU test on this machine.
#
# Purpose: if the RADV/amdgpu driver hangs, resets, or takes the desktop down,
# this file is the "before" reference needed to tell what changed, what was
# resident, how much memory was free, and how to recover the session.
#
# Usage:
#   scripts/vk-session-snapshot.sh OUTPUT_FILE [LABEL] [-- command args...]
#
# Examples:
#   scripts/vk-session-snapshot.sh /tmp/before-ds4.txt "ds4 ctx2048 profile" \
#       -- ./ds4-bench -m model.gguf --ctx-max 2048
#
# Always run this immediately before the GPU command.  Pair it with a
# `dmesg` snapshot right after the run (the audit artifacts convention) and
# diff the GPU-fault signature block.

set -u

OUT="${1:-}"
if [ -z "$OUT" ]; then
    echo "usage: $0 OUTPUT_FILE [LABEL] [-- cmd...]" >&2
    exit 2
fi
shift || true
LABEL="${1:-unspecified}"
if [ "$#" -gt 0 ]; then shift; fi
if [ "${1:-}" = "--" ]; then shift; fi
CMD=("$@")

mkdir -p "$(dirname "$OUT")" 2>/dev/null || true

{
    echo "=== vk-session-snapshot ==="
    echo "label:    $LABEL"
    echo "date:     $(date -Is)"
    echo "host:     $(hostname)"
    echo "uptime:   $(uptime)"
    echo "kernel:   $(uname -a)"
    echo "loadavg:  $(cat /proc/loadavg)"
    echo "nproc:    $(nproc)"
    echo
    echo "=== command that will run ==="
    if [ "${#CMD[@]}" -gt 0 ]; then
        printf ' %q' "${CMD[@]}"
        echo
    else
        echo "(none given)"
    fi
    echo
    echo "=== memory ==="
    free -m
    grep -E '^(MemTotal|MemFree|MemAvailable|Cached|Dirty|SwapTotal|SwapFree|Committed_AS):' /proc/meminfo
    echo
    echo "=== gpu devices ==="
    for f in /sys/class/drm/card*/device/{vendor,device,uevent}; do
        [ -r "$f" ] && echo "--- $f" && cat "$f" 2>/dev/null | head -20
    done
    echo "--- busy/vram (if exported by amdgpu)"
    for f in /sys/class/drm/card*/device/{gpu_busy_percent,mem_info_vram_used,mem_info_vram_total,mem_info_gtt_used}; do
        [ -r "$f" ] && printf '%s: %s\n' "$f" "$(cat "$f" 2>/dev/null)"
    done
    echo "--- amdgpu module params"
    for f in /sys/module/amdgpu/parameters/*; do
        [ -r "$f" ] && printf '%s=%s\n' "$(basename "$f")" "$(cat "$f" 2>/dev/null)"
    done
    echo "--- /dev/dri"
    ls -l /dev/dri 2>/dev/null
    echo
    echo "=== vulkan summary ==="
    if command -v vulkaninfo >/dev/null 2>&1; then
        vulkaninfo --summary 2>&1 | grep -E 'apiVersion|driverVersion|driverName|driverInfo|deviceName|deviceType|conformanceVersion' | head -20
    else
        echo "vulkaninfo not installed"
    fi
    echo
    echo "=== display session ==="
    echo "XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-?} DISPLAY=${DISPLAY:-?} WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-?}"
    who 2>/dev/null || true
    loginctl list-sessions --no-legend 2>/dev/null | head -10 || true
    echo
    echo "=== resident gpu-ish processes (top rss) ==="
    pgrep -a -f 'ds4|llama|ollama|vllm|radv|vulkan' 2>/dev/null | head -20 || true
    ps -eo pid,ppid,rss,etime,comm --sort=-rss 2>/dev/null | head -16
    echo
    echo "=== build state ==="
    REPO="$(cd "$(dirname "$0")/.." && pwd)"
    echo "repo: $REPO"
    git -C "$REPO" rev-parse HEAD 2>/dev/null || echo "git rev-parse failed"
    echo "worktree changes: $(git -C "$REPO" status --short 2>/dev/null | wc -l)"
    for b in ds4 ds4-bench tests/test_qwen_vk_microbench; do
        if [ -x "$REPO/$b" ]; then
            echo "binary: $b  mtime=$(date -r "$REPO/$b" -Is)  sha256=$(sha256sum "$REPO/$b" | cut -c1-16)"
        fi
    done
    echo
    echo "=== existing gpu fault signatures (last 40) ==="
    dmesg 2>/dev/null | grep -iE 'gpuvm|ring timeout|device lost|gpu reset|amdgpu.*(error|fault|reset)|VK_ERROR_DEVICE_LOST' | tail -40 || true
    echo
    echo "=== dmesg tail (last 60) ==="
    dmesg 2>/dev/null | tail -60 || echo "dmesg unavailable"
    echo
    echo "=== recovery notes if the GPU/desktop hangs ==="
    echo "- resident test PIDs above can be killed with: pkill -f 'ds4-bench|test_qwen|qwen_native'"
    echo "- if amdgpu is wedged and the session is dead: try Ctrl+Alt+F3, then"
    echo "  'systemctl restart sddm' (or the display manager in use); otherwise"
    echo "  reboot with the power button.  Capture 'dmesg' before rebooting if at"
    echo "  all possible; the post-run snapshot is what identifies the fault."
    echo "- never run two model-resident processes concurrently on this machine"
    echo "  (previous OOM incident)."
} > "$OUT" 2>&1

echo "vk-session-snapshot: wrote $OUT ($(wc -l < "$OUT") lines)"
