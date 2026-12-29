#!/usr/bin/env bash
# run_mtp_ep_7b.sh — phase 7b EP MTP qualification pair run.
#
# The leader loads the Qwen MTP predictor through the test-only
# --qwen-mtp-internal escape hatch (public --mtp stays fail-closed); the
# worker runs the same EP target WITHOUT the predictor and serves the
# BEGIN_VERIFY/VERIFY_RESULT/COMMIT_ACK transaction.
#
# Usage:
#   scripts/run_mtp_ep_7b.sh <label> <prompt-file|-> [extra args...]
#
# Env:
#   PCT CTX N K            expert percent / ctx / output limit / qwen-mtp-k
#   TPENV TPENV_WORKER     env prefix for each rank (default: EP + splits)
#   LEADER_EXTRA           extra leader-only args (string)
#   MTP_PATH               predictor GGUF
#   DS4_EP7B_ART           artifact dir (default docs/handoffs/artifacts/qwen-mtp-phase7b-20260917)
#
# Every leader run goes through scripts/vk-test-guard.sh (snapshot + memory
# watchdog + post-run dmesg).  The worker is drained and monitored like the
# frozen EP harness (worker log pulled at the end).

set -u

LABEL="${1:-}"
if [ -z "$LABEL" ]; then
    echo "usage: $0 <label> <prompt-file|-> [extra args...]" >&2
    exit 2
fi
shift
PFILE="${1:-}"
if [ "$#" -gt 0 ]; then shift; fi
EXTRA=("$@")

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ART="${DS4_EP7B_ART:-$ROOT/docs/handoffs/artifacts/qwen-mtp-phase7b-20260917}"
mkdir -p "$ART"

PCT="${PCT:-50}"
CTX="${CTX:-4096}"
N="${N:-8}"
K="${K:-1}"
MTP_PATH="${MTP_PATH:-/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}"
QWEN_LOCAL=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
QWEN_REMOTE=/home/giancarlo/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
WORKER=root@10.10.10.2
TPENV="${TPENV:-DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4 DS4_QWEN_EFFECTIVE_TRACE=1}"
TPENV_WORKER="${TPENV_WORKER:-$TPENV}"

PARGS=()
if [ -n "$PFILE" ] && [ "$PFILE" != "-" ]; then PARGS=(--prompt-file "$PFILE"); fi
LEADER_MTP=(--mtp "$MTP_PATH" --qwen-mtp-internal --qwen-mtp-k "$K" --mtp-draft "$((K + 1))")
# MTP_OFF=1 runs the true pre-MTP control: no predictor is loaded and no
# teacher-forcing prime is paid (the `DS4_MTP_SPEC_DISABLE` OFF still loads
# and primes the predictor).
if [ "${MTP_OFF:-0}" = "1" ]; then
    LEADER_MTP=()
fi
wait_mem() { # host floor_mib label
    local host="$1" floor_mib="$2" label="$3" avail
    for _ in $(seq 1 120); do
        if [ "$host" = local ]; then
            avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
        else
            avail=$(ssh -o BatchMode=yes -o ConnectTimeout=2 "$host" \
                "awk '/^MemAvailable:/{print int(\$2/1024)}' /proc/meminfo" 2>/dev/null)
        fi
        if [ -n "$avail" ] && [ "$avail" -ge "$floor_mib" ]; then
            echo "[$LABEL] $label memory ready (${avail} MiB free)"
            return 0
        fi
        sleep 2
    done
    echo "[$LABEL] $label memory never reached floor; aborting" >&2
    return 1
}

# 0. force the TTM GPUReclaim pool back to the system on both ranks (the
# pool does not drain on its own after a ds4 exit; retaining it made the
# 11:55 desktop crash possible).  Then require free-memory floors.
DRAIN_ART="$ROOT/docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912"
[ -x "$DRAIN_ART/drain_local.sh" ] && "$DRAIN_ART/drain_local.sh" 62000 >/dev/null 2>&1 || true
[ -x "$DRAIN_ART/drain_worker.sh" ] && "$DRAIN_ART/drain_worker.sh" 38000 >/dev/null 2>&1 || true

wait_mem local 45000 leader || exit 1
wait_mem "$WORKER" 38000 worker || exit 1

# no stale process on either side; sync the exact binary to the worker
pkill -f 'tests/test_qwen|/ds4 ' 2>/dev/null || true
ssh -o BatchMode=yes "$WORKER" 'pkill -x ds4 2>/dev/null; sleep 1; pgrep -x ds4 || true' >/dev/null 2>&1 || true
scp -q "$ROOT/ds4" "$WORKER:/home/giancarlo/ds4/ds4" || {
    echo "[$LABEL] worker binary copy failed" >&2
    exit 1
}
LOCAL_SHA="$(sha256sum "$ROOT/ds4" | cut -d' ' -f1)"
REMOTE_SHA="$(ssh -o BatchMode=yes "$WORKER" 'sha256sum /home/giancarlo/ds4/ds4' 2>/dev/null | cut -d' ' -f1)"
if [ "$LOCAL_SHA" != "$REMOTE_SHA" ]; then
    echo "[$LABEL] worker binary hash mismatch ($LOCAL_SHA vs $REMOTE_SHA)" >&2
    exit 1
fi

: > "$ART/$LABEL-worker.log"
: > "$ART/$LABEL-worker-dmesg.log"
: > "$ART/$LABEL-worker-telemetry.log"

ssh -o BatchMode=yes -o ServerAliveInterval=5 "$WORKER" 'dmesg -w' \
    >"$ART/$LABEL-worker-dmesg.log" 2>&1 &
DPID=$!
ssh -o BatchMode=yes -o ServerAliveInterval=5 "$WORKER" bash -s \
    >"$ART/$LABEL-worker-telemetry.log" 2>&1 <<'REMOTE' &
while true; do
  ts=$(date +%s)
  gtt=$(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | sort -n | tail -1)
  mem=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  pids=$(pgrep -x ds4 | tr '\n' ',')
  echo "$ts mem_kb=$mem gtt=$gtt ds4=$pids"
  sleep 2
done
REMOTE
TPID=$!

MANIFEST="$ART/$LABEL-manifest.txt"
{
    echo "label=$LABEL"
    echo "date=$(date -Is)"
    echo "pct=$PCT ctx=$CTX n=$N k=$K pfile=$PFILE"
    echo "tpenv=$TPENV"
    echo "tpenv_worker=$TPENV_WORKER"
    echo "leader_bin_sha256=$LOCAL_SHA"
    echo "leader_ds4_src_sha256=$(sha256sum "$ROOT/ds4.c" | cut -d' ' -f1)"
    echo "leader_ds4_tp_src_sha256=$(sha256sum "$ROOT/ds4_tp.c" | cut -d' ' -f1)"
    echo "leader_ds4_tp_h_sha256=$(sha256sum "$ROOT/ds4_tp.h" | cut -d' ' -f1)"
    echo "mtp_path=$MTP_PATH"
    echo "mtp_sha256=$(sha256sum "$MTP_PATH" | cut -d' ' -f1)"
    echo "--- leader DS4_* env ---"
    env | grep -E '^DS4_' | sort
} > "$MANIFEST" 2>&1

# 1. leader under the guard (snapshot + watchdog), in the background
"$ROOT/scripts/vk-test-guard.sh" "$ART/$LABEL-leader-snap.txt" "$LABEL leader MTP EP" -- \
    env $TPENV ./ds4 --vulkan --raw --role coordinator --tensor-parallel \
    --listen 10.10.10.1 50052 --rdma-device rocep1s0f0 --rdma-gid-index 4 \
    --tp-expert-percent "$PCT" -m "$QWEN_LOCAL" "${PARGS[@]}" -c "$CTX" -n "$N" \
    --temp 0 --seed 42 "${LEADER_MTP[@]}" "${EXTRA[@]}" \
    >"$ART/$LABEL-leader.stdout" 2>"$ART/$LABEL-leader.log" &
LPID=$!
echo "[$LABEL] leader (guarded) pid=$LPID"

ready=0
for _ in $(seq 1 300); do
    if grep -aq "waiting for worker" "$ART/$LABEL-leader.log" 2>/dev/null; then
        ready=1
        break
    fi
    if ! kill -0 "$LPID" 2>/dev/null; then
        echo "[$LABEL] leader died before listening" >&2
        break
    fi
    sleep 1
done
if [ "$ready" != "1" ]; then
    kill "$LPID" 2>/dev/null || true
    ssh -o BatchMode=yes "$WORKER" 'pkill -x dmesg' >/dev/null 2>&1 || true
    exit 1
fi
echo "[$LABEL] leader listening; starting worker"

# 2. worker (no predictor, no MTP args)
WCMD="cd /home/giancarlo/ds4 && env $TPENV_WORKER nohup ./ds4 --vulkan --raw --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent $PCT -m $QWEN_REMOTE -c $CTX -n $N --temp 0 --seed 42 \
  ${EXTRA[*]} > /home/giancarlo/qwen-mtp-7b-worker.log 2>&1 & echo \$!"
WPID="$(ssh -o BatchMode=yes "$WORKER" "$WCMD" 2>/dev/null | tail -1)"
echo "[$LABEL] worker pid=$WPID"

# 3. wait for the leader (hard cap 1200 s)
rc=0
for _ in $(seq 1 1200); do
    if ! kill -0 "$LPID" 2>/dev/null; then
        wait "$LPID"
        rc=$?
        break
    fi
    sleep 1
done
if kill -0 "$LPID" 2>/dev/null; then
    echo "[$LABEL] leader timeout; killing" >&2
    kill "$LPID" 2>/dev/null || true
    sleep 3
    kill -9 "$LPID" 2>/dev/null || true
    rc=124
fi

# 4. reap remote monitors and pull the worker log
kill "$DPID" "$TPID" 2>/dev/null || true
ssh -o BatchMode=yes "$WORKER" 'pkill -x dmesg 2>/dev/null; sleep 0.2; pkill -x ds4 2>/dev/null' >/dev/null 2>&1 || true
SCP_OK=1
for _ in $(seq 1 60); do
    if scp -q "$WORKER:/home/giancarlo/qwen-mtp-7b-worker.log" "$ART/$LABEL-worker.log" 2>/dev/null; then
        SCP_OK=0
        break
    fi
    sleep 2
done
[ "$SCP_OK" = 0 ] || echo "[$LABEL] worker log copy failed" >&2

echo "[$LABEL] leader rc=$rc"
echo "[$LABEL] artifacts: $ART/$LABEL-*"
exit "$rc"
