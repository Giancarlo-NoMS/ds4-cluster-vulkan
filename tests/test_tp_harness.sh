#!/usr/bin/env bash
# tests/test_tp_harness.sh — CPU-only contract tests for the A10 harness.
#
# A10 (AUDIT-2026-09-23 §6): the TP A/B harness must reject every invalid
# result instead of publishing success.  These tests run tp-cm-run.sh with
# fake ds4/ssh/dmesg commands and assert the verdict + exit status for:
# leader failure, worker busy, unavailable SSH, a fresh ring reset, a
# missing log, an unexpected kernel path and the happy path.  No GPU, no
# model, no network.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ART=$ROOT/docs/handoffs/artifacts/deepseek-prefill-coopmat-20260923
HARNESS=$ART/tp-cm-run.sh
VERIFIER=$ART/tp-cm-verify.sh
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
check() { # check NAME EXPECTED ACTUAL
    if [ "$2" = "$3" ]; then
        PASS=$((PASS + 1))
        echo "ok   - $1"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL - $1 (expected '$2', got '$3')"
    fi
}

setup_case() { # setup_case NAME MODE ARM
    local name=$1 mode=$2 arm=$3
    local d=$TMP/$name
    mkdir -p "$d/fakebin"
    printf '%s\n' "$mode" > "$d/mode"
    : > "$d/promessi-tp1024.txt"
    cp "$VERIFIER" "$d/tp-cm-verify.sh"
    chmod +x "$d/tp-cm-verify.sh"

    cat > "$d/fakebin/ds4" <<'EOS'
#!/usr/bin/env bash
MODE=$(cat "$FAKE_DIR/mode")
case "$MODE" in
leader-fails)   echo "ds4: fake leader failed" >&2; exit 1 ;;
log-missing)    exit 0 ;;
kernel-unexpected) echo "ds4: MoE Q8_K experts (par TILE_M=8, down TILE_M=4 agrupado)" ; exit 0 ;;
*)              cat "$FAKE_DIR/leader.log"; exit 0 ;;
esac
EOS
    cat > "$d/fakebin/fake-ssh" <<'EOS'
#!/usr/bin/env bash
cmd=$1
MODE=$(cat "$FAKE_DIR/mode")
case "$cmd" in
*"echo busy"*)
    if [ "$MODE" = worker-busy ]; then echo busy; else echo clean; fi
    exit 0 ;;
esac
[ "$MODE" = ssh-unavailable ] && exit 255
case "$cmd" in
*dmesg*)
    n=$(cat "$FAKE_DIR/dmesg_calls" 2>/dev/null || echo 0)
    echo $((n + 1)) > "$FAKE_DIR/dmesg_calls"
    if [ "$MODE" = reset-new ] && [ "$n" -ge 1 ]; then
        echo "ring gfx_0.0.0 timeout"
    fi
    exit 0 ;;
*sha256sum*) cat "$FAKE_DIR/worker_hash"; exit 0 ;;
*setsid*)    echo 4242; exit 0 ;;
*"cat "*)
    case "$cmd" in
    *worker.exit*) echo 0 ;;
    *worker.log*)  [ "$MODE" = log-missing ] || cat "$FAKE_DIR/worker.log" ;;
    esac
    exit 0 ;;
*"pgrep -x ds4"*) exit 1 ;;
*kill*) exit 0 ;;
*) exit 0 ;;
esac
EOS
    cat > "$d/fakebin/pgrep" <<'EOS'
#!/usr/bin/env bash
exit 1
EOS
    cat > "$d/fakebin/dmesg" <<'EOS'
#!/usr/bin/env bash
cat "$FAKE_DIR/local_dmesg" 2>/dev/null || true
EOS
    chmod +x "$d/fakebin/ds4" "$d/fakebin/fake-ssh" "$d/fakebin/pgrep" "$d/fakebin/dmesg"
    : > "$d/local_dmesg"
    cat > "$d/leader.log" <<'EOS'
ds4: MoE Q8_K experts (par TILE_M=8, down TILE_M=4 agrupado, integer dot, exact quantizer; n_tok=1024)
ds4: attn prefill COOPMAT kernel (n_q=1024, n_kv=128, n_comp=256, topk=0, ring=0)
ds4: dispatch counters attn_dense=0 attn_tiled=0 attn_coopmat=430 attn_skip=0 moe_q8k=430
prefill: 50.0 t/s
EOS
    cp "$d/leader.log" "$d/worker.log"
    sha256sum "$d/fakebin/ds4" | awk '{print $1}' > "$d/worker_hash"
    echo "$d"
}

run_case() { # run_case NAME ARM -> exports FAKE_DIR, DS4_* and runs harness
    local name=$1 arm=$2 d=$TMP/$1
    FAKE_DIR="$d" \
    PATH="$d/fakebin:$PATH" \
    DS4_ARTIFACT_DIR="$d" \
    DS4_SSH_CMD="$d/fakebin/fake-ssh" \
    DS4_DMESG_CMD="$d/fakebin/dmesg" \
    DS4_LEADER_BIN="$d/fakebin/ds4" \
    DS4_HARNESS_FAKE_WAIT=2 \
    LABEL="$name" \
        "$HARNESS" "$arm" 1024 >/dev/null 2>&1
}

verdict() { grep -m1 '^verdict=' "$TMP/$1/status-$1.txt" | cut -d= -f2-; }

# 1) leader failure: non-zero exit, FAIL verdict.
d=$(setup_case leader-fails leader-fails tp-q8k-cm)
run_case leader-fails tp-q8k-cm; rc=$?
check "leader-fails exit" "nonzero" "$([ $rc -ne 0 ] && echo nonzero || echo zero)"
check "leader-fails verdict" "FAIL" "$(verdict leader-fails | cut -d: -f1)"

# 2) worker busy: abort before the leader runs.
d=$(setup_case worker-busy worker-busy tp-q8k-cm)
run_case worker-busy tp-q8k-cm; rc=$?
check "worker-busy exit" "3" "$rc"
check "worker-busy verdict" "FAIL:worker-busy" "$(verdict worker-busy)"
check "worker-busy no leader log" "absent" "$([ -s "$d/tp-worker-busy-leader.log" ] && echo present || echo absent)"

# 3) SSH unavailable: reject, never treat as a finished worker.
d=$(setup_case ssh-unavailable ssh-unavailable tp-q8k-cm)
run_case ssh-unavailable tp-q8k-cm; rc=$?
check "ssh-unavailable exit" "nonzero" "$([ $rc -ne 0 ] && echo nonzero || echo zero)"
check "ssh-unavailable verdict" "FAIL" "$(verdict ssh-unavailable | cut -d: -f1)"

# 4) fresh ring reset on the worker invalidates the run.
d=$(setup_case reset-new reset-new tp-q8k-cm)
run_case reset-new tp-q8k-cm; rc=$?
check "reset-new exit" "nonzero" "$([ $rc -ne 0 ] && echo nonzero || echo zero)"
check "reset-new verdict" "FAIL" "$(verdict reset-new | cut -d: -f1)"
check "reset-new reason" "yes" "$(verdict reset-new | grep -q 'ring-worker-delta=1' && echo yes || echo no)"

# 5) missing log: empty leader log rejects.
d=$(setup_case log-missing log-missing tp-q8k-cm)
run_case log-missing tp-q8k-cm; rc=$?
check "log-missing exit" "nonzero" "$([ $rc -ne 0 ] && echo nonzero || echo zero)"
check "log-missing reason" "yes" "$(verdict log-missing | grep -q 'leader-log-empty' && echo yes || echo no)"

# 6) unexpected kernel: arm expects CM, log has none.
d=$(setup_case kernel-unexpected kernel-unexpected tp-q8k-cm)
run_case kernel-unexpected tp-q8k-cm; rc=$?
check "kernel-unexpected exit" "nonzero" "$([ $rc -ne 0 ] && echo nonzero || echo zero)"
check "kernel-unexpected reason" "yes" "$(verdict kernel-unexpected | grep -q 'leader-cm-missing' && echo yes || echo no)"

# 7) happy path: all contract fields hold.
d=$(setup_case happy happy tp-q8k-cm)
run_case happy tp-q8k-cm; rc=$?
check "happy exit" "0" "$rc"
check "happy verdict" "OK" "$(verdict happy)"

echo "test_tp_harness: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] || exit 1
exit 0
