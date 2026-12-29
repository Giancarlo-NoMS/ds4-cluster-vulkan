#!/usr/bin/env bash
# Phase 8 supplementary MTP-positive fixture: EP sweep OFF / K=1..4, N=256,
# prompt-ipv4 (fixed, archived next to this script).  Not part of the frozen
# baseline matrix; run only as a favorable-workload diagnostic.
set -u
cd /home/terminator/ds4
ART=${DS4_EP_ART:-docs/handoffs/artifacts/qwen-mtp-phase8-20260917}
PROMPT=$ART/prompt-ipv4.txt
BASE="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4 DS4_QWEN_EFFECTIVE_TRACE=1 DS4_QWEN_TRACE_MTP=1 DS4_QWEN_TP_EP_TRACE=1"

run_cell() {
    local label="$1" k="$2" extra="$3"
    echo "=== [$label] k=$k start $(date -Is)"
    DS4_EP7B_ART=$ART N=256 K=$k TPENV="$BASE $extra" \
        scripts/run_mtp_ep_7b.sh "$label" "$PROMPT"
    local rc=$?
    echo "=== [$label] k=$k done rc=$rc $(date -Is)"
    return "$rc"
}

run_cell coding-off 1 "DS4_MTP_SPEC_DISABLE=1" || exit 1
for k in 1 2 3 4; do
    run_cell "coding-k$k" "$k" "" || exit 1
done

echo "sweep complete $(date -Is)"
