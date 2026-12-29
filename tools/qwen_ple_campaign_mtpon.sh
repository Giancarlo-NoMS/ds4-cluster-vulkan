#!/usr/bin/env bash
# Qwen PLE resident campaign — MTP-ON (Phase E).
# Same optimized MTP policy in both cells; only the PLE row source changes.
# Exact MTP flags follow HANDOFF-2026-09-17-qwen-mtp-phase8-coding-fixture.md:
#   --mtp <mtp.gguf> --qwen-mtp-internal --qwen-mtp-k 1 --mtp-draft 2
#   --temp 0 --seed 42
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

A="${A:-docs/audits/artifacts/qwen-ple-resident-20260918}"
M="${M:-/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf}"
MTP="${MTP:-/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}"
PROMPT="${PROMPT:-docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt}"
CTX="${CTX:-4096}"
GEN="${GEN:-128}"
REPS="${REPS:-2}"
PROFILE="${PROFILE:-0}"
TAG="${TAG:-}"
REVERSE="${REVERSE:-0}"
mkdir -p "$A"

# Promoted MTP policy (HANDOFF-2026-09-19 §5).
POLICY=(
    DS4_QWEN_MTP_STATE_BANKS=1
    DS4_QWEN_MTP_VERIFY_BATCHED=full-exact
    DS4_QWEN_Q4_TM2=1
    DS4_QWEN_HC_TM2=1
    DS4_QWEN_Q5_TM2=1
    DS4_QWEN_Q6_TM2=1
    DS4_QWEN_GDN_SSM_OUT_BATCH=1
    DS4_QWEN_QSA_PROJ_BATCH=1
    DS4_QWEN_QSA_OUT_BATCH=1
    DS4_QWEN_Q6_F32_TM2=1
    DS4_QWEN_MTP_HEAD_TOPK=47149
    DS4_QWEN_MTP_MOE_DEVICE=1
    DS4_QWEN_TRACE_MTP=1
)

run_cell() {
    local name="$1" mode="$2" profile="$3"
    local -a mode_env=(DS4_QWEN_PLE_RESIDENT=0)
    if [ "$mode" = "resident" ]; then
        mode_env=(DS4_QWEN_PLE_RESIDENT=1)
    fi
    local -a prof_env=()
    if [ "$profile" = "1" ]; then
        prof_env=(DS4_QWEN_PROFILE=1 DS4_QWEN_PLE_IO_PROFILE=1)
    fi
    echo "[$(date -Is)] cell=$name mode=$mode profile=$profile"
    setsid env LD_LIBRARY_PATH=. timeout 2400s \
        bash scripts/vk-test-guard.sh "$A/$name-snap.txt" "ple-mtp $name" -- \
        bash tools/run_with_monitor.sh "$A" "$name" -- \
        env "${POLICY[@]}" "${mode_env[@]}" "${prof_env[@]}" \
            ./ds4 --vulkan --raw -m "$M" --mtp "$MTP" --qwen-mtp-internal \
            --qwen-mtp-k 1 --mtp-draft 2 --prompt-file "$PROMPT" \
            -c "$CTX" -n "$GEN" --temp 0 --seed 42 \
        >> "$A/campaign-mtpon.driver.log" 2>&1
    echo "[$(date -Is)] cell=$name rc=$?"
}

local_tag="$TAG"
if [ -n "$local_tag" ]; then local_tag="-$local_tag"; fi
for r in $(seq 1 "$REPS"); do
    if [ "$REVERSE" = "1" ]; then
        run_cell "mtpon${local_tag}-resident-r${r}"  resident  "$PROFILE"
        run_cell "mtpon${local_tag}-streaming-r${r}" streaming "$PROFILE"
    else
        run_cell "mtpon${local_tag}-streaming-r${r}" streaming "$PROFILE"
        run_cell "mtpon${local_tag}-resident-r${r}"  resident  "$PROFILE"
    fi
done
