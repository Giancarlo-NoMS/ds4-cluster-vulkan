#!/usr/bin/env bash
# Qwen PLE resident A/B on the production CLI decode path with MTP SPEC OFF.
# This is the harness of the promoted single-node baseline (~14.5-15 t/s),
# not the ds4-bench harness.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

A="${A:-docs/audits/artifacts/qwen-ple-resident-20260918}"
M="${M:-/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf}"
MTP="${MTP:-/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf}"
PROMPT="${PROMPT:-docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt}"
CTX="${CTX:-4096}"
GEN="${GEN:-128}"
REPS="${REPS:-2}"
TAG="${TAG:-}"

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
    DS4_MTP_SPEC_DISABLE=1
)

run_cell() {
    local name="$1" mode="$2"
    local -a mode_env=(DS4_QWEN_PLE_RESIDENT=0)
    if [ "$mode" = "resident" ]; then
        mode_env=(DS4_QWEN_PLE_RESIDENT=1)
    fi
    local -a prof_env=()
    if [ "${PROFILE:-0}" = "1" ]; then
        prof_env=(DS4_QWEN_PROFILE=1 DS4_QWEN_PLE_IO_PROFILE=1)
    fi
    echo "[$(date -Is)] cell=$name mode=$mode"
    setsid env LD_LIBRARY_PATH=. timeout 2400s \
        bash scripts/vk-test-guard.sh "$A/$name-snap.txt" "ple-cli $name" -- \
        bash tools/run_with_monitor.sh "$A" "$name" -- \
        env "${POLICY[@]}" "${mode_env[@]}" "${prof_env[@]}" \
            ./ds4 --vulkan --raw -m "$M" --mtp "$MTP" --qwen-mtp-internal \
            --qwen-mtp-k 1 --mtp-draft 2 --prompt-file "$PROMPT" \
            -c "$CTX" -n "$GEN" --temp 0 --seed 42 \
        >> "$A/campaign-cli-mtpoff.driver.log" 2>&1
    echo "[$(date -Is)] cell=$name rc=$?"
}

local_tag="$TAG"; if [ -n "$local_tag" ]; then local_tag="-$local_tag"; fi
for r in $(seq 1 "$REPS"); do
    if [ "${REVERSE:-0}" = "1" ]; then
        run_cell "climtpoff${local_tag}-resident-r${r}"  resident
        run_cell "climtpoff${local_tag}-streaming-r${r}" streaming
    else
        run_cell "climtpoff${local_tag}-streaming-r${r}" streaming
        run_cell "climtpoff${local_tag}-resident-r${r}"  resident
    fi
done
