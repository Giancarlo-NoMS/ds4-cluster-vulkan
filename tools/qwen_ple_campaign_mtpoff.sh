#!/usr/bin/env bash
# Qwen PLE resident campaign — MTP-OFF (Phase D).
# Paired/interleaved streaming vs resident on the ds4-bench decode path used
# in the llama.cpp comparison.  Always one model process at a time.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

A="${A:-docs/audits/artifacts/qwen-ple-resident-20260918}"
M="${M:-/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf}"
PROMPT="${PROMPT:-speed-bench/promessi_sposi.txt}"
CTX="${CTX:-512}"
GEN="${GEN:-64}"
REPS="${REPS:-2}"
PROFILE="${PROFILE:-0}"
mkdir -p "$A"

run_cell() {
    local name="$1" mode="$2" ctx="$3" gen="$4" profile="$5"
    local -a envs=()
    if [ "$mode" = "resident" ]; then
        envs+=(DS4_QWEN_PLE_RESIDENT=1)
    else
        envs+=(DS4_QWEN_PLE_RESIDENT=0)
    fi
    if [ "$profile" = "1" ]; then
        envs+=(DS4_QWEN_PROFILE=1 DS4_QWEN_PLE_IO_PROFILE=1)
    fi
    local alloc=$((ctx + gen + 1))
    echo "[$(date -Is)] cell=$name mode=$mode ctx=$ctx gen=$gen profile=$profile"
    setsid env LD_LIBRARY_PATH=. timeout 2400s \
        bash scripts/vk-test-guard.sh "$A/$name-snap.txt" "ple $name" -- \
        bash tools/run_with_monitor.sh "$A" "$name" -- \
        env "${envs[@]}" ./ds4-bench --vulkan -m "$M" \
            --prompt-file "$PROMPT" --ctx-start "$ctx" --ctx-max "$ctx" \
            --ctx-alloc "$alloc" --step-mul 4 --gen-tokens "$gen" \
            --csv "$A/$name.csv" \
        >> "$A/campaign-mtpoff.driver.log" 2>&1
    echo "[$(date -Is)] cell=$name rc=$?"
}

for r in $(seq 1 "$REPS"); do
    local_tag="${TAG:-}"
    if [ -n "$local_tag" ]; then local_tag="-$local_tag"; fi
    if [ "${REVERSE:-0}" = "1" ]; then
        run_cell "mtpoff-ctx${CTX}-resident${local_tag}-r${r}"  resident  "$CTX" "$GEN" "$PROFILE"
        run_cell "mtpoff-ctx${CTX}-streaming${local_tag}-r${r}" streaming "$CTX" "$GEN" "$PROFILE"
    else
        run_cell "mtpoff-ctx${CTX}-streaming${local_tag}-r${r}" streaming "$CTX" "$GEN" "$PROFILE"
        run_cell "mtpoff-ctx${CTX}-resident${local_tag}-r${r}"  resident  "$CTX" "$GEN" "$PROFILE"
    fi
done
