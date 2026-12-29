#!/usr/bin/env bash
# stress-final-pair.sh — loop de stress dos finais (Qwen Q8_0 + DeepSeek Q4_K)
# no par TP 50/50.
#
# Uso: scripts/stress-final-pair.sh [iteracoes]   (0/omitido = infinito)
# Env: STRESS_MODELS=qwen,ds  STRESS_GEN=16  STRESS_CTX=2048
#      STRESS_PROMPT=<arquivo>  STRESS_ART=<dir>  STRESS_MAX_WAIT=1800
#      STRESS_MAX_SECONDS=0     para infinito; >0 encerra apos esse tempo
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MAX="${1:-0}"
case "$MAX" in ''|*[!0-9]*) echo "uso: $0 [iteracoes >= 0]"; exit 2;; esac
ART="${STRESS_ART:-$ROOT/docs/audits/artifacts/final-pair-stress-$(date +%Y%m%d)}"
mkdir -p "$ART/runs"
RES="$ART/stress-results.log"
GEN="${STRESS_GEN:-16}"
CTX="${STRESS_CTX:-2048}"
MODELS="${STRESS_MODELS:-qwen,ds}"
PROMPT="${STRESS_PROMPT:-$ROOT/docs/audits/artifacts/final-models-tp-ep-20261006/prompts/chat-long-1016.txt}"
W=10.10.10.2
MAXSEC="${STRESS_MAX_SECONDS:-0}"
case "$MAXSEC" in ''|*[!0-9]*) MAXSEC=0;; esac
T_START=$(date +%s)

worker_up() { timeout 8 ssh -o BatchMode=yes -o ConnectTimeout=4 root@$W true 2>/dev/null; }
wait_worker_back() {
  local t0=$(date +%s)
  while :; do
    if worker_up; then return 0; fi
    [ $(( $(date +%s) - t0 )) -gt "${STRESS_MAX_WAIT:-1800}" ] && return 1
    echo "[stress] worker inacessivel — aguardando (Ctrl-C aborta)" | tee -a "$RES"
    sleep 15
  done
}
wait_idle() {
  local t0=$(date +%s)
  while :; do
    [ $(( $(date +%s) - t0 )) -gt 120 ] && return 1
    sleep 3
  done
}

echo "[stress] inicio $(date -Is) models=$MODELS gen=$GEN ctx=$CTX maxsec=$MAXSEC art=$ART" | tee -a "$RES"

it=0
while :; do
  if [ "$MAXSEC" -gt 0 ] && [ $(( $(date +%s) - T_START )) -ge "$MAXSEC" ]; then break; fi
  it=$((it+1))
  [ "$MAX" -gt 0 ] && [ "$it" -gt "$MAX" ] && break
  for m in $(echo "$MODELS" | tr ',' ' '); do
    if [ "$MAXSEC" -gt 0 ] && [ $(( $(date +%s) - T_START )) -ge "$MAXSEC" ]; then break 2; fi
    wait_worker_back || { echo "[stress] worker nao voltou; saindo" | tee -a "$RES"; exit 2; }
    label="stress-$(date +%H%M%S)-$m$it"
    case "$m" in
      qwen) harness="qwen-q8"; tmo=420;;
      ds)   harness="deepseek-q4k"; tmo=600;;
      *) echo "[stress] modelo invalido: $m"; exit 2;;
    esac
    q="$ART/q-$label.queue"
    printf '%s\tenv RAW=0 THINK_ARGS=--nothink DS4_SKIP_MEM_GATE=1 PREFILL_CHUNK=512 GTT_BEFORE=1 DS4_RUN_TIMEOUT=%s LABEL=%s ARTIFACT_DIR=%s/runs scripts/tp-final-run.sh %s %s %s %s\n' \
      "$label" "$tmo" "$label" "$ART" "$harness" "$PROMPT" "$GEN" "$CTX" > "$q"
    t0=$(date +%s)
    scripts/vk-queue.sh --state "$ART/state-$label" "$q" >> "$ART/$label-driver.log" 2>&1
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    log="$ART/state-$label/$label.log"
    pre=$(grep -a 'prefill:.*t/s' "$log" 2>/dev/null | tail -1)
    md5=$(md5sum "$ART/runs/$label/stdout.txt" 2>/dev/null | cut -c1-8)
    v=$(grep -m1 verdict "$ART/runs/$label/status.txt" 2>/dev/null)
    printf '%s label=%s model=%s rc=%s wall=%ss md5=%s %s %s\n' \
      "$(date -Is)" "$label" "$m" "$rc" "$dt" "${md5:-none}" "${v:-}" "$pre" >> "$RES"
    echo "[stress] $label rc=$rc wall=${dt}s ${v:-} $pre"
  done
done
echo "[stress] fim $(date -Is) iteracoes=$it" | tee -a "$RES"
