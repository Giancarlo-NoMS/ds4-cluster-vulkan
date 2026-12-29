#!/usr/bin/env bash
# stress_test.sh — Qwen TP-EP story2k stress loop (shared expert split)
#
# Uso:
#   ./stress_test.sh            loop infinito (Ctrl-C aborta o run e sai)
#   ./stress_test.sh 3          3 iteracoes e sai
#   ./stress_test.sh --check    so imprime o estado do worker e sai
#
# Ambiente:
#   STRESS_SPLIT=1|0           split do shared expert (default 0)
#   STRESS_TRANSPORT=rdma|tcp  transporte (default rdma)
#   STRESS_STOP_ON_RESET=1     sai no primeiro reset do worker
#                              (default: espera o worker voltar e continua)
#   STRESS_MIN_UPTIME=180      uptime minimo do worker antes de cada run (s)
#   STRESS_PFILE=/tmp/story2k.txt
#
# Saidas:
#   <art>/stress-test-results.log     uma linha por run (verdict, hash, t/s)
#   <art>/stress-<HHMMSS>-*           logs do monitor/harness de cada run
#   <art>/stress-<HHMMSS>-driver.log  saida do proprio script para aquele run
#
# O script nunca deixa o leader pendurado: se o worker parar de responder,
# o run e cortado na hora (WORKER-RESET) e a espera de reboot comeca.
set -u

REPO="$(cd "$(dirname "$0")" && pwd)"
ART="$REPO/docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912"
RESULTS="$ART/stress-test-results.log"
GTT_EXPECT=45097156608
MIN_UPTIME="${STRESS_MIN_UPTIME:-180}"
SPLIT="${STRESS_SPLIT:-0}"
TRANSPORT="${STRESS_TRANSPORT:-rdma}"
STOP_ON_RESET="${STRESS_STOP_ON_RESET:-0}"
PFILE="${STRESS_PFILE:-/tmp/story2k.txt}"
BASE_HASH="956b2bb277e47e60e26d35c603d57196d71d8ec3e94a974545335bf8d1a071fe"
SPLIT_HASH="aca76e5578520720ee78eb9138509a1b681bdcdcd6f69249ac37afb5a499de77"

worker_state() {
  timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=5 root@10.10.10.2 \
    'echo "$(awk "{print int(\$1)}" /proc/uptime) $(cat /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null) $(pgrep -x ds4 | wc -l)"' 2>/dev/null
}
worker_up() {
  timeout 8 ssh -o BatchMode=yes -o ConnectTimeout=4 root@10.10.10.2 true 2>/dev/null
}
kill_remote_ds4() {
  timeout 10 ssh -o BatchMode=yes -o ConnectTimeout=5 root@10.10.10.2 \
    'pkill -x ds4' 2>/dev/null
}

case "${1:-}" in
  -h|--help) sed -n '2,24p' "$0"; exit 0;;
  --check)
    st="$(worker_state)"
    if [ -z "$st" ]; then echo "worker DOWN/unreachable"; exit 1; fi
    set -- $st
    echo "worker up=${1:-?}s gtt=${2:-?} ds4=${3:-?} (esperado: up>=${MIN_UPTIME}s gtt=${GTT_EXPECT} ds4=0)"
    exit 0;;
esac

MAX_RUNS="${1:-0}"
case "$MAX_RUNS" in
  ''|*[!0-9]*) echo "uso: $0 [n_iteracoes|--check|--help]"; exit 2;;
esac

if [ ! -x "$ART/run_with_monitor.sh" ]; then
  echo "ERRO: $ART/run_with_monitor.sh nao encontrado/executavel"; exit 2
fi
if [ ! -f "$PFILE" ]; then
  head -c 9060 "$REPO/tests/long_context_story_prompt.txt" > "$PFILE" || exit 2
  echo "[stress] recriei $PFILE ($(wc -c < "$PFILE") bytes)"
fi

TPENV=""
[ "$SPLIT" = 1 ] && TPENV="DS4_QWEN_TP_SHARED_SPLIT=1"

CURRENT_PGID=""
cleanup() {
  echo
  echo "[stress] ABORTADO — encerrando run local"
  if [ -n "$CURRENT_PGID" ]; then
    kill -TERM -"$CURRENT_PGID" 2>/dev/null || kill -TERM "$CURRENT_PGID" 2>/dev/null
    sleep 2
    kill -KILL -"$CURRENT_PGID" 2>/dev/null
  fi
  pkill -x ds4 2>/dev/null
  kill_remote_ds4
  exit 130
}
trap cleanup INT TERM

wait_worker() {
  while :; do
    st="$(worker_state)"
    if [ -n "$st" ]; then
      set -- $st
      if [ "${1:-0}" -ge "$MIN_UPTIME" ] && [ "${2:-0}" = "$GTT_EXPECT" ] && [ "${3:-1}" = 0 ]; then
        echo "[stress] worker pronto: up=${1}s gtt=${2} ds4=0"
        return 0
      fi
      echo "[stress] worker ainda nao pronto: up=${1:-?}s gtt=${2:-?} ds4=${3:-?} (precisa up>=${MIN_UPTIME}s e gtt=${GTT_EXPECT})"
    else
      echo "[stress] worker inacessivel/resetando — aguardando boot (Ctrl-C aborta)"
    fi
    sleep 10
  done
}

run_one() {
  label="$1"
  t0=$(date +%s)
  echo "[stress] iniciando $label (split=$SPLIT transport=$TRANSPORT)"
  setsid env PCT=50 CTX=4096 N=32 PFILE="$PFILE" TPENV="$TPENV" \
    "$ART/run_with_monitor.sh" "$label" "$PFILE" --transport "$TRANSPORT" \
    > "$ART/$label-driver.log" 2>&1 &
  CURRENT_PGID=$!
  wf=0
  while kill -0 "$CURRENT_PGID" 2>/dev/null; do
    if worker_up; then wf=0; else wf=$((wf+1)); fi
    if [ "$wf" -ge 3 ]; then
      echo "[stress] $label: WORKER UNREACHABLE — cortando o run agora"
      kill -TERM -"$CURRENT_PGID" 2>/dev/null || kill -TERM "$CURRENT_PGID" 2>/dev/null
      sleep 2
      kill -KILL -"$CURRENT_PGID" 2>/dev/null
      wait "$CURRENT_PGID" 2>/dev/null
      CURRENT_PGID=""
      pkill -x ds4 2>/dev/null
      kill_remote_ds4
      return 100
    fi
    sleep 4
  done
  wait "$CURRENT_PGID"; rc=$?
  CURRENT_PGID=""
  t1=$(date +%s)
  hash=$(sha256sum "$ART/$label-leader.stdout" 2>/dev/null | cut -d' ' -f1)
  prefline=$(grep -a "prefill:" "$ART/$label-leader.log" 2>/dev/null | tail -1)
  ref_hash="$BASE_HASH"
  [ "$SPLIT" = 1 ] && ref_hash="$SPLIT_HASH"
  if [ "$rc" = 100 ]; then
    verdict="WORKER-RESET"
  elif [ "$rc" = 0 ] && [ -n "$hash" ]; then
    verdict="PASS"
    [ "$hash" = "$ref_hash" ] && verdict="PASS-BYTEID" || verdict="PASS-DIFF"
  else
    verdict="FAIL"
  fi
  echo "[stress] $label rc=$rc wall=$((t1-t0))s verdict=$verdict hash=${hash:-none}"
  [ -n "$prefline" ] && echo "[stress] $label $prefline"
  printf '%s label=%s rc=%s wall=%ss verdict=%s split=%s transport=%s hash=%s %s\n' \
    "$(date -Is)" "$label" "$rc" "$((t1-t0))" "$verdict" "$SPLIT" "$TRANSPORT" \
    "${hash:-none}" "${prefline}" >> "$RESULTS"
  return "$rc"
}

echo "[stress] stress_test.sh — story2k TP-EP, split=$SPLIT, transport=$TRANSPORT"
echo "[stress] resultados em $RESULTS; Ctrl-C aborta o run local e sai"
echo "[stress] worker sera aguardado ate up>=${MIN_UPTIME}s e gtt=${GTT_EXPECT}"

n=0; ok=0; resets=0
while :; do
  if [ "$MAX_RUNS" -gt 0 ] && [ "$n" -ge "$MAX_RUNS" ]; then break; fi
  n=$((n+1))
  wait_worker
  label="stress-$(date +%H%M%S)"
  run_one "$label"; rc=$?
  [ "$rc" = 0 ] && ok=$((ok+1))
  if [ "$rc" = 100 ]; then
    resets=$((resets+1))
    if [ "$STOP_ON_RESET" = 1 ]; then
      echo "[stress] RESET #$resets — STRESS_STOP_ON_RESET=1, saindo"
      break
    fi
    echo "[stress] RESET #$resets — aguardando o worker voltar para a proxima iteracao"
  fi
done
echo "[stress] FIM: runs=$n ok=$ok resets=$resets"
[ "$resets" -gt 0 ] && exit 2
exit 0
