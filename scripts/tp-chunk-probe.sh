#!/usr/bin/env bash
# tp-chunk-probe.sh — bateria reprodutível do probe de chunking DeepSeek
# (modelos finais Q4_K, par 50/50, Xorg, admissão real).
#
# Matriz (labels derivados de $TAG):
#   p512a, p512b   chunk 512, promessi-tp1024   (same-arm)
#   p640a, p640b   chunk 640, promessi-tp1024   (same-arm)
#   q512, q640     chunk 512/640, chat-long-1016 (prompt que gera)
#
# A avaliação (--eval-only, ou automática com --wait) lê os logprobs.json:
#   - same-arm: o token do passo 0 tem de bater entre as repetições;
#   - q512×q640: a trajetória gerada tem de ser idêntica;
#   - p512×p640: divergência cross-chunk é documentada (handoff §4.2) e
#     sai só como informação, não reprova.
#
# Uso:
#   scripts/tp-chunk-probe.sh [--wait] [--state DIR] [--tag TAG]
#   scripts/tp-chunk-probe.sh --eval-only [--state DIR] [--tag TAG]
#
# Default: roda destacado via scripts/vk-queue.sh (sobrevive à sessão).
# Saída: $STATE/report.txt; exit 0 = veredito OK.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

A=docs/audits/artifacts/final-models-tp-ep-20261006
# Os probes levam ~130 s; 300 s aborta um run com worker morto bem antes dos
# 3600 s do default (o lider fica pendurado no gate esperando o peer).
export DS4_RUN_TIMEOUT=${DS4_RUN_TIMEOUT:-300}
WAIT=0
EVAL_ONLY=0
STATE=""
TAG=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --wait) WAIT=1; shift ;;
        --eval-only) EVAL_ONLY=1; shift ;;
        --state) STATE="${2:-}"; shift 2 ;;
        --tag) TAG="${2:-}"; shift 2 ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "tp-chunk-probe: opção desconhecida: $1" >&2; exit 2 ;;
    esac
done

TAG=${TAG:-cp-$(date +%m%d-%H%M)}
STATE=${STATE:-$A/state-chunk-probe-$TAG}
QUEUE="$STATE/queue.queue"
PROMPT_P=$A/prompts/promessi-tp1024.txt
PROMPT_Q=$A/prompts/chat-long-1016.txt

field() { printf '%s=%s\n' "$1" "$2"; }

worker_status() {
    ssh -o BatchMode=yes -o ConnectTimeout=5 root@10.10.10.2 \
        'uptime -s; dmidecode -t memory 2>/dev/null | grep -m1 "Configured Memory Speed" | awk "{print \$4}"' 2>/dev/null
}

run_cmd() { # run_cmd LABEL PROMPT CHUNK
    printf '%s\tRAW=0 THINK_ARGS="--nothink" DUMP_LOGPROBS=1 DS4_SKIP_MEM_GATE=0 PREFILL_CHUNK=%s GTT_BEFORE=1 LABEL=%s ARTIFACT_DIR=%s/runs scripts/tp-final-run.sh deepseek-q4k %s 8 2048\n' \
        "$1" "$3" "$1" "$A" "$2"
}

if [ "$EVAL_ONLY" != 1 ]; then
    mkdir -p "$STATE"
    {
        echo "# bateria tp-chunk-probe TAG=$TAG gerada $(date -Is)"
        run_cmd "$TAG-p512a" "$PROMPT_P" 512
        run_cmd "$TAG-p512b" "$PROMPT_P" 512
        run_cmd "$TAG-p640a" "$PROMPT_P" 640
        run_cmd "$TAG-p640b" "$PROMPT_P" 640
        run_cmd "$TAG-q512" "$PROMPT_Q" 512
        run_cmd "$TAG-q640" "$PROMPT_Q" 640
    } > "$QUEUE"
    W0=$(worker_status | tr '\n' ' ')
    echo "tp-chunk-probe: worker antes: ${W0:-<sem ssh>}" | tee "$STATE/worker-before.txt"
    VK_QUEUE_ALLOW_DESKTOP=1 scripts/vk-queue.sh --detach --state "$STATE" "$QUEUE"
    if [ "$WAIT" != 1 ]; then
        echo "tp-chunk-probe: acompanhe com: scripts/vk-queue.sh --status --state $STATE $QUEUE"
        exit 0
    fi
    while pgrep -f "vk-queue.sh --state $STATE" >/dev/null 2>&1; do sleep 10; done
fi

# ---- avaliação ----------------------------------------------------------
[ -f "$QUEUE" ] || { echo "tp-chunk-probe: falta $QUEUE (rode sem --eval-only)" >&2; exit 2; }

verdict=OK
labels=()
while IFS=$'\t' read -r l _; do
    case "$l" in ''|\#*) continue ;; esac
    labels+=("$l")
    s="$A/runs/$l/status.txt"
    v=$(awk -F= '$1=="verdict"{v=$2} END{print v}' "$s" 2>/dev/null)
    [ "$v" = "OK" ] || { verdict="FAIL:$l=${v:-sem-status}"; break; }
done < "$QUEUE"

{
    echo "== tp-chunk-probe TAG=$TAG =="
    echo "worker_antes: $(cat "$STATE/worker-before.txt" 2>/dev/null)"
    W1=$(worker_status | tr '\n' ' ')
    echo "worker_depois: ${W1:-<sem ssh>}"
    echo
} > "$STATE/report.txt"

if [ "$verdict" = OK ]; then
    python3 - "$A" "${labels[@]}" >> "$STATE/report.txt" <<'PY'
import json, sys
A = sys.argv[1]; labels = sys.argv[2:]
steps, sel, err = {}, {}, []
for l in labels:
    try:
        d = json.load(open(f"{A}/runs/{l}/logprobs.json"))
        steps[l] = d["steps"]
        sel[l] = [s["selected"]["id"] for s in d["steps"]]
    except Exception as e:
        err.append(f"{l}: {e}")

def tag(l):
    return l.split("-")[-1]

def frontier(l):
    s = steps[l][0]
    return s["selected"], s["top_logprobs"][:8]

print("passo0 / trajetória por run:")
for l in labels:
    if l not in sel:
        continue
    s = steps[l][0]["selected"]
    txt = s.get("text", "")
    print(f"  {l:22s} step0={s['id']:>6} {txt[:14]!r} steps={len(sel[l])} sel={sel[l]}")

verdict = "OK"
def same_arm(a, b):
    global verdict
    if a not in sel or b not in sel:
        verdict = "FAIL:missing-dump"
        return
    fa, fb = sel[a][0], sel[b][0]
    st = "OK" if fa == fb else "FAIL"
    if fa != fb:
        verdict = f"FAIL:frontier-{tag(a)}!={tag(b)}"
    n = min(len(sel[a]), len(sel[b]))
    eq = sum(1 for i in range(n) if sel[a][i] == sel[b][i])
    print(f"same-arm {tag(a)}×{tag(b)}: frontier {'==' if fa == fb else '!='} ({fa} vs {fb}) "
          f"trajetoria {eq}/{n} [{st}]")

same_arm(labels[0], labels[1])   # p512
same_arm(labels[2], labels[3])   # p640

if labels[4] in sel and labels[5] in sel:
    n = min(len(sel[labels[4]]), len(sel[labels[5]]))
    eq = sum(1 for i in range(n) if sel[labels[4]][i] == sel[labels[5]][i])
    f512 = [t["token"]["id"] for t in steps[labels[4]][0]["top_logprobs"][:8]]
    f640 = [t["token"]["id"] for t in steps[labels[5]][0]["top_logprobs"][:8]]
    ov = len(set(f512) & set(f640))
    st = "OK" if eq == n else "FAIL"
    if eq != n:
        verdict = "FAIL:q-cross-chunk-divergiu"
    print(f"cross-chunk q512×q640: trajetoria {eq}/{n} [q] step0 top8 {ov}/8")
else:
    verdict = "FAIL:missing-q-dump"
    print("cross-chunk q512×q640: dumps ausentes")

if labels[0] in sel and labels[2] in sel:
    a, b = labels[0], labels[2]
    f512 = [t["token"]["id"] for t in steps[a][0]["top_logprobs"][:8]]
    f640 = [t["token"]["id"] for t in steps[b][0]["top_logprobs"][:8]]
    ov = len(set(f512) & set(f640))
    print(f"cross-chunk p512×p640: step0 {sel[a][0]} vs {sel[b][0]}, top8 {ov}/8 "
          f"(divergencia documentada; nao reprova)")

if err:
    verdict = "FAIL:" + ";".join(err)
print(f"\nVERDICT: {verdict}")
PY
else
    echo "VERDICT: $verdict" >> "$STATE/report.txt"
fi

cat "$STATE/report.txt"
tail -1 "$STATE/report.txt" | grep -q '^VERDICT: OK$'
