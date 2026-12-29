#!/usr/bin/env bash
# tp-final-run.sh — harness do par TP-EP para os GGUFs FINAIS
# (AUDIT-2026-10-06): DeepSeek Q4_K e Qwen Q8_0, split fixo 50/50,
# Xorg ativo (ctx <= 2048), worker 10.10.10.2.
#
# Uso:
#   scripts/tp-final-run.sh MODEL PROMPT_FILE [GEN_TOKENS] [CTX] [EXTRA...]
#
#   MODEL = deepseek-q4k | qwen-q8
#
# Env:
#   TP_PCT=50                split (default 50; nunca usar 65/35 nos finais)
#   LABEL=<nome>             nome do run (default: MODEL-f<CTX>-<data>)
#   ARTIFACT_DIR=<dir>       raiz dos logs (default: docs/audits/artifacts/
#                            final-models-tp-ep-20261006/runs)
#   DS4_SKIP_MEM_GATE=1      bypass da admissão de memória; somente diagnóstico
#                            explícito. O default exige a admissão real.
#   TP_MEMORY_MARGIN_GIB=12  margem mínima adicional para os dois ranks.
#   GTT_BEFORE=1             registra GTT/mem dos dois nos antes do run
#
# Etapa 4 (chat/amostragem):
#   RAW=0                    usa o template de chat oficial do modelo
#                            (sem --raw) e habilita THINK_ARGS/SYSTEM.
#                            Default RAW=1 preserva as campanhas anteriores.
#   THINK_ARGS=--nothink     argumentos de modo de raciocinio (RAW=0)
#   SYSTEM="texto"           system prompt explicito (RAW=0)
#   TEMP=0 SEED=42           sampling (default greedy/deterministico)
#   TOPK=20 TOPP=0.95 MINP=  overrides opcionais de amostragem
#   DUMP_LOGPROBS=1          grava logprobs.json (top LOGPROBS_TOP_K) para
#                            comparar trajetorias com scripts/compare-logits.py
#   PERPLEXITY_FILE=FILE     roda --perplexity-file (teacher forcing, NLL por
#                            token) em vez do prompt posicional
#
# O run NUNCA roda sem Xorg ativo (proibido ctx > 2048 com X): se
# DISPLAY/Xorg sumiu, o script aborta.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL=${1:?usage: tp-final-run.sh MODEL PROMPT_FILE [GEN] [CTX] [EXTRA...]}
PROMPT=${2:?usage: tp-final-run.sh MODEL PROMPT_FILE [GEN] [CTX] [EXTRA...]}
GEN=${3:-64}
CTX=${4:-2048}
shift 4 2>/dev/null || true
EXTRA="$*"

W=${DS4_WORKER_HOST:-10.10.10.2}
SSH_CMD=${DS4_SSH_CMD:-"ssh -o BatchMode=yes root@$W"}
LEADER_BIN=${DS4_LEADER_BIN:-./ds4}
WDS4=${DS4_WORKER_BIN:-/root/ds4-cluster/ds4}
TP_PCT=${TP_PCT:-50}
TP_MEMORY_MARGIN_GIB=${TP_MEMORY_MARGIN_GIB:-12}
DS4_SKIP_MEM_GATE=${DS4_SKIP_MEM_GATE:-0}
if [ "$TP_PCT" != "50" ]; then
    echo "tp-final-run: ABORT: o split dos modelos finais é fixo em 50/50" >&2
    exit 2
fi
if ! [[ "$TP_MEMORY_MARGIN_GIB" =~ ^(0|[1-9][0-9]*)$ ]] ||
   [ "$TP_MEMORY_MARGIN_GIB" -lt 12 ]; then
    echo "tp-final-run: ABORT: TP_MEMORY_MARGIN_GIB precisa ser inteiro >= 12" >&2
    exit 2
fi
if [ "$DS4_SKIP_MEM_GATE" != "0" ] && [ "$DS4_SKIP_MEM_GATE" != "1" ]; then
    echo "tp-final-run: ABORT: DS4_SKIP_MEM_GATE aceita somente 0 ou 1" >&2
    exit 2
fi
# Etapa 4 do audit: modo chat (sem --raw) com template oficial do modelo.
# Defaults preservam a campanha raw anterior (RAW=1, temp 0/seed 42).
RAW=${RAW:-1}                     # 0 = chat template do modelo
THINK_ARGS=${THINK_ARGS:-}        # ex.: "--nothink" (usado quando RAW=0)
SYSTEM=${SYSTEM:-}                # system prompt explicito (RAW=0)
TEMP=${TEMP:-0}
SEED=${SEED:-42}
TOPK=${TOPK:-0}                   # 0 = nao passa --top-k
TOPP=${TOPP:-}
MINP=${MINP:-}
# C11 lifecycle: arquivo com turnos de usuario (uma linha cada) para o REPL
# de chat; sem --prompt-file o CLI entra no REPL e o 2o turno reusa o KV.
REPL_INPUT=${REPL_INPUT:-}
# Timeout por run (s).  Default historico 3600; a bateria de probe exporta
# DS4_RUN_TIMEOUT=300 para nao deixar o lider pendurado 1 h quando o
# worker cai (o gate fica esperando o peer ate o timeout do ds4).
RUN_TIMEOUT=${DS4_RUN_TIMEOUT:-3600}
if ! [[ "$WDS4" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
    echo "tp-final-run: ABORT: DS4_WORKER_BIN precisa ser um caminho absoluto simples" >&2
    exit 2
fi

# RDMA device per rank: the leader's Mellanox moved PCI slot on 2026-10-06
# (rocep1s0f0 -> rocep11s0f0); auto-detect the ACTIVE port on each node and
# keep the env override for diagnostics.  GID index 4 is the RoCEv1 IPv4 GID
# on both cards (0a0a:0a01 / 0a0a:0a02).
rdma_active_dev() {
    for d in /sys/class/infiniband/*; do
        [ -e "$d/ports/1/state" ] || continue
        if [ "$(cat "$d/ports/1/state" 2>/dev/null | awk '{print $1}')" = "4:" ]; then
            basename "$d"
            return 0
        fi
    done
    return 1
}
RDMA_DEV_L=${RDMA_DEV_L:-$(rdma_active_dev || echo rocep11s0f0)}
RDMA_DEV_W=${RDMA_DEV_W:-}
RDMA_GID=${RDMA_GID_INDEX:-4}
ARTIFACT_DIR=${ARTIFACT_DIR:-docs/audits/artifacts/final-models-tp-ep-20261006/runs}
LABEL=${LABEL:-"$MODEL-f$CTX-$(date +%Y%m%d-%H%M%S)"}
RUN_DIR="$ARTIFACT_DIR/$LABEL"
mkdir -p "$RUN_DIR"

DS_DIR=/home/terminator/ai_models/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731
DS_FILE=DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731.gguf
QW_DIR=/home/terminator/ai_models/Qwen3.8-Flash-Next-Q8_0
QW_FILE=Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
MODEL_L_DEFAULT=""
MODEL_W_DEFAULT=""
EXTRA_ENV=""
case "$MODEL" in
deepseek-q4k)
    MODEL_L_DEFAULT="$DS_DIR/$DS_FILE"
    MODEL_W_DEFAULT="/home/giancarlo/ai_models/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix-0731/$DS_FILE"
    # AUDIT-2026-10-06 §3.1/C02: the desktop envelope (guard 82 GiB) needs the
    # physical prefill chunk bounded so the DeepSeek graph workspace follows
    # it (the session passes --prefill-chunk into metal_graph_alloc_raw_cap).
    PREFILL_CHUNK=${PREFILL_CHUNK:-512}
    EXTRA="--prefill-chunk $PREFILL_CHUNK $EXTRA"
    ;;
qwen-q8)
    MODEL_L_DEFAULT="$QW_DIR/$QW_FILE"
    MODEL_W_DEFAULT="/home/giancarlo/ai_models/Qwen3.8-Flash-Next-Q8_0/$QW_FILE"
    # PLE ativo por padrao (AUDIT Q03): resident preload OFF.
    EXTRA_ENV="DS4_QWEN_PLE_RESIDENT=0"
    if [ -n "${DS4_GLM_PREFILL_CHUNK:-}" ]; then
        EXTRA_ENV="$EXTRA_ENV DS4_GLM_PREFILL_CHUNK=$DS4_GLM_PREFILL_CHUNK"
    fi
    ;;
*)
    echo "tp-final-run: MODEL invalido: $MODEL (deepseek-q4k|qwen-q8)" >&2
    exit 2
    ;;
esac
MODEL_L=${MODEL_L:-$MODEL_L_DEFAULT}
MODEL_W=${MODEL_W:-$MODEL_W_DEFAULT}

# Xorg guard: os testes finais exigem desktop ativo (AUDIT §8).
if ! pgrep -x Xorg >/dev/null 2>&1 && ! pgrep -x X >/dev/null 2>&1; then
    echo "tp-final-run: ABORT: Xorg nao esta rodando (testes finais exigem X ativo)" >&2
    exit 3
fi

STATUS="$RUN_DIR/status.txt"
: > "$STATUS"
field() { printf '%s=%s\n' "$1" "$2" >> "$STATUS"; }
remote() { timeout 60 $SSH_CMD "$1" 2>/dev/null; }
if [ -z "$RDMA_DEV_W" ]; then
    RDMA_DEV_W=$(remote 'for d in /sys/class/infiniband/*; do [ -e "$d/ports/1/state" ] || continue; s=$(cat "$d/ports/1/state" | cut -d" " -f1); [ "$s" = "4:" ] && basename "$d" && break; done')
    [ -n "$RDMA_DEV_W" ] || RDMA_DEV_W=rocep1s0f0
fi

field label "$LABEL"
field model "$MODEL"
field model_leader "$MODEL_L"
field model_worker "$MODEL_W"
field prompt "$PROMPT"
field gen_tokens "$GEN"
field ctx "$CTX"
field tp_expert_percent "$TP_PCT"
field extra "$EXTRA"
field started "$(date -Is)"

if [ ! -x "$LEADER_BIN" ]; then
    field verdict "FAIL:leader-binary-missing"
    echo "tp-final-run: executável líder ausente ou não executável: $LEADER_BIN" >&2
    exit 3
fi
LEADER_HASH=$(sha256sum -- "$LEADER_BIN" 2>/dev/null | awk '{print $1}')
WORKER_HASH_LINE=$(remote "test -x $WDS4 && sha256sum -- $WDS4")
WORKER_HASH=$(printf '%s\n' "$WORKER_HASH_LINE" | awk 'NR==1 {print $1}')
field leader_hash "$LEADER_HASH"
field worker_hash "$WORKER_HASH"
field tp_memory_margin_gib "$TP_MEMORY_MARGIN_GIB"
field skip_memory_gate "$DS4_SKIP_MEM_GATE"
field rdma_device_leader "$RDMA_DEV_L"
field rdma_device_worker "$RDMA_DEV_W"
field rdma_gid_index "$RDMA_GID"

if [ -z "$LEADER_HASH" ] || [ -z "$WORKER_HASH" ]; then
    field verdict "FAIL:binary-hash-unavailable"
    echo "tp-final-run: ABORT: não foi possível ler os hashes dos dois executáveis" >&2
    exit 3
fi
if [ "$LEADER_HASH" != "$WORKER_HASH" ]; then
    field verdict "FAIL:binary-hash-mismatch"
    echo "tp-final-run: ABORT: hashes ds4 divergem (leader=$LEADER_HASH worker=$WORKER_HASH)" >&2
    exit 3
fi

if pgrep -x ds4 >/dev/null 2>&1; then
    field verdict "FAIL:leader-busy"
    echo "tp-final-run: leader ocupado" >&2
    exit 3
fi
PRE=$(remote 'pgrep -x ds4 >/dev/null && echo busy || echo clean')
if [ "$PRE" != "clean" ]; then
    field verdict "FAIL:worker-busy-or-ssh"
    echo "tp-final-run: worker ocupado ou ssh indisponivel: $PRE" >&2
    exit 3
fi

# Drain do worker: uma run anterior que morreu com device-lost pode deixar o
# ds4 preso com a arena GTT alocada.  Nunca iniciar com GTT da run anterior.
WORKER_MIN_AVAIL_MIB=${WORKER_MIN_AVAIL_MIB:-24000}
WORKER_MAX_GTT_MIB=${WORKER_MAX_GTT_MIB:-4096}
worker_drain_ok() {
    local avail gtt
    avail=$(remote "awk '/MemAvailable/{print int(\$2/1024)}' /proc/meminfo")
    gtt=$(remote 'cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1')
    [ -n "$avail" ] && [ -n "$gtt" ] || return 1
    [ "$avail" -ge "$WORKER_MIN_AVAIL_MIB" ] || return 1
    [ "$gtt" -le $((WORKER_MAX_GTT_MIB * 1024 * 1024)) ] || return 1
    return 0
}
DRAIN_OK=0
for _ in $(seq 1 "${WORKER_DRAIN_TRIES:-60}"); do
    if worker_drain_ok; then DRAIN_OK=1; break; fi
    sleep 2
done
if [ "$DRAIN_OK" != "1" ]; then
    field verdict "FAIL:worker-not-drained"
    echo "tp-final-run: worker sem drenagem (MemAvailable<${WORKER_MIN_AVAIL_MIB}MiB ou GTT>${WORKER_MAX_GTT_MIB}MiB)" >&2
    exit 3
fi
field worker_drained "avail_mib=$(remote "awk '/MemAvailable/{print int(\$2/1024)}' /proc/meminfo") gtt=$(remote 'cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1')"

resets_local() { dmesg 2>/dev/null | grep -c "ring gfx_0.0.0 timeout" || true; }
resets_remote() { remote "dmesg 2>/dev/null | grep -c 'ring gfx_0.0.0 timeout'" || true; }
cs_failures_local() {
    dmesg 2>/dev/null | grep -ci "Not enough memory for command submission" || true
}
cs_failures_remote() {
    remote "dmesg 2>/dev/null | grep -ci 'Not enough memory for command submission'" || true
}
gtt_local() { cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1; }
R0L=$(resets_local); R0W=$(resets_remote)
C0L=$(cs_failures_local); C0W=$(cs_failures_remote)
if [ "${GTT_BEFORE:-0}" = "1" ]; then
    field gtt_leader_before "$(gtt_local)"
    field mem_leader_before "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    field gtt_worker_before "$(remote 'cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1')"
    field mem_worker_before "$(remote "awk '/MemAvailable/{print \$2}' /proc/meminfo")"
fi

# Formal runs always use the real startup admission and a 12 GiB memory
# margin on both ranks. Bypass is available only through the explicit
# DS4_SKIP_MEM_GATE=1 diagnostic override; it is recorded in status.txt.
COMMON_ENV="$EXTRA_ENV ${DS4_EXTRA_ENV:-} DS4_MEMORY_MARGIN_GIB=$TP_MEMORY_MARGIN_GIB DS4_QWEN_MEMORY_MARGIN_GIB=$TP_MEMORY_MARGIN_GIB DS4_VK_SKIP_MEM_GATE=$DS4_SKIP_MEM_GATE DS4_VK_ATTN_PREFILL_COUNTS=1"
field env "$COMMON_ENV"

LLOG="$RUN_DIR/leader.log"
WLOG_REMOTE=/tmp/tp-final-$LABEL-worker.log
WEXIT_REMOTE=/tmp/tp-final-$LABEL-worker.exit

WARGS="--vulkan --role worker --tensor-parallel --coordinator 10.10.10.1 50052 --transport rdma --rdma-device $RDMA_DEV_W --rdma-gid-index $RDMA_GID --tp-expert-percent $TP_PCT -m $MODEL_W -c $CTX $EXTRA"
DUMPARGS=""
[ "${DUMP_LOGITS:-0}" = "1" ] && DUMPARGS="--dump-logits $RUN_DIR/logits.json"
[ "${DUMP_LOGPROBS:-0}" = "1" ] && DUMPARGS="$DUMPARGS --dump-logprobs $RUN_DIR/logprobs.json --logprobs-top-k ${LOGPROBS_TOP_K:-20}"
LARGS=(--vulkan --role coordinator --tensor-parallel --listen 10.10.10.1 50052 --transport rdma --rdma-device "$RDMA_DEV_L" --rdma-gid-index "$RDMA_GID" --tp-expert-percent "$TP_PCT" -m "$MODEL_L" -c "$CTX" --temp "$TEMP" --seed "$SEED")
if [ -n "${PERPLEXITY_FILE:-}" ]; then
    # Etapa 4 (teacher forcing): NLL token a token sobre um arquivo de texto;
    # o PROMPT posicional fica sem uso nesta modalidade.
    LARGS+=(--perplexity-file "$PERPLEXITY_FILE" -n "$GEN")
elif [ -n "${REPL_INPUT:-}" ]; then
    # C11: REPL de chat com stdin redirecionado; o transcript cresce por
    # turno e ds4_session_sync processa so o sufixo (checkpoint/prefix reuse).
    LARGS+=(-n "$GEN")
else
    LARGS+=(--prompt-file "$PROMPT" -n "$GEN")
fi
if [ "$RAW" = "1" ]; then
    LARGS+=(--raw)
else
    # shellcheck disable=SC2206
    [ -n "$THINK_ARGS" ] && LARGS+=($THINK_ARGS)
    [ -n "$SYSTEM" ] && LARGS+=(--system "$SYSTEM")
fi
[ -n "$TOPK" ] && [ "$TOPK" != "0" ] && LARGS+=(--top-k "$TOPK")
[ -n "$TOPP" ] && LARGS+=(--top-p "$TOPP")
[ -n "$MINP" ] && LARGS+=(--min-p "$MINP")
[ -n "$DUMPARGS" ] && LARGS+=($DUMPARGS)
LARGS+=($EXTRA)
field raw "$RAW"
field think_args "$THINK_ARGS"
field repl_input "$REPL_INPUT"
field system "$SYSTEM"
field temp "$TEMP"
field seed "$SEED"
field top_k "$TOPK"
field top_p "$TOPP"
field min_p "$MINP"
field run_timeout "$RUN_TIMEOUT"

echo "== start worker =="
# Do not background an AND-list containing cd: its subshell retains the
# SSH channel until the worker exits, delaying the leader to the SSH timeout.
WPID=$(remote "cd /root/ds4-cluster || exit 1; rm -f $WLOG_REMOTE $WEXIT_REMOTE; setsid nohup bash -c 'timeout $RUN_TIMEOUT env $COMMON_ENV $WDS4 $WARGS > $WLOG_REMOTE 2>&1; echo \$? > $WEXIT_REMOTE' < /dev/null > /dev/null 2>&1 & echo \$!")
if [ -z "$WPID" ]; then
    field verdict "FAIL:ssh-start"
    echo "tp-final-run: falha ao iniciar o worker" >&2
    exit 3
fi
field worker_pid "$WPID"
sleep 3

echo "== run leader =="
if [ -n "${REPL_INPUT:-}" ]; then
    timeout $RUN_TIMEOUT env $COMMON_ENV "$LEADER_BIN" "${LARGS[@]}" < "$REPL_INPUT" > "$RUN_DIR/stdout.txt" 2> "$LLOG"
else
    timeout $RUN_TIMEOUT env $COMMON_ENV "$LEADER_BIN" "${LARGS[@]}" > "$RUN_DIR/stdout.txt" 2> "$LLOG"
fi
LEADER_RC=$?
field leader_exit "$LEADER_RC"

echo "== wait worker =="
for _ in $(seq 1 600); do
    remote 'pgrep -x ds4 >/dev/null'
    rc=$?
    [ $rc -eq 1 ] && break
    sleep 2
done
WEXIT=$(remote "cat $WEXIT_REMOTE" | tr -dc '0-9')
[ -n "$WEXIT" ] || WEXIT=unknown
remote "cat $WLOG_REMOTE" > "$RUN_DIR/worker.log"
field worker_exit "$WEXIT"

R1L=$(resets_local); R1W=$(resets_remote)
C1L=$(cs_failures_local); C1W=$(cs_failures_remote)
field ring_delta_leader "$((R1L - R0L))"
field ring_delta_worker "$((R1W - R0W))"
field cs_submission_failure_delta_leader "$((C1L - C0L))"
field cs_submission_failure_delta_worker "$((C1W - C0W))"
# C12: kernel evidence must come from the real dispatch counters/log lines,
# not from an announcement.
field moe_q4k_leader "$(grep -c 'MoE Q4_K experts' "$LLOG" 2>/dev/null || true)"
field moe_q4k_worker "$(grep -c 'MoE Q4_K experts' "$RUN_DIR/worker.log" 2>/dev/null || true)"
field qwen_q8_sel_leader "$(grep -c 'Q8_0 selected F32 expert matvec active' "$LLOG" 2>/dev/null || true)"
field qwen_q8_sel_worker "$(grep -c 'Q8_0 selected F32 expert matvec active' "$RUN_DIR/worker.log" 2>/dev/null || true)"
field counters_leader "$(grep -m1 'ds4: dispatch counters' "$LLOG" 2>/dev/null | sed 's/.*ds4: dispatch counters //')"
field counters_worker "$(grep -m1 'ds4: dispatch counters' "$RUN_DIR/worker.log" 2>/dev/null | sed 's/.*ds4: dispatch counters //')"
field gen_line "$(grep -m1 'prefill: .*t/s, generation' "$LLOG" 2>/dev/null)"
field stop_line "$(grep -m1 'generation stop reason=' "$LLOG" 2>/dev/null)"
field logits_md5 "$(md5sum "$RUN_DIR/logits.json" 2>/dev/null | awk '{print $1}')"
field logprobs_md5 "$(md5sum "$RUN_DIR/logprobs.json" 2>/dev/null | awk '{print $1}')"
field stdout_md5 "$(md5sum "$RUN_DIR/stdout.txt" 2>/dev/null | awk '{print $1}')"
field stdout_text "$(tr '\n' ' ' < "$RUN_DIR/stdout.txt" 2>/dev/null | head -c 300)"
field gtt_leader_after "$(gtt_local)"
field mem_leader_after "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
field gtt_worker_after "$(remote 'cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1')"
field mem_worker_after "$(remote "awk '/MemAvailable/{print \$2}' /proc/meminfo")"
field finished "$(date -Is)"

# Veredito: ambos exits 0, zero ring resets, sem fault no log.
VERDICT=OK
grep -qiE "GPUVM|device lost|ring gfx_0.0.0 timeout|Not enough memory for command submission|AddressSanitizer|Assertion" "$LLOG" && VERDICT="FAIL:leader-fault"
grep -qiE "GPUVM|device lost|ring gfx_0.0.0 timeout|Not enough memory for command submission|AddressSanitizer|Assertion" "$RUN_DIR/worker.log" && VERDICT="FAIL:worker-fault"
[ "$LEADER_RC" != "0" ] && VERDICT="FAIL:leader-exit-$LEADER_RC"
[ "$WEXIT" != "0" ] && VERDICT="FAIL:worker-exit-$WEXIT"
[ "$((R1L - R0L))" != "0" ] && VERDICT="FAIL:leader-ring-reset"
[ "$((R1W - R0W))" != "0" ] && VERDICT="FAIL:worker-ring-reset"
[ "$((C1L - C0L))" != "0" ] && VERDICT="FAIL:leader-cs-submission-memory"
[ "$((C1W - C0W))" != "0" ] && VERDICT="FAIL:worker-cs-submission-memory"
field verdict "$VERDICT"
echo "tp-final-run: verdict=$VERDICT (status: $STATUS)"
[ "$VERDICT" = "OK" ]
