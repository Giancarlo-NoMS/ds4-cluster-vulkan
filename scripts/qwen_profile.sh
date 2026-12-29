#!/usr/bin/env bash
# scripts/qwen_profile.sh — wrapper cirúrgico para profiler Qwen Vulkan
# Uso: ./scripts/qwen_profile.sh [mode]
# modes: decode (1 tok, default), prefill (4 tok), bench (ctx sweep)
# Requer: modelo em $DS4_QWEN_MODEL ou default path, 780M/8700G, 96GB
set -euo pipefail

MODEL="${DS4_QWEN_MODEL:-/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf}"
MODE="${1:-decode}"
CTX=64
PROMPT="Hello"

case "$MODE" in
  decode) CTX=32; PROMPT="Hello"; NTOK=1 ;;
  prefill) CTX=64; PROMPT="Hello"; NTOK=4 ;;
  bench) CTX=1024; PROMPT="Hello world, this is a slightly longer Qwen prompt for measuring prefill and generation."; NTOK=32 ;;
  *) echo "unknown mode $MODE (decode|prefill|bench)"; exit 2 ;;
esac

if [ ! -f "$MODEL" ]; then
  echo "modelo não encontrado: $MODEL (defina DS4_QWEN_MODEL)"
  exit 1
fi

# Env do profiler cirúrgico: host stage + GPU timestamps + disp/barriers + submit split
# Audit 2026-09-02: flags legadas EXECUTOR/QSA/SELECT removidas do default —
# produção ativa automaticamente (ds4.c:70089-70102). Profiler usa só stage/TS.
export DS4_QWEN_PROFILE=1
# alias compat: DS4_QWEN_VULKAN_PROFILE deprecated, mas ainda lido
# export DS4_QWEN_VULKAN_PROFILE=1  # não necessário — DS4_QWEN_PROFILE cobre
export DS4_VK_TS=1
export DS4_VK_COUNT_DISPATCHES=1
export DS4_VK_TIME_SUBMIT=0
# executor one-node (obrigatório para UD-Q2_K_XL) — agora automático; manter comentado para A/B explícito
# export DS4_QWEN_VULKAN_EXECUTOR=1  # legacy, default automático, warning se usado
# export DS4_QWEN_VULKAN_QSA=1       # legacy quarentenado
# export DS4_QWEN_VULKAN_QSA_SELECT=1 # legacy quarentenado
export DS4_VK_NO_PIPELINE_WARMUP=0
# Para baseline controlada, use: env -i + allowlist ou DS4_DESKTOP_FRIENDLY=0
# e registre hash binário, kernel, Mesa/RADV, clocks (ver plan_qwen §141.9)

echo "== Qwen Vulkan profiler — mode=$MODE ctx=$CTX PROMPT=\"$PROMPT\" =="
echo "== env: DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 =="
echo "== model: $MODEL =="
echo ""

LOG="/tmp/qwen-profile-${MODE}-c${CTX}-$(date +%Y%m%d-%H%M%S).log"

if [ "$MODE" = "bench" ]; then
  # usa ds4-bench para varredura, mas com profiler ativo nos workers (mesmo binário)
  # ds4-bench chama ds4_session_sync/eval que já estão instrumentados
  if [ -f "speed-bench/promessi_sposi.txt" ]; then
    PROMPT_FILE="speed-bench/promessi_sposi.txt"
  else
    echo "bench precisa de speed-bench/promessi_sposi.txt; usando -p fallback"
    PROMPT_FILE=""
  fi
  if [ -n "$PROMPT_FILE" ]; then
    ./ds4-bench --vulkan -m "$MODEL" --prompt-file "$PROMPT_FILE" --ctx-start 2048 --ctx-max 8192 --step-incr 2048 --gen-tokens 16 --csv /tmp/qwen-bench-profile.csv 2>&1 | tee "$LOG"
    echo ""
    echo "CSV: /tmp/qwen-bench-profile.csv"
  else
    ./ds4 --vulkan --raw -m "$MODEL" -c "$CTX" -p "$PROMPT" -n "$NTOK" 2>&1 | tee "$LOG"
  fi
else
  ./ds4 --vulkan --raw -m "$MODEL" -c "$CTX" -p "$PROMPT" -n "$NTOK" 2>&1 | tee "$LOG"
fi

echo ""
echo "== LOG: $LOG =="
echo "== dicas de interpretação: =="
echo "   - topo 'vk ts by stage' = tempo GPU por estágio (moe 46% + gdn 32% = 78% esperado)"
echo "   - 'vk ts histogram' = top kernel (logits 40ms single = anomalia Q4_K, merece tiled)"
echo "   - 'qwen profile stage' = overhead host (deve ser <2ms; se >10ms, há alloc no hot path)"
echo "   - compare 'stream READ 108 GB/s' do microbench: se stage <60 GB/s, é ALU/latência, não banda"
echo "   - para isolar GPU vs host: rode também com DS4_QWEN_PROFILE_SPLIT=1 (infla barriers, mas separa wall por stage)"
echo ""
echo "== microbench Qwen (sem modelo) para teto teórico: =="
./tests/test_qwen_vk_microbench 2>&1 | tail -n 30
