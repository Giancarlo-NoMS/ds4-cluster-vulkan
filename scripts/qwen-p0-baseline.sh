#!/bin/bash
# P0 controlled baseline for Qwen Vulkan GFX1103 (audit segunda onda §6).
# 5 interleaved repetitions of the representative ENSO prompt with env -i,
# DS4_DESKTOP_FRIENDLY=0, no enables. Samples GPU busy + temperature during
# each run, computes p50/p95 of generation t/s, saves logs + SHA-256.
set -u
DIR=/home/terminator/ds4
OUT=${1:-/home/terminator/ds4/docs/measurements}
MODEL=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
PROMPT="Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade."
STAMP=20260902-p0
: > "$OUT/qwen-p0-gpu-busy-$STAMP.csv"
: > "$OUT/qwen-p0-temps-$STAMP.csv"
GEN_TPS=()
PRE_TPS=()
RUN_N=5

dmesg_snapshot() { dmesg 2>/dev/null | grep -ciE "amdgpu.*(reset|DEVICE_LOST|GPUVM|fault|corrupt)" ; }

DMESG_BEFORE=$(dmesg_snapshot)

for i in $(seq 1 $RUN_N); do
  LOG="$OUT/qwen-baseline-clean-$STAMP-run$i.log"
  ( for s in $(seq 1 40); do
      busy=$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null || echo NA)
      t=$(sensors 2>/dev/null | awk '/Tctl/{print $2}' | tr -d '+°C')
      echo "$(date +%s.%N),$busy,$t" >> "$OUT/qwen-p0-gpu-busy-$STAMP.csv"
      sleep 0.5
    done ) &
  SAMPLER=$!
  env -i PATH="$PATH" HOME="$HOME" \
    DS4_DESKTOP_FRIENDLY=0 \
    ./ds4 --vulkan \
      -m "$MODEL" \
      -c 32768 --think --temp 0 --seed 42 \
      -p "$PROMPT" \
      -n 48 2>&1 | tee "$LOG" > /dev/null
  RC=$?
  wait $SAMPLER 2>/dev/null
  echo "run$i rc=$RC"
  PRE=$(grep -oE "prefill: [0-9.]+" "$LOG" | grep -oE "[0-9.]+" | tail -1)
  GEN=$(grep -oE "generation: [0-9.]+" "$LOG" | grep -oE "[0-9.]+" | tail -1)
  echo "run$i prefill=$PRE gen=$GEN"
  PRE_TPS+=("$PRE"); GEN_TPS+=("$GEN")
  grep -E "DEVICE_LOST|GPUVM|fault|corrupt" "$LOG" | head -3
  sleep 2
done

DMESG_AFTER=$(dmesg_snapshot)
echo "dmesg amdgpu bad-events before=$DMESG_BEFORE after=$DMESG_AFTER"

# p50/p95
python3 - "$OUT" "$STAMP" "${PRE_TPS[@]}" <<'EOF'
import sys, statistics
out, stamp = sys.argv[1], sys.argv[2]
pre = [float(x) for x in sys.argv[3:]]
import subprocess, re
gens = []
for i in range(1, 6):
    log = f"{out}/qwen-baseline-clean-{stamp}-run{i}.log"
    txt = open(log).read()
    m = re.search(r"generation: ([0-9.]+)", txt)
    if m: gens.append(float(m.group(1)))
def pct(v, p):
    s = sorted(v); k = (len(s)-1)*p/100.0
    f = int(k)
    return s[f] if f+1 >= len(s) else s[f] + (s[f+1]-s[f])*(k-f)
print(f"prefill runs: {pre}")
print(f"prefill p50={pct(pre,50):.2f} p95={pct(pre,95):.2f} min={min(pre):.2f} max={max(pre):.2f}")
print(f"generation runs: {gens}")
print(f"generation p50={pct(gens,50):.2f} p95={pct(gens,95):.2f} min={min(gens):.2f} max={max(gens):.2f}")
EOF

# sha256
cd "$OUT"
sha256sum qwen-baseline-clean-$STAMP-run*.log qwen-p0-gpu-busy-$STAMP.csv qwen-p0-temps-$STAMP.csv > qwen-p0-baseline-$STAMP.sha256
echo "saved to $OUT"