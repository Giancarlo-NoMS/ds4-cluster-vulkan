#!/bin/bash
# P0 — análise dos logs do par (prefill ~350 tok, TP-EP 65/35, c=32768, seed 42)
# Uso: ./analysis/p0_pair_analyze.sh <leader.log> <worker.log> [solo.log]
# Produz:
#   1. tabela de atribuição GPU por kernel (histograma TS do prefill, ambos os nós)
#   2. totais de gate: rounds/sync/arrival por gate
#   3. (opcional) comparação com o solo

set -u
LEADER_LOG="${1:?leader log}"
WORKER_LOG="${2:?worker log}"
SOLO_LOG="${3:-}"

echo "========== 1. t/s (do cabeçalho/resumo de cada log) =========="
for L in "$LEADER_LOG" "$WORKER_LOG" "$SOLO_LOG"; do
  [ -z "$L" ] && continue
  echo "--- $L ---"
  grep -E "prefill:|generation:" "$L" | tail -4
  grep -oE "prefill [0-9.]+ t/s|prefill: [0-9.]+ t/s" "$L" | tail -2
done

echo
echo "========== 2. Histograma TS do PERÍODO DE PREFILL (27 kernels) =========="
# O período do prefill é o histograma com vk_moe_pair_swiglu_ot3_spv (43x) + vk_attn_prefill_spv.
# Extraímos o primeiro bloco cujo cabeçalho indica >= 20 kernels E contém moe_pair.
for L in "$LEADER_LOG" "$WORKER_LOG"; do
  [ -z "$L" ] && continue
  echo "--- ${L} ---"
  awk '
    /vk ts histogram/ {blk=1; n=0; delete A; next}
    blk && /^  / {
      # linha "  nome  N x XX us  YYY ms"
      if (match($0, /^  ([a-z0-9_\[\]\.]+) +([0-9]+) x +([0-9.]+) us +([0-9.]+) ms/, m)) {
        A[n]=m[4]; N[n]=m[2]; name[n]=m[1]; n++
      }
      next
    }
    blk {
      # fim do bloco
      has_moe=0
      for (i=0;i<n;i++) if (name[i]=="vk_moe_pair_swiglu_ot3_spv") has_moe=1
      if (has_moe && n>=20) {
        tot=0
        for (i=0;i<n;i++) tot+=A[i]
        printf "TOTAL prefill GPU = %.1f ms\n", tot
        for (i=0;i<n;i++)
          printf "  %-32s %4s x %9.2f ms  %5.1f%%\n", name[i], N[i], A[i], 100*A[i]/tot
        exit
      }
      blk=0
    }
  ' "$L"
done

echo
echo "========== 3. Gates (DS4_TP_GATE_TRACE / gate trace) =========="
for L in "$LEADER_LOG" "$WORKER_LOG"; do
  [ -z "$L" ] && continue
  echo "--- ${L} ---"
  echo "  gate trace (ds4:):               $(grep -c 'tp gate trace' "$L")  chamadas"
  echo "  row gate rdma rounds ok:         $(grep -c 'rdma round' "$L")"
  echo "  sync=0.000 (0 RTT):              $(grep -c 'sync=0.000' "$L")"
  echo "  sync != 0:                        $(grep -c 'sync=' "$L" | awk '{print $1}') (total);"
  # soma dos rounds e arrivals
  awk '
    /rdma round/ {
      if (match($0, /round=([0-9.]+)ms/, r)) { rsum+=r[1]; rc++ }
    }
    /arrival_wait=/ {
      if (match($0, /arrival_wait=([0-9.]+)ms/, a)) { asum+=a[1]; ac++ }
    }
    /exchange=/ {
      if (match($0, /exchange=([0-9.]+)ms/, e)) { esum+=e[1]; ec++ }
    }
    END {
      printf "  soma round RDMA:  %d gates, %.1f ms (média %.3f ms)\n", rc, rsum, (rc?rsum/rc:0)
      printf "  soma arrival_wait:%d gates, %.1f ms (média %.3f ms)\n", ac, asum, (ac?asum/ac:0)
      printf "  soma exchange:    %d gates, %.1f ms (média %.3f ms)\n", ec, esum, (ec?esum/ec:0)
    }
  ' "$L"
done

echo
echo "========== 4. Falhas / fallbacks / desync =========="
for L in "$LEADER_LOG" "$WORKER_LOG" "$SOLO_LOG"; do
  [ -z "$L" ] && continue
  echo "--- ${L} ---"
  grep -iE "fallback|failed|timeout|device lost|permission_fault|CS has been|diverg|garbage" "$L" | grep -viE "not implemented" | head -8
done
