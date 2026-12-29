#!/usr/bin/env bash
# pi-resume.sh — digest de retomada para uma sessão nova depois de uma queda.
#
# Uso: scripts/pi-resume.sh
# Imprime o estado mínimo para o agente se localizar sem varrer o repo:
# RESUME.md, estado das filas, runs vivos, GTT/mem, Xorg, falhas de CS do
# amdgpu e git.  Mantenha docs/handoffs/RESUME.md atualizado a cada etapa.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
A="docs/handoffs/artifacts/deepseek-prefill-compressor-20260922"
AB="docs/handoffs/artifacts/deepseek-prefill-coopmat-20260923"

echo "== pi-resume $(date '+%F %T %z') =="
uptime
echo
echo "== RESUME.md (topo) =="
sed -n '1,70p' docs/handoffs/RESUME.md 2>/dev/null || echo "   (RESUME.md ausente!)"
echo
echo "== filas conhecidas =="
for pair in \
    "$A/state-b $A/queue-b.queue" \
    "$A/state-c $A/queue-c.queue" \
    "$A/state-dumps4096 $A/queue-dumps4096.queue" \
    "$A/state-gates2 $A/queue-gates2.queue" \
    "$AB/state-ab-audit $AB/queue-tp-ab-audit.queue"; do
    set -- $pair
    [ -f "$2" ] || continue
    echo "-- $(basename "$2")"
    scripts/vk-queue.sh --status --state "$1" "$2" 2>/dev/null | sed 's/^/   /'
done
echo
echo "== processos ds4 =="
ps -eo pid,etime,cmd | grep -E '(^|/)ds4(-bench|-server|-eval|-agent)?( |$)' | grep -v grep || echo "   (nenhum)"
echo
echo "== GTT / mem =="
for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    [ -r "$f" ] || continue
    awk -v f="$f" '{printf "   %s: %.2f GiB / 88.00 GiB\n", f, $1/1073741824}' "$f"
done
awk '/^MemAvailable:/{printf "   MemAvailable: %.1f GiB\n", $2/1048576}' /proc/meminfo
echo
if pgrep -x Xorg >/dev/null 2>&1; then
    echo "== Xorg: VIVO — runs com --ctx-max > 2048 são pulados pela fila =="
else
    echo "== Xorg: ausente — headless liberado (teto 85 GiB/3000 MiB) =="
fi
echo
echo "== amdgpu CS failures no dmesg (acumulado) =="
dmesg 2>/dev/null | grep -c "Not enough memory for command submission" || echo 0
echo
echo "== git =="
git log --oneline -1
git status --short | head -25
echo
echo "PRÓXIMO PASSO: ler docs/handoffs/RESUME.md e o handoff mais recente citado nele."
