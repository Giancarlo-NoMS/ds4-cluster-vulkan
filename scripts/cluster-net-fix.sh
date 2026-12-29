#!/usr/bin/env bash
#
# cluster-net-fix.sh — reata o link direto 25GbE líder <-> worker depois
# de troca de slot da Mellanox.
#
# Contexto (2026-10-06): a placa do líder saiu do slot PCI 01 para o 0b; o
# netdev virou enp11s0f0np0 e o device RDMA rocep11s0f0, enquanto os
# harnesses do ds4 usam `--rdma-device rocep1s0f0` fixo.  Este script:
#   1. grava /etc/systemd/network/10-mlx0.link casando o MAC da porta f0
#      e fixando de volta o nome enp1s0f0np0 (o nome do RDMA deriva dele);
#   2. prende ao MAC da porta o perfil NetworkManager com o IP 10.10.10.x
#      (funciona com o nome antigo ou o novo, e sobrevive a outro slot);
#   3. desliga o autoconnect de perfis DHCP concorrentes nessa porta;
#   4. aplica ao vivo (down + udevadm trigger + rdma dev set name);
#   5. sobe a porta, ativa o perfil e testa o ping do par.
#
# Rode em CADA nó (como root; o script se re-executa com sudo se preciso):
#   sudo scripts/cluster-net-fix.sh              # detecta líder/worker
#   sudo scripts/cluster-net-fix.sh --role worker
#   sudo scripts/cluster-net-fix.sh --dry-run    # só mostra o que faria
#   sudo scripts/cluster-net-fix.sh --reboot     # reinicia se o live falhar
#
set -euo pipefail

ORIG=("$@")
LINK_NAME=enp1s0f0np0
LINK_FILE=/etc/systemd/network/10-mlx0.link
RDMA_NAME=rocep1s0f0
ROLE=
DO_REBOOT=0
DRY=0

die() { echo "cluster-net-fix: $*" >&2; exit 1; }

usage() {
    cat <<'EOF'
uso: cluster-net-fix.sh [--role leader|worker] [--dry-run] [--reboot]
  --role     força o papel (senão detecta pelo IP 10.10.10.1/.2 dos perfis)
  --dry-run  mostra os comandos sem alterar nada
  --reboot   reinicia no fim se o rename ao vivo não pegar
EOF
}

run() {
    if [ "$DRY" = 1 ]; then
        printf '  +'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

while [ $# -gt 0 ]; do
    case $1 in
        --role) ROLE=${2:-}; shift 2 ;;
        --role=*) ROLE=${1#*=}; shift ;;
        --reboot) DO_REBOOT=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "opção desconhecida: $1 (veja --help)" ;;
    esac
done

[ "$DRY" = 1 ] || [ "$(id -u)" -eq 0 ] || exec sudo -- "$0" "${ORIG[@]}"

# --- detecção ---------------------------------------------------------------

# Porta f0 da Mellanox (driver mlx5_core, função PCI .0).
find_f0() {
    local n drv pci
    local -a f0=()
    for n in /sys/class/net/*; do
        n=${n##*/}
        [ -e "/sys/class/net/$n/device/driver" ] || continue
        drv=$(basename "$(readlink -f "/sys/class/net/$n/device/driver")")
        [ "$drv" = mlx5_core ] || continue
        pci=$(basename "$(readlink -f "/sys/class/net/$n/device")")
        case $pci in *.0) f0+=("$n") ;; esac
    done
    [ "${#f0[@]}" -eq 1 ] || die "esperava 1 porta Mellanox f0, achei ${#f0[@]}: ${f0[*]:-nenhuma}"
    printf '%s' "${f0[0]}"
}

# Papel pelo IP estático já existente nos perfis.
detect_role() {
    local c ip l=0 w=0
    while IFS= read -r c; do
        ip=$(nmcli -t -g ipv4.addresses con show "$c" 2>/dev/null || true)
        case $ip in
            *10.10.10.1*) l=1 ;;
            *10.10.10.2*) w=1 ;;
        esac
    done < <(nmcli -t -f NAME con show)
    if [ "$l" = 1 ] && [ "$w" = 0 ]; then
        echo leader
    elif [ "$w" = 1 ] && [ "$l" = 0 ]; then
        echo worker
    fi
}

# Perfil NM que já carrega o IP do nó.
find_profile() {
    local want=$1 c ip
    while IFS= read -r c; do
        ip=$(nmcli -t -g ipv4.addresses con show "$c" 2>/dev/null || true)
        case $ip in *"$want"*) printf '%s' "$c"; return 0 ;; esac
    done < <(nmcli -t -f NAME con show)
    return 1
}

is_active() {
    local c
    while IFS= read -r c; do
        [ "$c" = "$1" ] && return 0
    done < <(nmcli -t -f NAME con show --active)
    return 1
}

# --- execução ---------------------------------------------------------------

[ -n "$ROLE" ] || ROLE=$(detect_role)
case $ROLE in
    leader) IP=10.10.10.1; PEER=10.10.10.2 ;;
    worker) IP=10.10.10.2; PEER=10.10.10.1 ;;
    *) die "não detectei o papel (use --role leader|worker)" ;;
esac

CUR=$(find_f0)
MAC=$(cat "/sys/class/net/$CUR/address")
echo "== nó $ROLE: $CUR ($MAC) -> $LINK_NAME $IP/24, par $PEER"

# 1. Fixa o nome do netdev pelo MAC.  O device RDMA deriva do nome do
#    netdev (60-rdma-persistent-naming), então isto mantém rocep1s0f0.
link_body=$(printf '# cluster ds4: fixa a Mellanox f0 em %s (os harnesses usam\n# --rdma-device %s)\n[Match]\nMACAddress=%s\n[Link]\nName=%s\n' "$LINK_NAME" "$RDMA_NAME" "$MAC" "$LINK_NAME")
if [ -f "$LINK_FILE" ] && [ "$(cat "$LINK_FILE")" = "$link_body" ]; then
    echo "= $LINK_FILE já está correto"
elif [ "$DRY" = 1 ]; then
    echo "  + gravaria $LINK_FILE:"
    printf '%s\n' "$link_body" | sed 's/^/    /'
else
    [ -f "$LINK_FILE" ] && cp -a "$LINK_FILE" "$LINK_FILE.bak.$(date +%s)"
    printf '%s\n' "$link_body" > "$LINK_FILE"
    chmod 0644 "$LINK_FILE"
    echo "= gravado $LINK_FILE"
fi

# 2. Perfil com IP fixo.  Só troca o binding se ele não sobreviver ao
#    rename: vale o nome canônico (o .link o mantém) ou o MAC da porta.
if PROFILE=$(find_profile "$IP"); then
    :
else
    PROFILE=Mellanox-Link
    run nmcli con add type ethernet con-name "$PROFILE" ifname "$LINK_NAME" ip4 "$IP/24"
fi
cur_iface=$(nmcli -t -g connection.interface-name con show "$PROFILE" 2>/dev/null || true)
cur_mac=$(nmcli -t -g 802-3-ethernet.mac-address con show "$PROFILE" 2>/dev/null || true)
cur_mac=${cur_mac//\\/}
binding_ok=
[ "$cur_iface" = "$LINK_NAME" ] && binding_ok=1
[ -n "$cur_mac" ] && [ "${cur_mac,,}" = "${MAC,,}" ] && binding_ok=1
if [ -z "$binding_ok" ]; then
    run nmcli con mod "$PROFILE" connection.interface-name "$LINK_NAME" \
        802-3-ethernet.mac-address "$MAC"
else
    echo "= perfil $PROFILE já casa com a porta (iface=${cur_iface:-vazio} mac=${cur_mac:-vazio})"
fi
run nmcli con mod "$PROFILE" \
    ipv4.method manual \
    ipv4.addresses "$IP/24" \
    ipv4.never-default yes \
    connection.autoconnect yes \
    connection.autoconnect-priority 100

# 3. Perfis "cabeada N" da mesma porta, sem IP, não devem disputar o attach.
while IFS= read -r c; do
    [ "$c" = "$PROFILE" ] && continue
    ifc=$(nmcli -t -g connection.interface-name con show "$c" 2>/dev/null || true)
    case $ifc in "$CUR"|"$LINK_NAME") ;; *) continue ;; esac
    [ -n "$(nmcli -t -g ipv4.addresses con show "$c" 2>/dev/null || true)" ] && continue
    run nmcli con mod "$c" connection.autoconnect no
done < <(nmcli -t -f NAME con show)

# 4. Aplica ao vivo: derruba e renomeia o netdev (o .link preserva o
#    nome no próximo boot); o RDMA é renomeado logo abaixo.  Sem reboot.
if [ ! -e "/sys/class/net/$LINK_NAME" ]; then
    run nmcli con down "$PROFILE" || true
    run ip link set "$CUR" down
    run ip link set "$CUR" name "$LINK_NAME"
    run udevadm settle
    if [ "$DRY" != 1 ] && [ ! -e "/sys/class/net/$LINK_NAME" ]; then
        echo "!! o rename ao vivo não pegou; o .link vale no próximo boot"
        [ "$DO_REBOOT" = 1 ] && systemctl reboot
        exit 1
    fi
fi

cur_rdma=
for r in "/sys/class/net/$LINK_NAME/device/infiniband/"*; do
    [ -e "$r" ] || continue
    cur_rdma=${r##*/}
    break
done
if [ -n "$cur_rdma" ] && [ "$cur_rdma" != "$RDMA_NAME" ] && [ ! -e "/sys/class/infiniband/$RDMA_NAME" ]; then
    run rdma dev set "$cur_rdma" name "$RDMA_NAME" \
        || echo "!! rdma dev set falhou; o reboot aplica (ou use --rdma-device $cur_rdma)"
fi

# 5. Sobe e confere.
run ip link set "$LINK_NAME" up
is_active "$PROFILE" || run nmcli con up "$PROFILE"

if [ "$DRY" != 1 ]; then
    if [ "$(cat "/sys/class/net/$LINK_NAME/carrier" 2>/dev/null)" != 1 ]; then
        echo "!! sem carrier em $LINK_NAME (DAC/par inativo): reencaixe o cabo"
    fi
    ip -br addr show "$LINK_NAME" || true
    echo "== RDMA: $(ls /sys/class/infiniband/ 2>/dev/null | tr '\n' ' ')"
    if ping -c2 -W2 "$PEER" >/dev/null 2>&1; then
        echo "== ping $PEER OK"
    else
        echo "!! ping $PEER falhou"
    fi
fi
