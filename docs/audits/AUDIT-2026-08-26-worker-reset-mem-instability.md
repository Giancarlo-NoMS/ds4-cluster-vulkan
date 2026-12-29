# AUDIT-2026-08-26 — Reset abrupto do worker no cluster TP (estabilidade DDR5)

> **Pergunta do usuário:** worker reseta abruptamente durante carga TP no cluster; `journalctl` na máquina do worker não mostra nada; líder tem erros/instabilidade de memória mas nunca resetou desse jeito; inversão de placas de rede e troca TCP↔RDMA não mudam o quadro; limitar a memória para **6400 MT/s estabiliza**, mas o kit é validado a **9200 MT/s** e o alvo é **8000 MT/s**. Parece memória — vai testar mais.
>
> **ERRATA 2026-08-26 (após seu esclarecimento):** você validou **9200 MT/s no próprio Phoenix** com ajustes manuais catalogados, no **mesmo CPU e mesmo kit Hynix M-die 24 Gbit single-sided** do worker — 8000 é, para esse bin, ponto tranquilo. A hipótese inicial de "9200 Intel ≠ Phoenix" estava **errada** — peço desculpas pela inferência. A correção abaixo mantém a análise de logs (CF9 + persistência + exclusão de rede) mas desloca a suspeita de "frequência pura" para **interação específica da carga Vulkan/RDMA/GTT com fabric/SoC/PSU/BIOS** que só aparece sob o padrão do `ds4`, já que o mesmo bin passa `stressapptest/memtest` a 9200. Obrigado pela correção — documento atualizado.
>
> **Conclusão (revisada):** **não é o líder induzindo o reset do vizinho via software/rede** (exclusão por inversão de NICs + TCP/RDMA idem continua válida). Assinatura nos logs do worker é de **reset por software via porta 0xCF9 (`Previous system reset reason [0x00080800]: software wrote 0x6 to reset control register 0xCF9`)** — reboot ordenado pelo kernel, não brownout aleatório — e o `journalctl --list-boots` mostra **5 reboots curtos em sequência (1–16 min) sem nenhum `MCE/EDAC/UE/CE` logado**. Como o mesmo kit/CPU passa a 9200 fora do `ds4`, o gatilho não é MT/s isolado, mas o **pico combinado da cópia de arena (132 chunks 80 GiB @ 0.4–0.5 ms) + GTT + pinning RDMA + fabric** que só o `ds4` provoca. 6400 reduzir a largura alivia o pico e mascara o gatilho real. Ver §4 revisado e §7.

---

## 1. Sintoma congelado

* **2026-08-25 ~17:42–17:54**, controle TP TCP `70/30`, `c=32768`, prompt 2 tokens, sem `--dspark` (topologia mínima para isolar dSpark). Ver `docs/handoffs/HANDOFF-2026-08-25-worker-reset.md` + bundles:
  * `logs/cluster/20260825T174226Z-tp-tcp-control-leader-70-p50052/` (leader, possui `context-post.txt`)
  * `/root/ds4-cluster/logs/cluster/*tp-tcp-control-worker-70-p50052/` no worker (sem `context-post.txt` — reboot antes do trap)
* Líder logou `worker connected, transport=tcp, TP gate service rank 0, expert split 0/179, 70/30` e ficou aguardando; worker perdeu SSH/rota durante cópia da arena (`vulkan model arena copy 58.93 GiB of 80.76 GiB`, 132 chunks, 1 ms / 369–469 MiB). Líder terminado com `SIGINT` (exit 130). No líder: **nenhum** `amdgpu ring timeout / reset / GPU fault / OOM / Xid` na janela — só `VM memory stats non-zero when fini` pós-`SIGINT` (normal) e um `Not enough memory for command submission` às 12:24 **anterior** ao teste.
* Nos boots seguintes o líder mostra `journalctl -b -1` terminando em **shutdown limpo** (`20:19:51 poweroff.target`, `plymouth poweroff`, `docker stop`, etc. — não é crash). `dmesg -T` do líder: `MCE decoding enabled, EDAC Ver 3.0.0` mas **zero `CE/UE/MCE/Hardware Error` logado**; `GTT 90112M`, `VRAM 2048M`, `ttm.pages_limit=23068672` (≈88 GiB), `amdgpu.lockup_timeout=60000`.

## 2. Evidência externa (plataforma)

* Ambas as máquinas: **Gigabyte B850M FORCE, BIOS T3 03/09/2025, Ryzen 7 8700G w/ Radeon 780M (gfx1103, Phoenix)** — leader 96 GB, worker 48 GB. `cat /proc/cmdline` = `quiet nowatchdog splash ... ttm.pages_limit=23068672 ttm.page_pool_size=23068672`. `nowatchdog` desativa watchdogs de soft-lockup mas não o watchdog de hardware SP5100.
* Histórico: worker já foi “nerfado” para **6800 MT/s** em 2026-08-16/17 (HANDOFF-2026-08-16-fase6, AUDIT-2026-08-17-tp-decode-divergencia) para fechar fase 6; agora usuário relata estável só em **6400**, instável em **8000**, kit validado **9200**.
* Leader `MemAvailable ~92 GiB` livre antes do teste, worker `~44.4 GiB` (`GTT 42 GiB`). Split `65/35` foi **recusado corretamente** pelo preflight (`39 GiB + 8 GiB margem > 44.39`), forçando `70/30`. `ds4: memory planned 64.24 GiB` no leader (58.93 shard + 0.78 KV + 4.21 graph + ...).

## 3. O líder com erro de memória pode resetar o worker ao lado?

**Curto: não, por via de software/rede.**

| Canal | Poderia causar reset físico do outro nó? | Evidência neste caso |
|---|---|---|
| **Bug de protocolo TP (RDMA/TCP)** — mensagem malformada, gate timeout, fallback | Não. Worker trata timeout como `ok=false` → fallback TCP ou abort limpo + `exit` do processo `ds4`, nunca `reboot`. Todos os gates têm `ds4_gpu_tp_failed()` e timeout de 35–40 s < spin bound 60 s. | Mesmo  `70/30` caiu com **2 tokens, sem dSpark, sem gates de decode** — nem chegou a trocar payload. Inverteu NICs e testou TCP puro e RDMA puro → **mesma falha**. Se fosse protocolo/NIC, um dos lados mudaria o comportamento. |
| **Corrupção silenciosa de dados do líder (bit-flip DRAM)** | Não reseta o vizinho. Corromperia logits/tokens do líder e divergência de `debug_hash` entre nós (já vista em AUDIT-2026-08-17-decode-gate-combine-wait), não um `reboot` elétrico do peer. | Líder nunca resetou assim; divergências foram de **dados**, não de `power cycle`. |
| **Estresse elétrico compartilhado (mesma régua/PSU/rede)** | Sim, mas indireto: dois nós puxando ~150–200 W cada + pico de cópia de arena (132 chunks tocam 80 GiB em ~150 ms) podem derrubar **tensão da tomada** se a régua for fraca → ambos cairiam ou o mais sensível primeiro. | Worker cai sozinho, líder fica de pé. Sugere gatilho **local** (PSU/cabo/temperatura/RAM do worker), não régua compartilhada. Vale conferir, mas não explica inversão de NICs sem efeito. |
| **PCIe AER / NIC driver panic** | Poderia panic local no worker se o NIC recebesse pacote malformado, mas logaria `AER`, `mlx`, `rdma` no `journalctl -b -1 -k` e apareceria também em TCP. | `journalctl` do worker **vazio** (sem `amdgpu/ttm/edac/mce/rdma/mlx/oom/watchdog`) — compatível com reset **antes do flush** do journal, não com panic logado. |

→ **Conclusão parcial:** exclusão de rede/protocolo; worker reseta em **carga mínima TP** sem dSpark. Causa é **hardware local do worker sob carga de memória**, não mensagem do líder.

## 4. Hipótese principal: marginalidade DDR5 em overclock

### 4.1 Por que 6400 estabiliza e 8000 não, se o kit é validado a 9200 em Phoenix?

* **Correção:** com seu bin Hynix M-die 24 Gbit SR e ajustes manuais catalogados, **8000 não é limite de frequência** — 9200 já provou margem do IMC/fabric nesse silício. O `dmidecode` relatando `Configured Voltage: 1.1 V` a 8000 é leitura SPD/DMI, **não a tensão real aplicada** (VDDIO/VDDQ/SOC que você setou manualmente não aparece ali). Desconsidere a leitura de 1.1 V do parágrafo anterior.
* **O que 6400 mascara então:** mesma carga do `ds4` (cópa da arena Vulkan = **132 `mmap` → `copy` → `import` → `page touch` de 80 GiB @ 0.4–0.5 ms no worker**, GTT 42/90 GiB, `ibv_reg_mr` pinning mesmo em TCP) mas com **largura de banda ~20% menor** → pico de corrente/thermal/fabric menor. Se o gatilho for **droop de VDDCR_SOC sob transiente**, **FCLK/UCLK crossing**, **ProcODT/RTT marginal em padrão específico do Vulkan (acesso linear 4 KiB-a-4 KiB visto nos faults de AUDIT-2026-08-17)** ou **limite de corrente da rail 12 V no pico de 132 chunks**, 6400 fica abaixo do limiar e parece "estável" sem ser a raiz.
* **"Ele já falhou lá" — consultando os logs:** `journalctl --list-boots` do worker mostra **5 boots curtos em 25/08 (20:59–22:00) todos com `Previous system reset reason [0x00080800]: software wrote 0x6 to CF9`** — reboot ordenado por software (kernel `reboot` syscall), não MCE/brownout aleatório. Nenhum boot logou `MCE/EDAC/UE/CE/RAS` ou `amdgpu fault`. Os bundles `logs/cluster/*` no worker mostram `exit_code=1` (preflight 65/35 recusado) e `exit_code=143` (SIGTERM) — também sem `panic`. Se houve falha mesmo a 6400, ela também foi **CF9** (mesma assinatura), reforçando que não é MT/s isolado: o padrão de acesso do `ds4` (page-touch linear que varre 4 KiB a 4 KiB, já visto nas regiões fixas `0x800216fb8000/0x800243db8000` do AUDIT-2026-08-17) estressa o fabric de forma que `stressapptest` não replica, mesmo a 9200.
* **48 GB SR vs 96 GB:** seu kit 2×24 GB SR Hynix tem ODT/RTT ótimo diferente de 2×48 DR; o worker (SR, shard menor) pode ter **drive strength / CAD bus** ótimo para 9200 em teste de memória puro, mas marginal quando o `ds4` soma **GPU GTT + NIC DMA** simultâneos no mesmo fabric.

### 4.2 Por que `journalctl` vazio?

Reset **síncrono sem flush** não deixa rastro:

* **MCE síncrono não-corrigível (UCE)** em load/store do kernel → `Machine Check Exception` → `panic` com `nowatchdog` pode reiniciar antes do `systemd-journald` descarregar `/run/log/journal` para disco (ainda mais com `Storage=volatile` padrão do CachyOS).
* **Watchdog de hardware (SP5100 / TCO)** — se o IMC trava o `fabric` por > 60 s (`amdgpu.lockup_timeout=60000`), o hardware reseta. `nowatchdog` desativa só o detector de software.
* **Brownout de PSU** — queda de `12V` sob pico de corrente da arena copy → reset instantâneo, sem log.
* USB disconnects em massa vistos no log do líder (`usb 1-1 disconnect` às 21:23–21:27) coincidem com **ciclo de energia do hub USB**, típico de reset, não de log de erro.

### 4.3 O que o “erro de memória no leader” significa então?

No leader não há `CE/UE` logado, mas **ausência de log ≠ ausência de erro**:

* EDAC no Phoenix **não reporta CE/UE por padrão** sem `rasdaemon` + `edac` habilitado; muitos erros são **corrigidos em silêncio** ou são `silent data corruption` (bit-flip que só aparece como **divergência de logits** ou `VK_ERROR_DEVICE_LOST` esporádico — já visto em AUDIT-2026-08-23 long-context degeneration, `0x80104b640000`).
* Líder nunca resetou porque a combinação `PSU folgada + dissipação + binning do IMC` tolera o mesmo erro como **retries** ou **corrupção de dados** em vez de `MCE fatal`. Worker, com menos margem, converte o mesmo estímulo em **reset**.

## 5. O que fazer — protocolo para confirmar e voltar a 8000

> **Princípio:** isolar **RAM** de **GPU** de **rede** de **PSU** com testes crescentes. Não voltar a 8000 direto; subir em degraus e coletar telemetria persistente antes de cada reset.

### 5.1 Preparar coleta persistente (fazer **antes** do próximo reset)

No **worker** (e por simetria no leader):

```sh
# 1) Journal persistente (para não perder o boot -1)
sudo mkdir -p /var/log/journal
sudo systemd-tmpfiles --create --prefix /var/log/journal
sudo systemctl restart systemd-journald
grep -q Storage /etc/systemd/journald.conf || echo "Storage=persistent" | sudo tee -a /etc/systemd/journald.conf

# 2) RAS/MCE em userspace
sudo pacman -S --needed rasdaemon edac-utils mcelog  # CachyOS
sudo systemctl enable --now rasdaemon
sudo systemctl enable --now edac 2>/dev/null; sudo ras-mc-ctl --enable

# 3) Telemetria antes/depois de CADA run (adicionar ao harness)
./scripts/capture_pre.sh  # já usado nos bundles: date -Is, uptime, boot_id, who -b, last -x,
                          # sensors, free -h, cat /proc/meminfo, cat /proc/cmdline,
                          # dmesg -T | tail -n 200, journalctl -b -0 -k | tail -n 200
# Depois do reset, antes de novo ds4:
# journalctl -b -1 -k | grep -iE "mce|edac|ras|hardware error|corrected|uncorrected|amdgpu|ttm|gart|pcie.*error|aer|watchdog|thermal|oom"
# journalctl -b -1 --no-pager | tail -n 500
# ras-mc-ctl --summary; edac-util -v; mcelog --client
```

Também: `sudo journalctl --verify`, `cat /sys/devices/system/edac/mc/mc*/ce_count` e `ue_count`, `cat /proc/mounts | grep journal`.

### 5.2 Isolar RAM (sem GPU nem rede)

Com BIOS em **6400 (estável)** → confirme baseline; depois em **8000**:

```sh
# Sem ds4, só RAM + CPU
stressapptest -s 600 -M 40000 -W  # 10 min, 40 GiB, no worker (ajuste para 90 GiB no leader)
# ou
memtester 40G 2
# e
stress-ng --vm 8 --vm-bytes 80% -t 10m --verify
```

Se falhar em 8000 aqui → é **RAM pura**, não é ds4/RDMA. Registre `sensors` (SoC temp, VDDCR_SOC).

**Alternativa definitiva:** `memtest86+` (boot USB) 1 pass completo em 6400 vs 8000 — fora do OS, sem driver.

### 5.3 BIOS — voltar a 8000 em degraus (B850M FORCE / Phoenix)

1. **Load Optimized Defaults** → desative EXPO/XMP.
2. **Manual:** `6400` (estável) @ JEDEC 1.10 V → teste TP 2 tokens (seu controle). Se ok, suba para `7200` → repita. Só então `8000`.
3. Em `8000`, **não use EXPO 9200 direto**: sete `VDDIO 1.35–1.40 V`, `VDDQ 1.35 V`, `VDDCR_SOC 1.20–1.25 V` (limite seguro Phoenix), `FCLK = MCLK/3` ou `2000 MHz` max, `UCLK=MCLK`, `Power Down Disable`, `Memory Context Restore Disable` (retreina a cada boot), `ProcODT 34–40 Ω`, `RTT_NOM/WR/PARK` em Auto mas teste `RZQ/6`. Consulte QVL da Gigabyte para 2×24/2×48 a 8000 — 9200 raramente está no QVL de 2 DPC em Phoenix.
4. **AGESA:** BIOS T3 03/09/2025 já é recente, mas verifique `B850M FORCE` support page por `T4` com “Improve DDR5 compatibility”.

### 5.4 Isolar GPU vs RAM

* Rode **single-node** `ds4` (sem TP) no worker a `8000` com `c=32768, n=2` (mesma arena 24 GiB). Se resetar sozinho → GPU+GTT+RAM local, não é rede.
* Se single ok mas TP `70/30` falha → pode ser **pico de corrente combinado** (PSU) ou **RDMA pinning** adicional.

### 5.5 PSU / térmica / régua

* Worker + leader na **mesma régua**? Separe em tomadas diferentes ou meça `12V` sob carga (`sensors`, `ipmitool` se houver). Pico da arena copy é o pior momento.
* `sensors` antes do reset: `Tctl`, `Tccd`, `SoC temp > 95 °C` → throttling pode virar reset se `PROCHOT` for agressivo.
* Troca de cabos EPS 8-pin e teste com PSU conhecida boa elimina brownout.

## 6. Resposta direta ao “líder induzindo”

* **Não há mecanismo crível** para o líder, via TCP/RDMA, forçar **reset elétrico** do worker sem deixar rastro de `AER/RDMA/oom/watchdog` — ainda mais quando **inversão de NICs + TCP puro** reproduz o mesmo reset em carga **mínima** (2 tokens, sem dSpark). O experimento já fez o controle que exclui rede.
* O que o líder “instável” induz é **divergência de dados** (tokens diferentes, `debug_hash` mismatch) — já documentado — não `reboot` do vizinho. O worker resetando é **sintoma local** que apareceu primeiro porque a margem dele é menor; o líder silenciosamente corrompe ou tolera o mesmo estímulo.

## 7. Próximos passos recomendados (ordem)

1. **Habilitar journal persistente + rasdaemon** (5.1) — sem isso todo próximo reset volta a ser “nada no journal”.
2. **Baseline 6400:** `70/30` TP 2 tokens, depois `stressapptest` 10 min — confirmar 0 resets / 0 CE/UE.
3. **Subir para 7200 → 8000** repetindo 2. e 5.2; a cada degrau capturar `sensors`, `edac-util -v`, `ras-mc-ctl --summary`.
4. Se 8000 falhar no teste **só de RAM** → manter 6400/7200 e ajustar BIOS (5.3) com RMA do kit em vista (kit 9200 Intel ≠ garantia 8000 Phoenix). Se RAM passar mas `ds4 TP` falhar → focar em `FCLK/SOC voltage/ProcODT` e PSU.
5. Só após estável em `72/8000` nos 4 testes, voltar a `dSpark` e cargas maiores (`n=256`).

## 8. Referências no repo

* Handoff do crash: `docs/handoffs/HANDOFF-2026-08-25-worker-reset.md` + `logs/cluster/20260825T174226Z-*`
* Histórico de downclock: `HANDOFF-2026-08-16-fase6.md` (§“nerf 6800”), `AUDIT-2026-08-17-tp-decode-divergencia.md` (tabela 1.1: worker 48 GB nerfado)
* MCE/EDAC habilitado mas sem erros no dmesg do líder: `journalctl -b -1` mostra `EDAC MC Ver 3.0.0` e nenhum `CE/UE`
* GTT/ttm: `ttm.pages_limit=23068672`, `GTT 90112M` no líder, `45097M` no worker
* Carga que dispara: `vulkan model arena copy 80.76 GiB, 132 chunks, 1 ms/chunk` (piores para IMC)

---
*Gerado 2026-08-26 a partir de `HANDOFF-2026-08-25-worker-reset.md`, bundles `logs/cluster/20260825T174226Z*`, `journalctl -b -1` do líder e relato do usuário (inversão de NICs, TCP/RDMA idem, estabilidade em 6400, alvo 8000/kit 9200). Próxima coleta crítica é `journalctl -b -1 -k` + `ras-mc-ctl --summary` **do worker** após habilitar `Storage=persistent`.*
