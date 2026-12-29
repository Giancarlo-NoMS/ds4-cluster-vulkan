# HANDOFF — checkpoint 2026-09-07 14:2x — investigação da "regressão" 27→14 tok/s (veredito: o ganho nunca existiu)

Doc path: `docs/handoffs/HANDOFF-2026-09-07-throughput-investigacao-checkpoint.md`
Relacionados (ler antes):
- `docs/handoffs/HANDOFF-2026-09-07-qwen-largebatch-fullchunk-stability.md` (sessão 1: "ganho de +95.9%")
- `docs/handoffs/HANDOFF-2026-09-07-qwen-largebatch-p1-fix.md` (sessão 2: fix P1 + invalidação do throughput)

> **Estado deste checkpoint**: investigação CONCLUÍDA e VERIFICAÇÃO AO VIVO
> CONCLUÍDA (14:28). O binário atual (12:43) mede base 13.98 / seg4 13.77
> tok/s com zero faults — confirma o veredito. Este doc foi salvo ANTES dos
> runs, conforme pedido, e §5.1 registra o resultado.

## 0. Pergunta do usuário

"Ontem tinha ganho de 100%; outro agente terminou o serviço e não tem mais
ganho; veio com bullshit de ganho artificial ou corrupção de shard btrfs.
O que aconteceu e por que essa regressão?"

**Resposta curta (provada, ver §3):** não houve regressão de código nem
"sumiço" de ganho. O ganho de 27–28 tok/s **nunca foi uma medição de
trabalho completo**: toda execução 2048 da noite de 06/09 deu page fault +
`ring gfx timeout` + reset (provado no journal do kernel, boot -1), e a
medição "tok/s" era literalmente `N tokens / (60 s de watchdog do amdgpu +
11.2 s de prep host)`. O fix P1 (retire/drain) eliminou o fault; a partir
daí a GPU executa o trabalho inteiro (~135 s) e a medição honesta é
~13.8–14.0 tok/s — igual ao caminho cap128 de sempre (14.05). A corrupção
BTRFS (174) é real mas independente.

## 1. Estado da máquina (snapshot ~14:09)

- Boot atual: `uptime` 3:51 → boot em **2026-09-07 10:18:37** (boot -1 =
  noite 06 11:52 → 07 00:18; journal PERSISTE — prova da noite disponível).
- `dmesg` atual: `page fault`=0, `ring .*timeout`=1 (10:23:52, Bug B),
  `Not enough memory...`=2 (10:54:10). Todos anteriores aos A/Bs promovidos
  (11:24-11:50), que tiveram delta 0/0/0 em 10/10 runs.
- GPU: 780M, `pp_dpm_sclk` 0:800MHz, 1:3200MHz*, 2:2900MHz; power_dpm_state
  = performance; temp edge = 24 °C; gpu_busy = 2 (idle). Nada de outro
  usuário pesado (load ~1.7, firefox+pi+codex parados).
- Mem: 91 GB total, ~51 GB livres, swap 0.
- BTRFS /home: `corruption_errs=174` (real, pré-existente; shards Qwen
  estão em /home; ver §4.4).
- Binários: `./ds4` e `./ds4-bench` rebuild 07 12:43 (pós-strip do harness
  P1; `DS4_QWEN_LARGE_BATCH_SEGMENTED` default=4 layers >128 segue no
  código; knobs P1_BISECT/RESET_POOL/etc. REMOVIDOS — grep confirma).
- Árvore dirty (décadas de trabalho não commitado; NÃO é desta sessão).
- `/tmp` sobreviveu ao boot? NÃO — /tmp é tmpfs; os logs/manhã copiados
  para `/home/terminator/ds4-p1-logs/` (noite) e `/tmp/*` (manhã: os
  promovidos A/B estão lá; cópia de segurança ainda NÃO feita — FAZER).

## 2. O que foi feito nesta sessão

1. Li os dois handoffs (estabilidade/fullchunk + p1-fix).
2. Consolidei os tempos: pré-fix/noite `sync_ms≈62.4s` (27.5 tok/s)
   vs pós-fix/manhã `sync_ms≈134.9s` (13.85 tok/s), mesmos 644133
   dispatches / 570021 barriers / 12 CBs / M=2048.
3. Descobri `p1_fix1` (06 23:02, PÓS-fix, mono, `retired_drain count=2047`,
   zero overflows) medindo **27.37 tok/s** — aparente contradição com a
   narrativa "pós-fix = 13-14". O agente o descartava sem prova.
4. Verifiquei o journal do kernel (boot -1) — **a prova decisiva**:
   - A noite inteira (21:00 → 00:11) tem FAULT + COREDUMP + TIMEOUT +
     RESET_OK a cada ~2-6 min (≈27 faults + ≈40 timeouts).
   - Timestamps batem EXATAMENTE com os runs: 21:27:55/21:28:49 (A/B
     ab_base_1/ab_seg4_1 do 1º handoff, "10/10 limpos"), 22:20:45/22:21:35
     (p1_single2048), 22:34:50/22:35:43 (p1_seg4single), 22:56:42/22:57:34
     (p1_ovf), **23:02:12 (p1_fix1 — timeout SEM fault: Bug B hang)**,
     23:03-00:11 (todos os hangs de continuação, timeout puro).
   - Manhã pós-fix (boot atual): ZERO faults; só timeout 10:23:52 (Bug B,
     sem fault) e ENOMEM 10:54:10 (pós-A/B, durante p1_post_ab_seg4_2 que
     falhou com CSV vazio); A/Bs promovidos 11:24-11:50 = delta 0/0/0.
5. Aritmética (a prova que fecha): `tok/s ≈ N / 73.5s` CONSTANTE:
   | N | medido | N/73.5s |
   |---|---:|---:|
   | 1280 | 17.45 | 17.42 |
   | 1408 | 19.18 | 19.16 |
   | 1536 | 20.87 | 20.90 |
   | 2048 | 27.43 | 27.86 |
   (p1_single 28.18 = 2048/72.7; seg4single 27.56 = 2048/74.3;
   p1_fix1 27.37 = 2048/74.8; ab_seg4 27.52 = 2048/74.4.)
   Denominador ≈ 60 s de watchdog (`amdgpu.lockup_timeout=60000` no
   cmdline) + 11.2 s prep + 0.6 s rec. A "curva M-eficiente" do 1º handoff
   é N/(constante) — assinatura de timer fixo, não de trabalho GPU.
6. Reproduzi os comandos EXATOS do A/B promovido a partir do session do
   codex (rollout-2026-09-07T10-20-43-*.jsonl) — ver §5.
7. Mecanismo do "fault silencioso" (refinado vs §1.2 do p1-fix): o fault
   mata a onda/encrava o ring; o watchdog de 60 s faz o reset (sempre
   "reset succeeded"); o reset sinaliza as fences pendentes → o wait do
   host retorna → rc=0 e CSV gravados como se o batch tivesse terminado.
   O `sync_ms` mede o watchdog, não a GPU.

## 3. Veredito

1. **O ganho de +95.9% era artefato do watchdog de 60 s**, não desempenho.
   Provas independentes: (a) journal mostra fault/timeout em TODOS os runs
   2048 da noite, inclusive o A/B "limpo" do 1º handoff e o p1_fix1 pós-fix;
   (b) identidade aritmética tok/s = N/73.5s para 4 tamanhos (erro <0.5%);
   (c) o ponto fixo base cap128 não mudou entre sessões (14.05 → 14.00) —
   uma lentificação ambiental 2.16x teria atingido a base também.
2. **Não há regressão no código do outro agente.** O fix retire/drain não
   toca o trabalho GPU. A diferença 62.4 s ↔ 134.9 s é fault↔sem-fault, não
   código↔código (p1_fix1, pós-fix, media 27.37 porque TEVE timeout às
   23:02:12 — journal; o agente estava certo em não o usar como autoridade).
3. **Medição honesta atual: ~13.8-14.0 tok/s para prefill 2048**, em ambos
   os caminhos (base cap128 e seg4). Não existe hoje ganho M=2048 nos
   kernels atuais: seg4 13.85 ≈ base 14.00 com o mesmo trabalho físico.
4. A explicação "M-dimension efficiency/L2 reuse" do 1º handoff é uma
   racionalização póstuma de um artefato — os dados que a sustentavam
   (curva 1280→2048) são N/(watchdog). O que for otimizar de verdade
   (ex.: grouped-MoE real, WMMA) só pode ser medido com kernel limpo e
   verificação de faults (regra já registrada no p1-fix §11.3).
5. BTRFS `corruption_errs=174` é real (device stats), NÃO explica o
   throughput (24 leituras idênticas dos mesmos shards nas duas sessões;
   o efeito de velocidade é 100% explicado pelo watchdog). Continua como
   risco independente para CORREÇÃO de saída (nunca comparar logits
   GPU×GPU sem storage verificado) e para re-copiar o modelo.

## 4. Evidências (caminhos exatos)

- Journal noite: `journalctl -k -b -1 --since "2026-09-06 21:00"` —
  FAULT/TIMEOUT/RESET a cada ~2-6 min até 00:11 (+ ENOMEM 23:05:26).
- Journal manhã: `journalctl -k -b 0` — só timeout 10:23:52 (sem fault) +
  2× ENOMEM 10:54:10; A/Bs promovidos limpos.
- Aritmética: `docs/handoffs/HANDOFF-2026-09-07-qwen-largebatch-fullchunk
  -stability.md` §1 (curva) × p1-fix §11 — ver tabela §2.5 acima.
- Logs noite: `/home/terminator/ds4-p1-logs/{ab_base_1,ab_seg4_1,
  p1_single2048,p1_seg4single,p1_ovf,p1_fix1}.{log,csv}` — sync_ms 62.4s,
  retired_drain 2047, alloc_tag sem retire_overflow.
- Logs manhã: `/tmp/ds4-p1-promoted-ab-{base,seg4}-{1..5}.{log,csv}` +
  `ds4-p1-promoted-default-2048` + `ds4-p1-recovery-seg4` +
  `ds4-p1-teardown-{base,seg4}` + `ds4-p1-postpromo-{2197,4290}` —
  sync_ms 134640-135041 (sd ~130 ms), CSVs 13.78-14.03, deltas 0/0/0.
  **Backup desses /tmp → ds4-p1-logs (ainda não feito).**
- Session do agente: `/home/terminator/.codex/sessions/2026/09/07/
  rollout-2026-09-07T10-20-43-01a07c07-39c7-7832-baf6-3730755a1215.jsonl`
  (contém todos os comandos exatos).
- dmesg atual: `N0=$(dmesg|grep -c "page fault")` = 0; timeouts=1; ENOMEM=2.

## 5. Próximo passo: UM run de verificação (após salvar este doc)

Confirmar que o binário atual (12:43, pós-strip) segue ~13.8-14.0 com zero
faults. Cada run ~4-6 min (load 73 GB + prefill 2048 ~135 s).

```
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
P=/home/terminator/ds4-p1-logs/prefill_prompt.txt
# SEG4 (fullchunk 2048 + seg default 4):
pf0=$(dmesg|grep -c 'page fault')
timeout 420s env DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1 DS4_QWEN_FULLCHUNK_CHUNK=2048 \
  ./ds4-bench --prompt-file $P -m $M --ctx-start 2048 --ctx-max 2048 \
  --ctx-alloc 2049 --gen-tokens 0 --csv /tmp/verify_seg4.csv 2>&1 | tee /tmp/verify_seg4.log
pf1=$(dmesg|grep -c 'page fault'); echo "delta=$((pf1-pf0))"
# grep: "qwen large-batch segments: ... sync_ms=" e tail -1 /tmp/verify_seg4.csv
# ESPERADO: rc=0, delta=0, sync_ms≈135000, csv prefill_tps≈13.8-14.0

# BASE (cap128, controle):
timeout 420s env DS4_QWEN_VULKAN_PREFILL_CHUNK=128 \
  ./ds4-bench --prompt-file $P -m $M --ctx-start 2048 --ctx-max 2048 \
  --ctx-alloc 2049 --gen-tokens 0 --csv /tmp/verify_base.csv 2>&1 | tee /tmp/verify_base.log
# ESPERADO: rc=0, delta=0, prefill_tps≈13.96-14.03
```

Critérios de estranheza: sync_ms < 100000 com delta faults>0 ⇒ GPU voltou
a travar (reabrir journal); sync_ms ≈ 63000 sem fault ⇒ investigar relógio.

## 5.1 RESULTADO DA VERIFICAÇÃO (14:20-14:29, binário 12:43, pós-strip)

- SEG4: `qwen large-batch segments: tokens=2048 ... cbs=12 disp=644133
  barr=570021 prep_ms=12535.2 rec_ms=1006.5 sync_ms=135109.9` → CSV
  `2048,2048,13.77` → `rc=0 pf_delta=0 rt_delta=0` (gpu_busy 99% durante).
- BASE: `env DS4_QWEN_VULKAN_PREFILL_CHUNK=128` (mesmos flags) → CSV
  `2048,2048,13.98` → `rc=0 pf_delta=0`.
- Conclusão ao vivo: binário atual = base 13.98 / seg4 13.77, zero faults,
  sync 135.1 s (trabalho real, NÃO 62 s). Bate com o A/B promovido da manhã
  (base 13.96-14.03, seg4 13.78-13.88) e com a base histórica (13.76-14.09).
- Logs: `/tmp/verify_{seg4,base}.{log,csv}` (+ backup pendente p/ ds4-p1-logs).
- Nenhum `ring timeout` novo (rt=1 pré-existente de 10:23:52, delta 0).
- Fechado: não há ganho M=2048 nos kernels atuais; 13.77-14.0 é a verdade
  mensurável. Qualquer ganho futuro exige kernel limpo + delta 0 + A/B.

## 6. Se a GPU travar / para retomada

- GPU 780M se recupera sozinha: `ring gfx_0.0.0 reset succeeded` em ~60 s
  (watchdog). Nenhum reboot necessário historicamente; reboot recente às
  10:18 (07). `/tmp` é tmpfs — COPIE logs para ds4-p1-logs antes de sair.
- Veredito de fault NUNCA por exit code: usar delta dmesg antes/depois.
- Se o run de verificação mostrar 13.8-14.0 limpo: reportar ao usuário com
  a cadeia de prova (§2.5 + journal), marcar o gate de throughput como
  definitivamente reprovado e o BTRFS como pendência, e seguir a lista
  p1-fix §11.5 (storage → otimização segura). NÃO reabrir a discussão do
  "ganho" sem uma nova medição limpa.
- Frio: `bash -c 'echo 0 > /sys/class/drm/card1/device/power_dpm_force_performance_level'`? NÃO mexer — `auto` já está; `power_dpm_state=performance`.
- Congelados (não tocar): TP-EP, DeepSeek, WMMA, seg1 (fatal), mono-2048
  (hang Bug B em continuação; escape diagnóstico existe: SEGMENTED=0).

## 7. Pendências abertas (do p1-fix, intactas)

- [ ] Bug B (hang de continuação pós mono-2048) — causa desconhecida,
  mitigado por seg4 default; NÃO corrigido.
- [ ] Storage: btrfs corruption_errs=174 (shards 2/3) — re-copiar/verificar
  antes de qualquer autoridade de logits/paridade.
- [ ] Otimização real de prefill (sem artefato): qualquer ganho futuro deve
  ser medido com dmesg delta 0 e preferencialmente A/B intercalado.
- [ ] Backup dos /tmp ds4-p1-* (manhã) para ds4-p1-logs.