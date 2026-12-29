# HANDOFF — correções da auditoria pós-implementação (A01–A13)

Data: 2026-09-23 (sessão da noite). Base: [AUDIT-2026-09-23-deepseek-prefill-pos-implementacao](../audits/AUDIT-2026-09-23-deepseek-prefill-pos-implementacao.md).
Escopo executado: Etapas 1 e 2 do plano do audit (harness + defeitos
funcionais), com as correções de logging/contrato (A12/A13) e a melhoria
A04 atrás de flag. Nenhum default de produção foi revertido sem medição;
o gate do TP e o kill switch do fill seguem como estavam.

## 1. O que foi implementado

### A01/A02/A10 — harness com braços explícitos e veredito estruturado

`docs/handoffs/artifacts/deepseek-prefill-coopmat-20260923/tp-cm-run.sh`
foi reescrito:

- **Braços imutáveis** (`tp-q8k-ref`, `tp-q8k-cm`, `tp-fp32-ref`,
  `tp-fp32-cm`, `single-*-*`). Cada braço nomeia `DS4_VK_MOE_Q8K` e
  `DS4_VK_ATTN_PREFILL_CM` explicitamente; `TP_ENV` agora aborta (A01).
- O status file `status-<label>.txt` registra env efetivo, hashes dos
  binários dos dois ranks, `leader_exit`/`worker_exit`, `timeout`,
  `ssh_fail`, deltas de ring reset (com `unknown` quando o dmesg falha),
  linhas de Q8_K/COOPMAT por rank e a linha real de **dispatch counters**
  (`attn_dense/tiled/coopmat/skip`, `moe_q8k`, `q8_cm`).
- O worker é iniciado com PID gravado; a espera distingue `pgrep` sem
  processo (rc=1, terminou) de falha de SSH (rc≥2 → run rejeitado); o log
  e o exit code do worker são coletados por `cat` via SSH; o kill usa o PID
  do run.
- `tp-cm-verify.sh` revalida o contrato e o exit code do harness É o
  veredito: qualquer mismatch (líder, worker, timeout, SSH, hash
  divergente, ring reset novo, dmesg desconhecido, kernel inesperado,
  contador de dispatch ausente) falha o run independentemente do t/s.
- `run-reset-delta.sh` propaga o rc do comando e falha com reset novo
  (exit 5) ou dmesg desconhecido; `ALLOW_RESET=1`/`ALLOW_UNKNOWN_RESET=1`
  para runs diagnósticos.
- Teste CPU do contrato: `tests/test_tp_harness.sh` (16/16) com ds4/ssh/
  dmesg falsos cobrindo líder que falha, worker ocupado, SSH indisponível,
  reset novo, log faltando, kernel inesperado e o caminho feliz. Alvo
  `make test-tp-harness`.

### A11 — gates que provam qual kernel rodou

- `ds4_gpu_attn_prefill_dispatch_counts()` (+reset) contam dense/tiled/
  coopmat/skip reais; `DS4_VK_ATTN_PREFILL_COUNTS=1` imprime a linha
  `ds4: dispatch counters ...` no cleanup (usada pelo harness).
- `tests/test_vulkan_parity.c`: novo `test_attn_cm_ab` (gate isolado
  `DS4_VK_ATTN_CM_AB_ONLY=1`) com A/B explícito CM×tiled por família:
  raw 16, caudas 17/31/33, range TP, mixed f32 n_comp 6/17, masked com
  bias ±20/±100, ring, ring+mixed, top-k indexado e padding envenenado
  (prime com NaN + chamada exata de 17 linhas). Contadores provam o
  caminho; repetibilidade é bit-exata; limite relativo 5e-4 definido antes
  do teste. **411/0** no gate de atenção, **222/0** no gate só do A/B.
- `tests/test_vk_microbench.c` (M17): valida NQ/NKV/NC/TOPK, envenena a
  cauda padded (0x7e00) e exige que a conversão zere (A05), e o gate
  final é rc≠0 se `nonfinite>0`, `max_abs>1e-3`, `rms>1e-4` ou
  `max_rel(floor-1)≥5e-4`. `M17_ONLY` para depois do bloco (não roda mais
  a produção seguinte). Todos os 6 modos passam.

### A03 — raw de ring linearizado no CM (opt-in)

`vk_qwen_f32_to_f16.comp` ganhou `n_rows_pad` (A05) e o modo gather
`(raw_start + row) % raw_cap`; `ds4_gpu_qwen_f32_to_packed_rows_pad_gather_tensor`
expõe o gather. O seletor CM aceita `ring` quando
`DS4_VK_ATTN_PREFILL_CM_RING=1` (default OFF até o A/B de indexed/wrap).
Cobertura: parity A/B `ring16`, `ring16-mix`, `topk16-ring` (com CM_RING)
contra o oráculo CPU.

### A04 — cauda dense Q8 M%16 (opt-in)

`matvec_q8_0_common_ex`: com `DS4_VK_Q8_COOPMAT_TAIL=1`, o prefixo
`M & ~15` roda no coopmat e as 1–15 linhas restantes caem no
toktile/baseline com endereço deslocado (linhas são independentes).
Gate `DS4_VK_Q8_CM_TAIL_ONLY=1`: 4 shapes (1016/1031 nos shapes q_a e
shared) com contador CM≥4, controle com a flag off sem dispatch CM e
comparação da região da cauda contra o caminho f32 (max_abs < 1e-6 —
os kernels Q8_0 f32 compartilham a ordem de acumulação). **63/0**.

### A05 — padding de K/V zerado

O conversor escreve zero nas linhas `[n_rows, n_rows_pad)` no mesmo
dispatch (`n_rows_pad==0` preserva o contrato antigo). O caminho CM passa
`align16(n_kv)`/`align16(n_comp)`; cada reuse reescreve a cauda. Evidência
discriminante: parity `poison-prime` (32 linhas, NaN a partir da 17) →
`poison-check` (17 linhas exatas) finito e igual ao oráculo; M17 envenena
e o gate exige `nonfinite=0`.

### A06 — cauda de queries não lê máscara/IDs fora do limite

`vk_attn_prefill_cm.comp`: as leituras de `tk_visible`/cmask foram movidas
para `eff_pair()`, que retorna cedo (`s=NEG_INF`) quando `!row_ok`; todas
as lanes continuam nas barreiras. Cobertura: caudas 17/31/33, range com
`q_row0`, top-k com `n_q` ímpar.

### A07 — bias aditivo entra no máximo do softmax

`eff_pair()` é a única função de score+visibilidade+bias e é chamada nas
duas passadas; o máximo da passada 1 agora inclui o bias (exp(bias) podia
estourar f16 antes). Chaves totalmente mascaradas não contribuem
(`p = s > -1e30 ? exp(s-m) : 0`). Cobertura: masked +20/−100 contra o
oráculo CPU (que já somava o bias antes do max).

### A08 — cleanup do scratch CM

`ds4_gpu_cleanup` faz retire+drain, zera `g_attn_cm_raw16/comp16`,
capacidades e flag de print, antes de `ds4_vk_spans_release`; o relatório
de contadores e o reset também vivem ali.

### A09 — retire-on-grow uniforme no MoE

Todos os grows de `g_moe_rl_*`, `g_moe_tile*`, `g_moe_q8k_*` e
`g_attn_mask_scratch` trocaram `ds4_gpu_tensor_free` por
`ds4_vk_retire_tensor` (o free imediato podia destruir um BO ainda
referenciado por dispatches pendentes — a mesma classe corrigida no
output_a).

### A12 — captura de ring reset

`scripts/vk-ring-reset-capture.sh LABEL -- CMD...` grava boot_id, uptime,
GTT, MemAvailable e o delta de dmesg classificado por família
(watchdog/ring timeout, GPUVM fault, command-submission OOM, reset,
Xorg, protection fault, fence) no host e opcionalmente no worker
(`DS4_CAPTURE_REMOTE`). Diagnóstico; o rc é o do comando.

### A13 — contratos e logging

- `tiled kernel` só é impresso depois da escolha CM (um run coopmat não
  imprime mais o caminho errado); a mensagem de coopmat indisponível só
  aparece quando o kernel era elegível.
- A linha do MoE Q8_K passou para depois dos kill switches T8/down-tile e
  nomeia o par e o down efetivos.
- `DS4_PREFILL_CONTINUATION_CHUNK` valida a string inteira (antes
  `2048x` passava) e avisa quando o valor é inválido.
- `vk_push_zero_is_benign` cobre o conversor estendido (qwords 4/5
  escalares).

### A13 — memória (documentação; medição do conjunto vivo pendente)

O código atual mantém, no single-node B=1024, `g_moe_q8k_down_slots`
(B·6·4096·4 = 96 MiB), `g_moe_q8k_midq` (~14 MiB), `g_moe_q8k_xq`
(~4,8 MiB) e os descritores de tile; o `routed_down` do grafo foi removido
na campanha B mas o down Q8_K da campanha E ocupa o lugar. A economia de
`routed_down` **não** deve ser somada como se ainda estivesse presente. O
scratch gate/up de diagnóstico do par roteado tem os stores desligados sem
dump (campanha B), mas a alocação/exigência dos buffers [B,6,2048]
continua no caminho de prefill e precisa ser medida no conjunto vivo final
antes de reivindicar memória. TP mantém staging adicional por contrato.
O dequant persistente segue adiado: a cópia f16 do Q8_0 dense é ≈10,58 GiB
(64 B/32 valores), não os 5,62 GiB do Q8, e não cabe no envelope atual
(ver AGENT.md, rank 13 residual).

## 2. Evidência de execução (single-node, 2026-09-23)

| Gate | Resultado |
|---|---|
| `make test-tp-harness` | 16/16 |
| Full parity (`DS4_VK_ALLOW_FULL_PARITY=1`) | **2315 checks, 0 falhas** |
| MOE-only | 96/0 |
| `DS4_VK_ATTN_ONLY=1` | 443/0 |
| `DS4_VK_ATTN_CM_AB_ONLY=1` | 254/0 |
| `DS4_VK_Q8_CM_TAIL_ONLY=1` | 63/0 |
| M17 (6 modos, COMP_F32) | todos `gate OK` (nonfinite=0) |
| M17 shape real f32 | coopmat 97,0 ms vs tiled 843,8 ms (8,7×) |

Hashes do binário desta sessão: `ds4`=`42bac73347f9af31`,
`ds4-bench`=`38fd414ab11e7ece`, `ds4_vulkan.c`=`0adefeffb2b6dd9a`,
`ds4.c`=`fdc47e5ff8f25b12`, `test_vulkan_parity`=`724ba45539458c52`,
`test_vk_microbench`=`0442db3b7167bffe`,
`vk_attn_prefill_cm.comp`=`434b073c48694b05`,
`vk_qwen_f32_to_f16.comp`=`5d23a82ce51d279c`.

## 3. A/B da Etapa 1 (executado, 12/12 OK)

Fila `queue-tp-ab-audit.queue` (state `state-ab-audit`), braços
explícitos, ctx 2048 no F1024 (single e par comparáveis), F4096 só no par
(`--prefill-chunk 2048`), ABBA no par Q8K. **Zero ring resets em 12/12**;
hashes líder=worker em todos; contadores provam o caminho de cada braço
(Q8K presente no braço Q8K, ausente no FP32; CM presente no braço CM,
ausente no ref).

| Braço (mesmo prompt 1016 tok, `--raw`, seed 42) | F1024 ctx2048 | F4096 c2048 |
|---|---:|---:|
| Par TP Q8K, atenção tiled (ref) | 54,26 / 54,23 | 36,50 |
| Par TP Q8K, atenção coopmat | **66,28 / 66,06** | **37,70** |
| Par TP FP32, atenção tiled | 39,59 | — |
| Par TP FP32, atenção coopmat | 45,54 | — |
| Single Q8K, atenção tiled | 34,99 | — |
| Single Q8K, atenção coopmat | 44,19 | — |
| Single FP32, atenção tiled | 27,49 | — |
| Single FP32, atenção coopmat | 32,87 | — |

Leituras diretas (com o harness corrigido, ao contrário da série
`tp-mesa-*`):

- **A atenção coopmat compensa no par com o contrato correto**: F1024
  +22,0% (54,25 → 66,17 t/s, ABBA com dispersão ~0,2%) e F4096 c2048
  +3,3% (36,50 → 37,70). O “ganho zero no par” anterior era o artefato do
  harness: os dois braços rodavam CM e/ou FP32.
- **Q8_K também compensa no par**: com atenção tiled, 54,25 vs 39,59 t/s
  do FP32 (+37%).
- O par agora é a opção mais rápida em todas as configurações medidas:
  Q8K+CM par 66,17 vs single 44,19 (1,50×); ref 54,25 vs 34,99 (1,55×).
- **A03 quantificado**: no F4096 c2048 o braço coopmat rodou 43 CM + 21
  dense + 22 tiled de 86 chamadas de atenção — metade dos chunks usa o
  caminho ring/indexed e cai no fallback. É a explicação estrutural do
  ganho pequeno em long-context; o arm `tp-q8k-cm-ring` (A03 opt-in) mede
  o teto na fila `queue-post-audit-gates.queue`.

Artefatos: `status-ab-*.txt` (contrato por run), `tp-ab-*-leader.log` e
`tp-ab-*-worker.log`.

### Medições opt-in A03/A04 (fila `queue-post-audit-gates.queue`, 8/8 OK)

| Run | t/s | Contadores (por rank / single) |
|---|---:|---|
| `ab2-tp-q8k-cm-ring-f4096` (A03 ligado) | **53,49** | 86 coopmat, 0 fallback |
| `ab-tp-q8k-cm-f4096` (A03 desligado) | 37,70 | 43 coopmat + 43 dense/tiled |
| `ab2-single-q8k-cm-notail-f1024` (A04 off) | 44,21 | `q8_cm=0` |
| `ab2-single-q8k-cm-tail-f1024` (A04 on) | **52,40** | `q8_cm=301` |

- **A03**: o gather do raw ring no CM cobre os 43 chunks que caíam no
  fallback e leva o par F4096 c2048 de 37,70 para **53,49 t/s (+41,9%)**
  (vs 36,50 do ref tiled = +46,5%), zero ring resets, hashes iguais.
- **A04**: o split prefixo-CM + cauda cobre os 1016 tokens (antes só
  toktile) e leva o single-node de 44,21 para **52,40 t/s (+18,5%)**.

A qualificação de logits/trajetória das duas flags roda na fila
`queue-ring-tail-qual.queue` (`scripts/compare-logits.py`).

### Qualificação A03/A04 e decisão de promoção

| Flag | Frontier (argmax/top8/drift) | Trajetória 16 tok | Decisão |
|---|---|---|---|
| CM no par TP (F1024) | argmax =, top8 7/8, rms 0,59 | **16/16** (drift sel. 0,90) | **PROMOVIDO default ON** |
| A04 tail (1016 tok) | argmax =, top8 8/8, rms 0,44 | 12/16 (divergência em margem 0,23) | **PROMOVIDO default ON** |
| A03 ring (corpus 4 prompts) | top8 7-8/8, drift pré-div. 0,52-1,40 | 16/16, 16/16, 2/16 e 4/16 (1ª div. margens 0,26 e 0,18) | **PROMOVIDO default ON** |

- **CM TP promovido**: `DS4_VK_ATTN_PREFILL_CM_TP` agora default ON (kill
  switch `=0`). Qualificação: frontier argmax idêntico/top8 7/8 e
  trajetória **16/16** com drift máximo do token selecionado 0,896 (classe
  aceita do CM f16), zero ring resets. Validação pós-promoção:
  `post-tpcm-prod-f1024` **66,26 t/s** (43 coopmat + 43 Q8K por rank) vs
  `post-tpcm-prod-notp-f1024` 54,37 t/s (kill switch) = **+21,9%**.
- **A04 promovido**: `DS4_VK_Q8_COOPMAT_TAIL` default ON (kill switch
  `=0`). Validação pós-promoção: `post-a04-prod-f1024` 52,60 t/s
  (`q8_cm=301`) vs `post-a04-prod-notail-f1024` 44,32 t/s (`q8_cm=0`) =
  +18,7%; full parity 2315/0, q8tail 63/0, cmab 254/0. A trajetória
  divergiu em 4/16 passos, todos em tokens de margem baixa, com o mesmo
  contrato f16 já promovido; a alternativa f32 fica no kill switch.
- **A03 promovido** (`DS4_VK_ATTN_PREFILL_CM_RING` default ON; kill
  switch `=0`) após o corpus de 4 prompts (tabela acima e §3): step0 top8
  7-8/8 em todos, divergências só em near-ties (margens 0,26 e 0,18),
  drift pré-divergência 0,52-1,40. Validação pós-promoção: par F4096
  c2048 **54,65 t/s** (86 coopmat/rank) vs 37,70 antes = **+45%**;
  single F4096 c1024 52,26; par F1024 66,20; full parity 2315/0.

### A12 — corpus do mecanismo e do ring timeout (resolvido)

Ver §3: o timeout era **tempo de GPU por submissão** (chunk de ring com
atenção dense ~29 s + resto ~30 s ≈ 59 s, no limite dos 60 s do
watchdog); com A03 a atenção do chunk cai para 2,6 s e o timeout
desaparece. Evidência: `state-a12` (trace/capture com A03) e
`state-a12b` (ringoff: `vk_attn_prefill_spv` 18×1,33 s, timeout
reproduzido, t/s 43,0 vs 54,7).

### Etapa 3 — instrumentação por rank (implementada)

- `DS4_TP_PROFILE=1`: linha por gate (rank/kind/layer/seq/rows/bytes/
  total_ms/ok) + resumo por rank no exit. Par F1024: **líder 86 gates /
  1,07 GB / 648,7 ms; worker 86 gates / 4.581,9 ms (max 190,3 ms na
  camada 28)** — a assimetria de chegada do worker domina o caminho
  crítico (não somar os dois ranks como wall). Split transporte em
  `DS4_QWEN_GATE_AUDIT=1` (header/round/sync por gate).
- `DS4_VK_ATTN_SHAPE_LOG=1`: kernel real + `n_q/pos0/first_kpos/n_kv/`
  `n_comp/topk/ring/window/ratio` por chamada de atenção.
- Per-stage GPU por chunk: `DS4_VK_TS=1`.
- Overhead: 66,17 t/s com perfil vs 66,26 sem (ruído).

### Defaults finais

| Flag | Default | Kill switch |
|---|---|---|
| Atenção CM single-node | ON | `DS4_VK_ATTN_PREFILL_CM=0` |
| Atenção CM no par TP | ON | `DS4_VK_ATTN_PREFILL_CM_TP=0` |
| Raw de ring no CM (A03) | ON | `DS4_VK_ATTN_PREFILL_CM_RING=0` |
| Cauda dense Q8 M%16 (A04) | ON | `DS4_VK_Q8_COOPMAT_TAIL=0` |
| Dense Q8 CM no par TP (Etapa 4.2) | ON | `DS4_VK_Q8_COOPMAT_TP=0` |

## 5. Etapa 4 restante — fechada em 2026-09-23/24

### 4.2 — dense Q8 CM no par TP: PROMOVIDO

O gate de 2026-09-22 existia por um ring reset atribuído ao addressing do
shard.  Re-testado: **não reproduz** — o crash daquela data era o free
imediato do scratch (já corrigido com retire).  Medições (F1024, 65/35):
66,17/66,19 → **73,32/73,00 t/s (+10,8%)**; com `--prefill-chunk 512`
54,44 → **63,02 (+15,8%)** e o `output_a` CM também rodou no par.  Zero
ring resets em 6 runs.  Qualificação: frontier argmax idêntico/**top8 8/8**
(rms 0,40) e trajetória 12/16 com 1ª divergência em **margem 0,04**
(near-tie da classe f16 já aceita).  Full parity 2315/0.

### 4.5 — balanceamento do split de experts: 60/40 é o ótimo

Perfil por rank (`DS4_TP_PROFILE=1`) mostrou o worker com 4,5 s de espera
de gate vs 0,65 s do líder (desequilíbrio de chegada).  Curva ABBA
(F1024, dense+atenção CM):

| Split líder/worker | t/s | espera do worker |
|---|---:|---:|
| 50/50 (default do CLI) | — | **OOM-kill (137)**: shard 44,48 GiB > TTM 42 GiB do worker |
| 55/45 | — | device lost no 1º gate |
| **60/40** | **75,86 / 75,97 (média 75,92)** | 3,48 s |
| 65/35 (usado nas campanhas) | 73,30 / 73,44 (73,37) | 4,51 s |
| 70/30 | 70,57 | 5,49 s |

Recomendação: **usar `--tp-expert-percent 60`** neste par (o default 0 =
50/50 não cabe no worker de 46 GB).  O perfil confirma o mecanismo: dar
mais experts ao worker reduz a espera dele.

### A13 — cap de continuação negociado no hello

`DS4_TP_PROTOCOL_VERSION` 11 → 12; o hello carrega
`continuation_cap` (líder e worker) e aborta com mensagem clara se
divergir, antes de qualquer prefill.  Teste dirigido
(`cap-mismatch-test.sh`): líder com 1024 e worker com 2048 →
`tp hello: continuation cap mismatch (peer 2048 vs 1024)` e rc≠0.
O guard do cap é `g->tp_world == 2` no grafo compartilhado, então vale
para qualquer backend com TP (Vulkan/Metal/CUDA), não é `#ifdef` Vulkan.

### 4.4 — memória/liveness: medido e adiado

Conjunto vivo no B=1024: `g_moe_q8k_down_slots` 96 MiB + `midq` ~14 MiB +
`xq` ~4,8 MiB + buffers gate/up de diagnóstico 2×48 MiB.  A economia
potencial (≈96 MiB, 0,1% do envelope) não muda o pico (81,8 GiB vs teto
88 GiB) nem viabiliza chunk maior; o código de liveness já foi promovido
na campanha B (stores condicionais).  Redução fica registrada como
melhoria sem efeito prático no envelope atual.


## 5. F8192 no desktop e o TTM (2026-09-23 noite)

Fila `queue-z-f8192-desktop.queue` (state-z4) e `queue-z-f8192-c1024.queue`
(state-z5), Xorg vivo, guard 85 GiB/3300 MiB:

| Config | r1 | r2 | pico GTT | mem_avail min | ring resets | Xorg |
|---|---:|---:|---:|---:|---:|---|
| F8192 c2048 | 50,25 | 36,23 | 81,78 GiB | 5,7-5,9 GiB | 1 por run | vivo |
| F8192 c1024 | **49,34** | **49,35** | 80,8 GiB | 6,9-7,0 GiB | **0** | vivo |

- O F8192 c2048 **não precisa de headless** (o X sobreviveu nas duas
  execuções): o pico (81,78 GiB) é o mesmo do F4096 c2048 e fica abaixo
  do teto de 88 GiB. O c1024 é estável e praticamente empatado em t/s
  (49,3 vs 50,25/36,23), com 0 reset.
- **Sobre o TTM (88 → 92 GiB)**: `ttm.pages_limit=23068672` = 88 GiB e
  `MemTotal` = 91,94 GiB (24101069 páginas); 92 GiB = 24117248 páginas,
  ou seja **acima do MemTotal** (66 MiB a mais). O limite do TTM não é o
  gargalo: o pico medido é 81,8 GiB < 88 GiB, e o Xorg morre por
  *MemAvailable* baixo (limiar ~4,5 GiB), não por TTM cheio — subir o
  teto só permitiria o processo de GPU comer o pouco que sobra para o SO.
- **O ring reset do F8192 c2048 é watchdog de tempo de GPU por
  submissão** (`amdgpu.lockup_timeout=60000` ms), como demonstrado na
  A12: o chunk de 2048 tokens com n_kv grande encosta nos 60 s. A
  mitigação sem reboot é `--prefill-chunk 1024` (0 resets, 49,3 t/s); a
  definitiva é subir o `amdgpu.lockup_timeout` para 120000 no
  `/etc/default/limine` (exige reboot). O TTM não muda isso.


## 4. Aberto / próximo

- **A03 e A04 promovidos** (defaults ON; kill switches
  `DS4_VK_ATTN_PREFILL_CM_RING=0` / `DS4_VK_Q8_COOPMAT_TAIL=0`);
  validação em `state-ring-corpus`, `state-ring-promo`, `state-post-a04`.
- **A12 resolvido**: mecanismo demonstrado (tempo de GPU por submissão vs
  watchdog de 60 s), evidência em `state-a12`/`state-a12b`; o
  `scripts/vk-ring-reset-capture.sh` fica como instrumento para novas
  reproduções.
- **Etapa 3 implementada**: `DS4_TP_PROFILE=1` (gate por rank) +
  `DS4_VK_ATTN_SHAPE_LOG=1` (shape/kernel) + `DS4_VK_TS=1` (GPU por
  chunk). O perfil real mostrou o worker com 4,58 s de espera de gate vs
  0,65 s do líder; o próximo passo é usar isso para balancear o split.
- A11 residual: o M17 usa thresholds fixos; recalibrar se o comp cache
  f16 voltar a ser default.
- **F8192 c2048 no desktop**: fila `queue-z-f8192-desktop.queue`
  (state-z4), guard 85 GiB/3300 MiB com o X vivo; resultado em §5.
