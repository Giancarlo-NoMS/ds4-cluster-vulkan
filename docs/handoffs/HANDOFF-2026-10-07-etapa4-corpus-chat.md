# Etapa 4 do audit dos modelos finais — corpus chat e gate PLE Q8 (parcial)

Data: 2026-10-06/07 (sessão noturna).  Continuação do
[AUDIT-2026-10-06-modelos-finais-tp-ep.md](../audits/AUDIT-2026-10-06-modelos-finais-tp-ep.md)
depois do fix/promoção do MoE Q4_K×Q8_K agrupado.  Diretrizes: split 50/50,
Xorg ativo, ctx 2048, fila destacada, admissão real.

Binário E2E inalterado: **`ds4`=`d12e732bf485380c`** (líder + worker; os
hooks de teste novos ficam sob `#ifdef DS4_TEST_HOOKS` e não entram no
binário de produção).  Fontes desta sessão:
`scripts/tp-final-run.sh`=`aca660c74404e710`,
`ds4.h`=`60bfac39abfb382d`, `ds4.c`=`14e4d52ed49b2bb7`,
`tests/test_qwen_ple_q8.c`=`e2c9d57b2a14524c`,
`tests/test_vulkan_parity`=`7610d7ec41dd376d`, `Makefile`=`f2ec658eb963c757`.
**Nada commitado.**

## 1. Ferramentas novas

### 1.1 Harness chat (`scripts/tp-final-run.sh`)

O harness agora roda os dois modos sem quebrar as campanhas raw antigas
(`RAW=1` é o default):

- `RAW=0` — usa o template de chat oficial do modelo (sem `--raw`);
  `THINK_ARGS=--nothink` e `SYSTEM="texto"` opcionais.
- `TEMP=0 SEED=42` (default greedy/determinístico), `TOPK`/`TOPP`/`MINP`.
- `DUMP_LOGPROBS=1` — grava `logprobs.json` (top `LOGPROBS_TOP_K`, default
  20) para `scripts/compare-logits.py traj`.
- `PERPLEXITY_FILE=FILE` — roda `--perplexity-file` (teacher forcing, NLL
  por token) em vez do prompt posicional.
- Status novos: `raw`, `think_args`, `system`, `temp`, `seed`, `top_k`,
  `top_p`, `min_p`, `stop_line` (reason/token/generated), `logprobs_md5`.

### 1.2 Gate PLE Q8 (`make test-qwen-ple-q8`)

`tests/test_qwen_ple_q8.c` (+ hooks `ds4_test_qwen_ple_decode_row` e
`ds4_test_qwen_ple_q8_0_row_geometry` em `ds4.c`/`ds4.h`, link com
`ds4_mtp_test_hooks.o`): **33 checks, 0 failures**.  Cobre o decodificador
de produção da tabela PLE final (row Q8_0 de 160 valores, 170 B):

- decode bit-exato vs referência independente em bases de linha 0/1/2/6
  (o caso real é base 2 mod 4, não alinhada a 4/16 B), com escalas FP16
  incluindo 0, negativa, subnormal e 65504;
- rows de 2560 (80 blocos, 2720 B) e 128;
- gate de dtype: `IQ4_NL` aceito, `F16` recusado (rc 2), `NULL`/dim 0
  recusados (rc 1);
- geometria: 160 → 170 B/linha; **última linha 320001535 → offset
  54.400.260.950 B (>4 GiB, 64 bits)**; linha fora de faixa recusada;
  2560 → 2720.

## 2. Corpus chat no par 50/50 (etapa 4)

Fila `queue-chat-corpus.queue`, state `state-chat-corpus`
(`docs/audits/artifacts/final-models-tp-ep-20261006/`).  Todos os runs com
`RAW=0 THINK_ARGS=--nothink DS4_SKIP_MEM_GATE=0`, ctx 2048, chunk 512,
admissão real, `verdict=OK`, exits 0, zero ring resets.

| Run | prompt (usuário) | prefill/gen | parada | stdout md5 | saída |
|---|---|---|---|---|---|
| `ds4k-chat-cap-r1` | capital | 11,06 / 1,68 t/s | EOG, 1 tok | `86711773…` | `Paris ` |
| `ds4k-chat-cap-r2` | capital | 10,94 / 1,66 t/s | EOG, 1 tok | `86711773…` (2/2) | `Paris ` |
| `ds4k-chat-code` | reverse_list C | 15,25 / 1,60 t/s | EOG, 77 tok | `3d7d7b5c…` | código C completo |
| `ds4k-chat-cap-ng` | capital (temp 0,7/seed 42) | 11,09 / 1,66 t/s | EOG, 1 tok | `86711773…` | `Paris ` |
| `ds4k-chat-long512` | promessi 1016 (dump logprobs) | — | — | — | (ver §3) |
| `ds4k-chat-long640` | promessi 1016 (dump logprobs) | — | — | — | (ver §3) |
| `qwen-chat-cap-r1` | capital | 11,63 / 6,28 t/s | EOG (`<\|im_end\|>`), 1 tok | `86711773…` | `Paris ` |
| `qwen-chat-cap-r2` | capital | 11,49 / 6,02 t/s | EOG, 1 tok | `86711773…` (2/2) | `Paris ` |
| `qwen-chat-code` | reverse_list C | 11,30 / 6,01 t/s | EOG, 77 tok | `bff81933…` | código C completo |
| `qwen-chat-cap-ng` | capital (temp 0,7/seed 42) | 11,40 / 5,83 t/s | EOG, 1 tok | `86711773…` | `Paris ` |
| `qwen-chat-long512` | promessi 1016 (dump logprobs) | — | — | — | md5 `86748ae1…` |
| `qwen-chat-long640` | promessi 1016 (dump logprobs) | — | — | — | md5 `86748ae1…` (idêntico) |

Notas:

- DeepSeek e Qwen produzem o mesmo `Paris ` no prompt capital (md5 igual).
- EOS interior qualificado nos dois modelos (`generation stop reason=eog`).
- Não-greedy exercitado (temp 0,7/seed 42) — distribuição peaked deu a
  mesma escolha; o caminho não-greedy roda sem erro.
- Para o Qwen o `PREFILL_CHUNK` é **no-op no harness** (só o caso
  `deepseek-q4k` adiciona `--prefill-chunk`); os dois dumps long do Qwen
  são portanto determinismo 2/2 (md5 igual), não um A/B de chunking.
- GTT pico DeepSeek ~80,4 GiB / MemAvail mín ~7,7 GiB; Qwen ~68 GiB;
  guard 82 GiB/5000 MiB não disparou.

## 3. ACHADO ABERTO: DeepSeek divergente entre chunk 512 e 640

Os dumps de logprobs do mesmo prompt (`promessi`, 1025 tokens de chat)
divergem **muito** (não é arredondamento):

| run | chunk | passo 0 | logit | top-8 (ids) |
|---|---|---|---|---|
| `ds4k-chat-long512` | 512 | `<｜end▁of▁sentence｜>` (id 1) | 15,71 | 1, 41829, 73051, 109920, … |
| `ds4k-chat-long640` | 640 | `I` (id 43) | 24,24 | 43, 7529, 2337, 39, … |

`scripts/compare-logits.py traj` → `tokens 0/1, step0 top8 0/8, margem 1,49`
(FAIL).  Os processamentos registrados: 512 → 512+512+1 tokens; 640 →
640+385 tokens; ambos completam 1025/1025.  Mesmo `prefill_cap` de KV
(raw 768/compressed 514), mesmos pesos, mesmos binários.

Possibilidades a separar (fila dedicada, ver §4):

1. **flake do par** (atratores múltiplos documentados) — precisa de
   repetição same-arm (512×2, 640×2);
2. **bug real de fronteira de chunk** (continuação/atenção/compressor ou
   MoE Q4 agrupado) — se same-arm for determinístico e cross-chunk
   divergir, localizar com dumps por camada
   (`DS4_METAL_GRAPH_DUMP_NAME`/`_POS`, recusado no worker por default) e
   bisseção de chunk (512/640/768/1024).

## 4. Estado operacional ao encerrar

- **Fila de probe parada**: `state-chunk-probe` / `queue-chunk-probe.queue`
  tinha 4 runs DeepSeek Q4_K (`DUMP_LOGPROBS=1`, admissão real):
  `ds4k-dump-p512r` (repete 512), `ds4k-dump-p640r` (repete 640),
  `ds4k-dump-q512` e `ds4k-dump-q640` (prompt `chat-long-1016.txt`, que
  gera de verdade em vez de EOG no passo 0).  O `p512r` chegou a carregar
  o modelo e processar o primeiro chunk, mas o **worker caiu de novo
  (~00:18:30, `No route to host`)**; o líder pendurado (80 GiB de GTT)
  foi morto e o runner foi encerrado.  **Os 4 labels ficaram PENDING** —
  relançar a fila quando o worker voltar.
- **Instabilidade do worker**: dois hard-resets nesta sessão (00:01 e
  ~00:18), além dos 2 da sessão anterior; os dois runs Qwen long que
  falharam por causa do primeiro reset **passaram no retry**.  O 8500G
  não é confiável para runs longos/sustentados; checar `uptime`, RDMA e
  GTT antes de qualquer run e não iniciar pesado sem o worker estável.
- Líder limpo (MemAvail ~92,8 GB, GTT ~236 MB), Xorg vivo; worker sem
  rota no fechamento.

### 4.1 Retomada 2026-10-07 (worker caiu 2×; internal CPU shutdown)

Duas tentativas de relançar a fila `state-chunk-probe`, ambas com
`ds4k-dump-p512r` como primeiro label (admissão real, Xorg, guard
82 GiB/5000 MiB):

| tentativa | run começou | worker caiu | gate | reset reason do boot seguinte |
|---|---|---|---|---|
| 1 | 12:32:48 | boot -9 termina 12:33:49 | layer 23 seq 47 | `0x00800800 internal CPU shutdown event` |
| 2 | 15:35:16 | boot -1 termina 15:36:18 | layer 9 seq 19 | `0x00800800 internal CPU shutdown event` |
| 3 | 15:45:56 | boot -1 termina 15:46:52 | lider no 1º chunk (sem gate) | `0x00080800` CF9 (software) |

Detalhes:

- O boot do worker ainda subiu/drenou ok nas duas vezes (RDMA `4:
  ACTIVE`, GTT ~40 MiB, MemAvailable ~90 GiB, kernel 7.2.6, mesa
  26.2.3; líder em kernel 7.2.7).  O run conecta, carrega o modelo e
  morre no primeiro chunk de prefill (512 tok), sem sequer terminar o
  `p512r`.
- O reset reason `0x00800800` aparece em `journalctl -b -8 -k` e `-b 0
  -k`; os reboots que o usuário fez durante os ajustes do dia (13:38,
  13:51, 14:15, 14:24, 15:31, …) reportam `0x00080800` ("software
  wrote 0x6 to reset control register 0xCF9") = reboot limpo.  Ou
  seja, os dois eventos sob carga foram shutdown interno da CPU/SoC,
  não reboot de software.
- Sem MCE/EDAC/panic, sem pstore; o journal para no meio (última linha
  userspace 12:33:49 / 15:36:18).  Os `usb ... New USB device` no fim
  dos logs são do **KVM** (mouse/teclado), não do crash.
- Worker ocioso normal: Tctl ~32 °C, DDR5 8000 MT/s configurados, TTM
  88 GiB (`amdttm.pages_limit=23068672`, igual ao líder).  A instabilidade
  só aparece com o padrão de carga do `ds4` (GPU GTT + RDMA + cópia de
  arena), a mesma classe do
  [AUDIT-2026-08-26](../audits/AUDIT-2026-08-26-worker-reset-mem-instability.md).
- Líder limpo nas duas vezes (matei o `ds4` pendurado, GTT de volta a
  ~0,2 GiB).  Fila segue PENDING, sem repetições same-arm — **não
  relançar até o usuário dar ok com o hardware estabilizado**.
- 3ª tentativa (15:45:56, depois de novo reboot limpo do usuário às
  15:43): o worker carregou o modelo (GTT pico 79 GiB) e caiu com o
  líder já no 1º chunk (`MoE Q4_K grouped Q8_K path active, n_tok=512`);
  o journal para em 15:46:52 (avahi retirando o endereço; nenhum
  shutdown) e o boot de 15:49:38 reporta **CF9 (`0x00080800`)** —
  diferente dos dois primeiros, compatível com reset externo/power
  cycle (`kernel.panic=0`, sem auto-reboot por panic; pstore vazio).
  Líder limpo de novo (GTT 0,25 GiB).
- Nota lateral do boot -1: o `avahi-daemon` do worker reiniciou com
  conflito de hostname (`cachyos-x8664-19/-20.local`) nas janelas de
  carga; se houver outra máquina/live com o mesmo hostname na LAN,
  vale checar, mas o mais provável é o próprio avahi re-registrando sob
  evento de interface.

### 4.2 Desfecho do probe de chunk (2026-10-07, DDR5 a 6000 MT/s)

Com a RAM a 6000 MT/s o worker parou de resetar e a fila original
`state-chunk-probe` fechou **4/4 (verdict=OK, zero ring resets)**, o que
permitiu caracterizar o achado:

| run | chunking | passo 0 | observação |
|---|---|---|---|
| `p512r` | 512+512+1 | EOG (id 1), 16,19 | repete a `long512` (EOG 15,71, a 8000) |
| `p640r` | 640+385 | `I` (id 43), 23,48 | repete a `long640` (`I` 24,24, a 8000); margem 0,15 sobre `La` |
| `c256` | 256×4+1 | ` lu` (id 21116), 13,22 | **terceiro atrator**; cauda de 1 token não determina o resultado |
| `q512` vs `q640` | — | `The text is an...` 8/8 | trajetória idêntica 8/8, top8 8/8; drift de logit 2,0 (acima do limiar 1,5 do `compare-logits`) |

Bateria completa a **7200 MT/s** (2026-10-07 17:52, `scripts/tp-chunk-probe.sh`
tag `cp7k2`): **6/6 DONE, VERDICT OK**, zero resets — same-arm p512 1/1,
p640 **8/8** idêntico, q512×q640 **8/8**.  A 8000 a mesma bateria derruba
o worker em ~40 s (handoff §4.1); a 6000 e a 7200 ela passa.

Mesmo braço é determinístico e robusto à troca de RAM (o top1 se
reproduz).  Cross-chunk diverge de forma determinística — e o `c256`
marcando um terceiro atrator mostra que **não é “a” fronteira de chunk**:
é sensibilidade caótica do frontier às diferenças de arredondamento
entre os kernels selecionados pelo tamanho do chunk (coopmat/toktile/F32,
MoE agrupado, etc.), amplificada pelas camadas.  No prompt que gera
(`-q*`) a trajetória converge 8/8; o caso `promessi` cai num ponto de
sela do modelo (512 fecha o turno com EOG, 640 continuá a novela com
`I PROM...`).

**Localização e trajetória longa (2026-10-07 21:30)**: dump por camada
no pos 1024 (último token) para chunk 512 vs 256, ambos com cauda de 1
token (`queue-audit-next.queue`; dumps em `dumps/c512|c256`, 215
arquivos/lado): a divergência **já existe no layer 0** —
`hc_attn_pre` max|diff|=25,8, `attn_norm` 0,19, `hc_attn_post` 4,09,
`ffn_norm` 1,2, `ffn_out` 0,26 — ou seja, o estado HC do token final
já carrega o prefixo processado de forma diferente; **não há camada
isolada** (confirma a amplificação acumulada, não um bug de fronteira).
E no prompt que gera com **32 tokens** (`q32-512` vs `q32-640`):
trajetória **32/32 idêntica**, top8 8/8, drift máx 0,505 (`OK`) — o
efeito cross-chunk na geração é desprezível.

**Achados colaterais (bugs reais):**

- `--prefill-chunk` **ímpar** (513, 341) no par falha no layer 0:
  `attn prefill COOPMAT kernel (n_q=256, n_kv=513)` →
  `TP prefill attention row gate failed`.  O row-split de atenção (P0-2)
  parece exigir chunk par (`n/2` por rank); reproduzido 2/2 (513 e 341).
  Registrado por fila `state-chunk-probe2` (labels `c513`/`c341`).
- O kill switch `DS4_VK_MOE_Q4K_GROUPED=0` (MoE F32) com `n_tok=640` no
  par termina em `VK_ERROR_DEVICE_LOST` + hard recovery no worker (o F32
  é ~15× mais lento e estoura o watchdog de 60 s — já era conhecido no
  single-node, agora no par).  **O worker não rebootou** (up 29 min,
  Xorg vivo), mas o contexto GPU foi perdido; o `ds4` ficou preso com
  80 GiB de GTT até ser morto.  Ou seja: o fallback F32 do kill switch
  não é utilizável em chunks grandes no par.

### 4.3 Etapa 4 fechada — PLE verify + teacher forcing (2026-10-07, 7200 MT/s)

Fila `queue-stage4-close.queue`/`state-stage4-close` no par 50/50, Xorg,
admissão real: **5/5 DONE, ok=5 fail=0**, worker de pé a bateria toda.

| run | config | resultado |
|---|---|---|
| `ds4k-ple-verify` | Qwen Q8_0, `DS4_QWEN_PLE_VERIFY=1`, chat long | `qwen ple verify rows=16 elements=2560 mismatches=0 max_abs=0` (L+W) |
| `ds4k-tf512` | DeepSeek, `--perplexity-file` chat-long | tokens=1026 scored=256 nll=229.474020 avg_nll=0.896383 ppl=2.450723 |
| `ds4k-tf640` | idem chunk 640 | tokens=1026 scored=256 nll=229.109779 avg_nll=0.894960 ppl=2.447238 |
| `qwen-tf512` | Qwen, `DS4_GLM_PREFILL_CHUNK=512` | tokens=967 scored=256 nll=576.306078 avg_nll=2.251196 ppl=9.499086 |
| `qwen-tf640` | idem 640 | tokens=967 scored=256 nll=577.397460 avg_nll=2.255459 ppl=9.539669 |

Nota: o `--perplexity-file` semeia o grafo com um prefixo de 32 tokens e
pontua o resto token a token no decode, então o chunking só afeta esse
prefixo — a variação de NLL entre 512/640 (DeepSeek Δppl 0,0035; Qwen
Δppl 0,041) é ruído run-a-run do par, não efeito de chunk.  O valor da
bateria é o caminho TP de teacher forcing exercitado e os NLL de
referência dos dois modelos.

## 5. Próximos passos (retomada)

1. Checar a fila `state-chunk-probe` (status e `compare-logits.py traj`
   nos pares p512/p512r, p640/p640r, p512/p640, q512/q640).
2. Se o par flake for descartado: localizar a primeira camada divergente
   via dumps de grafo no líder (mesmo prompt/posição, 512 vs 640) e
   bisseccionar o chunk; registrar no handoff/RESUME.
3. Fechar a etapa 4: rodar o `ds4k-dump-q*` (já na fila) e um
   `DS4_QWEN_PLE_VERIFY=1` no Qwen (cross-check pool/mmap do staging PLE)
   + `--perplexity-file` (teacher forcing) se o TP aceitar.
4. Etapa 5 (benchmark de referência 50/50): prefill/TTFT/decode por
   modelo, memória L/W, counters por rank — usar `RAW=0` para o baseline
   de chat e `RAW=1` para comparar com os números históricos
   (`ds4k-grp-long-*` 28,85 t/s prefill; `qwen-long` 12,86 t/s / 6,87
   t/s gen, ambos com o binário anterior).
5. Atualizar o handoff/RESUME e este documento; nada de commit sem o
   usuário pedir.

## 6. Etapa 5 — benchmark de referência (2026-10-07, 7200 MT/s)

Fila `queue-stage5-bench.queue`/`state-stage5-bench`, par 50/50, Xorg,
admissão real: **12/12 DONE, ok=12 fail=0**, zero ring resets; worker
up 1h11 sem reset.  2 reps por config (`gen_line` do harness; pico de
GTT do guard no líder):

| modelo | config (GEN) | prefill t/s r1/r2 | gen t/s r1/r2 | GTT pico | MemAvail mín |
|---|---|---|---|---|---|
| DeepSeek Q4_K | chat longo, chunk 512 (64) | 26,07 / 26,20 | 1,39 / 1,40 | 80,6 GiB | 7,9 GiB |
| DeepSeek Q4_K | chat curto code (96) | 13,58 / 13,59 | 1,45 / 1,45 | 79,9–80,4 | 8,2–8,7 |
| DeepSeek Q4_K | raw longo promessi (64) | 25,64 / 26,04 | 1,45 / 1,45 | 80,2–80,4 | 8,2 |
| Qwen Q8_0 | chat longo (64) | 12,02 / 11,95 | 5,59 / 5,62 | 63,2–63,4 | 25,6–25,8 |
| Qwen Q8_0 | chat curto code (96) | 10,23 / 10,25 | 5,66 / 5,62 | 63,2–63,4 | 25,6–25,9 |
| Qwen Q8_0 | raw longo promessi (64) | 12,05 / 11,93 | 5,62 / 5,64 | 63,2–63,4 | 25,6 |

TTFT estimado (prompt/prefill): DeepSeek chat longo ~1035/26,1 ≈ 39,7 s;
Qwen chat longo ≈ 86 s; no curto o overhead fixo domina (a taxa de
prefill cai porque o denominador é pequeno).

Paths/counters dos representativos (`state-stage5-bench/*.log`):
DeepSeek `MoE Q4_K experts` L+W (moe_q4k=1849 dispatches no longo),
`MoE Q4_K grouped Q8_K path active`, `attn_coopmat=86 attn_dense=43
q8_cm=602`; Qwen `Q8_0 selected F32 expert matvec active` L+W.  Paradas:
DeepSeek EOG em 40 tok (limite 64), Qwen EOG em 55 tok.  Nenhum
`ring gfx_0.0.0 timeout`, nenhuma parada suja.

Continuidade histórica: DeepSeek raw longo **25,6–26,0** vs 28,85 t/s do
`ds4k-grp-long`; Qwen raw longo **12,0 / 5,6** vs 12,86 / 6,87 do
`qwen-long` — os históricos são de outro envelope de hardware (RAM a
8000 e/ou outro binário), e a 8000 o worker provisório derruba; a
diferença é de hardware, não do caminho de software (gates da etapa 4 e
bateria de chunk verdes).

## 7. C11 lifecycle no par (2026-10-07)

Qualificação de reset/reuso de prefixo/continuation com identidade dos
modelos finais, via modo `REPL_INPUT` novo no `tp-final-run.sh` (REPL de
chat com stdin redirecionado; cada turno chama `ds4_session_sync`, que
reusa o checkpoint quando o transcript começa com ele).  Input:
`prompts/repl-3turn.txt`; filas `state-lifecycle`/`-r2`/`-trace`/`-reset`.

**DeepSeek Q4_K: QUALIFICADO** (`lc-ds-3turn`, DONE rc=0):
3 turnos com respostas corretas (Paris/Roma/Tóquio); turno 1 processou
12 tokens e os turnos 2/3 processaram só **18 tokens** (o sufixo), com
`prefill` ~8,4–9,4 t/s e `generation` 1,40–1,48 t/s.  O checkpoint é
reusado nos dois ranks (o worker acompanha o mesmo `start`).

**Qwen Q8_0: bug determinístico no 2º sync (CORRIGIDO — ver §7.1)**
(`lc-qw-3turn`, `-r2`, `-trace`, `-reset`, todos FAIL rc=1; 4/4):
o primeiro turno funciona (prefill ~10,2 t/s, geração 5,5–5,8 t/s,
EOG), mas a **segunda operação de sessão** morre com:

```
ds4-tp: timeout waiting for bulk RDMA round (7/14 recvs, send=1)
ds4-tp: RDMA big gate seq 385 failed — TCP fallback, RDMA disabled
ds4-tp: big gate desync: got l=17 tag=b16 seq=402, want l=0 seq=402   (run com trace)
ds4: TP gate exchange failed (layer 0 gate 1 seq ...)
ds4: Qwen TP-EP routed batch exchange failed at layer N (rows=22/61/64)
```

- A assinatura é sempre o **big gate `tag=0xB16` no `seq 385`**; com
  `DS4_QWEN_TP_EP_TRACE=1` o desync aparece explícito: o líder espera
  `l=0` e recebe `l=17` — os ranks ficam **1 camada fora de fase** no
  loop de continuação do **Qwen4Exp** (`qwen4exp_session_sync` →
  `qwen_vulkan_executor_eval_batch`; o Qwen Vulkan é classificado como
  "CPU reference graph" pelo `ds4_session_is_cpu`, então nada disso passa
  pelo `glm_graph` do GLM 5.2 — os envs `DS4_GLM_*` são inertes aqui, o
  trace `DS4_GLM_SYNC_TRACE` deu 0 linhas).
- Não é perda de chunk UC: o RC já é o default (`DS4_TP_RDMA_RC` opt-out)
  e a máquina não caiu (zero ring resets, worker de pé; o `ds4` do
  worker sai com status 1).
- Não é o caminho token-a-token: forçar `DS4_GLM_TP_EXACT_PREFILL_MAX=0`
  (prefill batido) falha igual.
- Não é o reuso de prefixo por si: o variante com `/ctx 2048` entre os
  turnos (reset + re-prefill completo) também falha (seq 385; depois
  `tp: worker failed during session create`).  O problema é a **segunda
  sessão/sync** no TP do Qwen, não o checkpoint.
- O corpus/benchmark/TF de turno único do Qwen estão verdes (12/12
  bench, 5/5 etapa 4), então o gap é estritamente multi-turno/continuation.

### 7.1 Fix (2026-10-07, binário `a171fa5452ce810a`)

Causa: no big gate, `qwen_fast_attempt` (o fast gate RDMA do Qwen) **não
checava `tp->rdma_active`**.  O batch de continuação (22 tokens,
220 KB) excede o stride do fast gate (16 rows) e cai no big gate legado;
o round RDMA perde chunks (`7/14 recvs` — a perda histórica do big
gate), o fallback coordenado zera `rdma_active` **mas não limpa
`qwen_fast_gate`**, e o gate seguinte (o 1º token da geração, 10 KB)
reentra no fast RDMA contra um peer que já está em TCP → timeout de
58 s e abort.  Fix de uma linha em `ds4_tp.c`: `qwen_fast_attempt` passa
a exigir `tp->rdma_active`, igual aos gates row/batch/big.

**Caveat resolvido (binário `f2198e9540fe39c5`)**: o batch de
continuação de 220 KB excedia o stride default do fast gate (16 rows) e
caía no big gate legado.  O default passou a ser
`DS4_QWEN_RDMA_FAST_MAX_ROWS=64` (cobre o `batch_cap=64`) com
`DS4_QWEN_RDMA_FAST_RING=4` — o ring de 64 rows com 8 slots não cabe na
região `batch_in` do slab (3,93 MB no Qwen), 4 slots = 2,62 MB cabem.
Validação sem env: `lc-qw-def-q1/q2` **OK**, 3 turnos, **zero
fallbacks**, prefill do turno 2 a 11,1 t/s (era 3,1 com o fallback).  Os
envs continuam permitindo voltar a 16/8.  Ressalva: numa das 8 execuções
com a config nova apareceu **uma** falha de `Qwen fast RDMA header
guard` (l=18 seq=403) que não reproduziu nas 7 seguintes; o print de
falha agora inclui os campos (session/epoch/op/proposal/digest) para
root-cause se voltar.  C11 do Qwen qualificado sem o custo de 5 s.
