# PROMPT — Qwen MTP Fase 7a (transporte da transação EP), 2026-09-18

Você está retomando a implementação do MTP do Qwen3.8-Flash-Next no worktree
`/home/terminator/ds4`.  As Fases 0/1, 2A, 2B, 2C, 3, 4, 5, 6a e 6b já foram
entregues e validadas; a próxima é a **Fase 7a — EP transaction transport**.
O worktree (não o HEAD) é a referência: há meses de mudanças não commitadas
por design.

## 1. Leia primeiro (obrigatório, completos)

1. `plan_mtp.md` — plano autoritativo. Foco: **§7 inteiro** (7.1 placement,
   7.2 wire contract READY/VERIFY_RESULT/COMMIT_ACK, 7.3 modelo quantitativo
   e evidência exigida) e a tabela de fases **§11** (a próxima é
   **7a. EP transaction transport**; 7b é EP full graph).  Veja também §6
   (tier de verify/dispatch) e §12 (critérios de promoção).
2. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-phase6b-qualify.md` — Fase 6b
   recém-entregue (qualificação single-node, tier band opt-in, medições).
3. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-phase6a-verify.md` — executor
   VERIFY, captura all-row, bancos B_c, commit diferido.
4. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-phase5-k-oracle.md` — K=2/3/4
   serial oracle e sweep (o oráculo de exatidão single-node).
5. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-phase4-lifecycle.md` — payload,
   lifecycle, callbacks de stop/guard.
6. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-phase3-tx.md` — transação,
   bancos de device, reparo §5.1.
7. `docs/handoffs/BASELINE-2026-09-17-pre-mtp.md` — baseline congelado
   (prompts, goldens, TTFT/throughput, memória, stop reasons).

## 2. Estado atual (tudo validado na máquina)

**Fase 6b concluída.** O tier single-node "tudo por linha" da 6a continua
sendo o default exato.  Foi adicionado um **tier band opt-in**
(`qwen_vulkan_executor_eval_verify_band`) com política por primitiva
(`qwen_verify_batch_policy`), selecionado por
`DS4_QWEN_MTP_VERIFY_BATCHED=band,hc,moe,ple,conv,all` ou pelo override de
teste (`ds4_test_session_mtp_verify_policy`).  Resultados da qualificação
diferencial (M=5, bloco `[271,82,83,77,77]`, prefixo congelado):

- `hc` (HC attn/FFN/output mix + combine): **bit-exato** (R/logits/bancos
  `max_abs=0`).  Causa raiz do desvio antigo: o inject M=1 usa o kernel wide
  256-lane (10240→4) e o batch usava o F32 genérico; o band tier roda o
  inject per-row M=1 (`exact_m1_inject`), prefill default inalterado.
- `ple` (PLE prepare/device): **bit-exato**; históricos de prefixo
  reconstruídos de B_0 + linhas normalizadas cruas.
- `moe` (routed+shared): divergente (R_max 0.493, logits 1.109, rotas
  diferem em 240 layer/row) → gated para o fallback per-row.
- `conv` (GDN frontend+conv): frontend batch é bit-exato, mas a recorrência
  com row-offset diverge (R_max 11.9) → gated para per-row.
- `qualified = 0x5` (hc|ple).  Sweep `phase6b-all` K=2/3/4 × A=0..K 12/12
  contra o oráculo serial.  Ganho medido: band vs row 1.02–1.04×, band vs
  serial (M evals) 1.05–1.06× (M=2..5).  **Break-even não atingido; tier
  batched fica OFF** (opt-in de teste apenas).
- Suíte completa exit 0; `DS4_QWEN_MTP_SERIAL_VERIFY=1` verde; MTP-OFF
  `max_abs=0`; loaders sparse/CPU/GPU verdes; `--mtp` público fail-closed.
  GTT máx ~51.5 GiB, zero GPUVM/DEVICE_LOST nos runs finais.

**Hashes do worktree (re-hasheie antes de confiar):**
`ds4.c 877fb45340795239a3a8e3ff0e991357fd2a7c5c309cb3e7ae24bd030eb1b92f`,
`ds4.h dd31e4d547a324d9f4592f7bf0aa303c3f6c9cb3f3dcfbe14274f72116c2ed8c`,
`ds4_qwen4exp.c dc417b883cdd5b4d3e1ebcccf05640bf1c12f9fe36b4e28ef1da1249da553a8c`,
`ds4_qwen4exp.h a195a665eb0f154455d9d82f7719a0d2fd1cccda46bca1cb21680b30570b7531`,
`Makefile ac3766d241a783dd03d3fcb54c7cf665a6e2333343b7d5e1f1f4a6d6ffe2f3dd`,
`tests/test_qwen_mtp_session.c 16045065f6bf09c343be5f5de53b0b2f1d93a7fba3f38266f650d2a71ba23d20`,
`tests/test_qwen4exp_state.c 24b43ac2490406acaacac6f9f00fedab7ee75cc5333ca9194f997c4a9d672984`,
`ds4_tp.c 04f7ce24f5b3dc549848c2f7f866f084df5c6833e1ef71b8be9b43d707023b84`,
`ds4_tp.h def4bbc1bebf626119135671e2e3da003408b0464f99227f9117f9838ff40294`,
`tests/test_tp_verify_protocol.c bee38bcd9a8ff9ee6d327b293b4ce4467f10cf1a224c085cc9cd1dfdc2bb3d75`,
`ds4 (binário) 44d5a51f2f1b06aa494fb20f4c4365af6a81b1e611161d3ce1f097fb1b9f974d`,
`HANDOFF-...-phase6b-qualify.md 56def76e75a49663b67d78c60167b096e33c93a01122c77fdfba483b67d8d83e`.

**Nota importante para o EP:** o oráculo do EP é a própria execução M=1 de
cada rank, não igualdade bit a bit com o single-node.  Se o verifier EP
precisar do tier band, só `hc`/`ple` são candidatos; `moe`/`conv` devem ser
re-medidos por rank.  A recorrência GDN permanece por linha.

## 3. Tarefa desta sessão: Fase 7a (§7.2 + §11)

Objetivo: implementar o **transporte da transação EP** (protocolo), com
testes de unidade sem modelo.  Escopo:

1. **Capability/hello versionado**: ABI de verify Qwen, identidade do target
   e opções de execução congeladas, M≤5 suportado, prefix-bank support,
   precisão de cache, shared/vocab split e limites FAST.  O worker anuncia
   suporte a target-verify **sem carregar o MTP**; o fingerprint do preditor
   é metadata de sessão do leader.  Rejeitar peers incompatíveis antes de
   qualquer trabalho de GPU.
2. **BEGIN_VERIFY**: session ID, cycle ID monotônico, posição commitada `n`,
   `M` real, lista completa `[b,d1..dK]`, output mode e execution policy ID.
   O worker valida `n` contra o comprimento commitado e reserva
   bancos/scratch, respondendo **READY** ou erro.  Nenhum lado inicia gates
   antes de ambos estarem prontos.
3. **Schedule layer-major 0..47** com **um gate FFN por layer** (§7.2 item 3):
   HC/QSA/GDN replicados → partial routed+shared para todas as M linhas →
   um gate → merge local+peer → HC combine.  Sem gates ATTN (dense TP OFF).
   Payload M≤5 ≤51.200 B, abaixo de FAST_MAX_ROWS=64 e 1 MiB: um fragmento
   por gate.
4. **VERIFY_RESULT**: após todos os gates e a head, o worker envia M pares
   `(global_argmax_id, F32_value)` em um frame para greedy (8M bytes +
   framing), com tag de cycle/row count.  O leader faz o merge com a regra de
   desempate existente; o worker então espera **no handler da transação**,
   não no loop comum de logits de uma linha.
5. **COMMIT_PREFIX**: `(cycle,n,M,c,stop/pending disposition)`; ambos
   restauram B_c se necessário, truncam cache/fronteiras visíveis, instalam
   a head da linha selecionada e commitam `c` token IDs.  O worker responde
   **COMMIT_ACK** após o restore de device e instalação de metadata.  Só
   então o leader publica output, libera bancos e começa outra operação.
   `c=M` mantém o estado vivo; `c=0` aborta.
6. **Reparo do preditor** é leader-only; nenhuma operação do worker.
7. **Testes** em `tests/test_tp_verify_protocol.c`: READY rejeitado,
   posição/cycle/M/ABI incompatíveis, commit duplicado/estale, `c` inválido,
   erro mid-gate, framing de result/logits, commits parciais consecutivos,
   monotonicidade das sequências de transporte, zero draft gates e 48 verify
   gates.  Exercitar TCP uma vez para correção de protocolo; RDMA fica para
   autoridade (7b/8).  Não usar modelo nesses testes de framing.
8. **Branch Qwen antes do fallback genérico** `ds4_session_is_cpu`; não
   alterar a interpretação dos frames legados DSpark/legacy
   (`DS4_TP_FRAME_VERIFY`, `VERIFY_STEP`, `VERIFY_COMMIT`).  Os frames
   existentes servem DSpark/legacy e **não** são suporte Qwen.
9. **STOP conditions (plan §11)**: peer antigo aceito, deadlock em logits,
   sequência rewindada, frame sem limite.  Se qualquer uma ocorrer, parar e
   reportar — não iniciar 7b.

**Fora do escopo desta sessão:** 7b (verifier EP M-row completo, full graph),
Fase 8 (promoção de produto/CLI) e sampling estocástico (§8).  Pare no limite
da Fase 7a.

## 4. Ambiente e comandos

Modelos:
- Target: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`
  (3 shards, ~79 GB, Q2_K_XL).
- MTP: `/home/terminator/ai_models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`
  (4.137.429.120 bytes, sha256 `cd87e5d1a4dadaeed63e35929f3b2f28d13e081b4cd32e00f2835095ec09351e`).

Build/test:
```bash
cd /home/terminator/ds4
make vulkan-incremental -j16                 # build de desenvolvimento
make test-tp-verify-protocol                 # protocolo (sem modelo)
make test-qwen-mtp-session                   # requer DS4_QWEN_MODEL
DS4_QWEN_MTP_FILE=<mtp> ./tests/test_qwen_mtp_session <shard1>          # suíte MTP (~6-8m)
DS4_QWEN_MTP_FILE=<mtp> DS4_QWEN_MTP_SERIAL_VERIFY=1 ./tests/test_qwen_mtp_session <shard1>  # controle A/B
./tests/test_qwen4exp_vulkan_session <shard1>  # controle MTP-OFF
DS4_QWEN_MTP_FILE=<mtp> DS4_QWEN_MTP_TARGET=<shard1> ./tests/test_qwen_mtp_loader
DS4_QWEN_MTP_FILE=<mtp> DS4_QWEN_MTP_TARGET=<shard1> DS4_QWEN_MTP_GPU=1 ./tests/test_qwen_mtp_loader
```

Para o par EP, use os manifests/runner do baseline
(`docs/handoffs/artifacts/.../baseline-pre-mtp-20260917/` e
`run_with_monitor.sh`), com a configuração congelada EP (expert_mode=ep,
shared split ON, vocab split ON, FAST_MAX_ROWS=64, FAST_RING=4, staging WC,
GTT-only).  A 7a deve ser validável com o teste de protocolo em TCP loopback;
o par real com modelo é para 7b/8.

Máquina: 91 GB RAM, ~94 GB GTT.  Sempre cheque dmesg por
GPUVM/DEVICE_LOST/amdgpu fault depois de runs de GPU; um único processo de
modelo por vez.

## 5. Constraints

- `--mtp` público fail-closed; sem fallback silencioso para CPU; EP preditor
  leader-only; worker não aloca/abre o preditor; não ligar/desligar TP global
  em volta do draft; execução do preditor usa só primitivas locais.
- Não alterar quantização/pesos/defaults de kernels do target nem os
  defaults de produção do prefill; o tier batched do verify é opt-in.
- Não iniciar 7b, 8 ou sampling estocástico.
- Verificação por evidência: rode os testes reais, reporte números medidos
  (não estimados), cheque memória e dmesg, e crie/atualize o handoff da Fase
  7a com arquitetura, gates, hashes e o próximo passo.
- Comece lendo os documentos da §1, re-hasheie o worktree, compile e rode a
  suíte atual para confirmar a linha de base; só então implemente a 7a.

## 6. Pitfalls conhecidos

- `make ds4_cpu.o`/`ds4_cpu_test_hooks.o` falham por bit-rot pré-existente do
  `DS4_NO_GPU`; não é regressão sua e não conserte como parte da 7a.
- Os testes de sessão linkam `build/vulkan/obj/ds4_mtp_test_hooks.o`
  (`ds4.c` com `-DDS4_TEST_HOOKS`); hooks novos de teste devem ficar sob
  `DS4_TEST_HOOKS` e checar limites (um hook diagnóstico temporário de
  frontend/recorrência GDN causou um GPUVM page fault em 2026-09-17 e foi
  removido; mantenha hooks novos bounds-checked).
- Cuidado com replaces scriptados amplos em `ds4.c` (houve um incidente de
  deleção acidental de ~1.5k linhas, recuperado do transcript pi); prefira o
  edit tool e re-rode a suíte após cada bloco.
- No controle `DS4_QWEN_MTP_SERIAL_VERIFY=1`, o print diagnóstico
  `verify rowN vs PN` do phase 3 lê o scratch `batch_verify_logits_gpu` do
  6a, que o caminho serial não preenche; é diagnóstico, não gate.
- O tier band (`DS4_QWEN_MTP_VERIFY_BATCHED`) é opt-in e não qualificado para
  produção: `hc`/`ple` são bit-exatos, `moe`/`conv` ficam no fallback por
  linha.  Não promova o tier sem medição paired nova.
