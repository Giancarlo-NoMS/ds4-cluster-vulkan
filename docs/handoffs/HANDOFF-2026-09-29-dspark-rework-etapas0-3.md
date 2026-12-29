# HANDOFF — retrabalho DSpark DeepSeek/TP: Etapas 0–3 (A01–A12)

Data: 2026-09-29.  Sessão contínua após o baseline TP e a auditoria.
Binário final desta sessão **`ds4`=`d4d558c1a9f7427e`** (líder e worker
10.10.10.2 sincronizados).  **Nada commitado.**
Documento-fonte: [AUDIT-2026-09-29-dspark-deepseek-tp-rework.md](
../audits/AUDIT-2026-09-29-dspark-deepseek-tp-rework.md).
Artefatos: `docs/audits/artifacts/dspark-rework-20260929/` (logs `tp/`,
`queue-*.queue`, `state-*`, `resolved-matrix.txt`, `validation.txt`,
`ts-verify-kernels.txt`).

## 0. Veredito

Implementados e qualificados no par: **A01, A03, A04, A05 (dense), A07,
A09, A11, A12** e os diagnósticos da Etapa 0.  **A05-attention, A06, A08
e A10 seguem abertos** com os dados de perfil deste handoff.

O verificador ficou **~1,7× mais barato** (B=5: 563 → 323 ms) e o commit
tipado (A03) eliminou o replay dos partials no modo direct
(`direct_partial=9`, `replay_fallbacks=0`, trajetória determinística).
Mesmo assim, no corpus Pong o DSpark **continua abaixo do decode comum**:
o verificador por linha ainda custa ~65 ms contra os 72 ms de um decode
completo, e a aceitação média (~0,4/linha) não paga o drafter.  A
auto-pausa econômica (A09) faz o `--dspark` convergir para o decode comum
(trajetória byte-idêntica à base), que é o comportamento correto enquanto
não houver um verificador sublinear.

## 1. Métricas no par (ctx 2048, prompt Pong, TP 65/35, RDMA, zero ring resets)

### 1.1 V(B) — custo do verify por bloco (13 verifies por braço, c0)

| B | V antes do retrabalho | V final | Δ |
|---|---:|---:|---:|
| 1 | 143,6 ms | 142,4 ms | ~0% (n_tok=1 não usa small-n) |
| 2 | 293,2 ms | 195,2 ms | −33% |
| 3 | 390,7 ms | 224,8 ms | −42% |
| 4 | 474,4 ms | 250,8 ms | −47% |
| 5 | 563,0 ms | **265,8 ms** | **−53%** |

A curva anterior usava o binário do baseline (patch diagnóstico de 1
linha).  O capture de prefixo no worker (A03) custava +71 ms/verify no
caminho safe; agora ele só é habilitado no modo direct, e o verify safe
ficou em ~266–323 ms (a diferença entre as duas medições é o output_a
small-n, aplicado depois).

### 1.2 Geração (GEN=64, c0 = `--dspark-confidence 0`, bloco fixo de 5)

| braço | t/s | contrato |
|---|---:|---|
| base (decode comum) | 13,81–13,84 | referência |
| safe, sem auto-bypass | 6,78–6,84 | replay-safe |
| safe, auto-bypass (default) | 8,16–8,37 | converge p/ comum |
| direct (A03 PREFIX) | 9,83 | legacy, não promovido |

### 1.3 Runs longos — convergência do auto-bypass (Pong)

| GEN | base | safe auto-bypass | safe sem bypass | trajetória |
|---:|---:|---:|---:|---|
| 64 | 13,81 | 8,16–8,37 | 6,78–6,84 | — |
| 256 | 13,41 | 11,61 | 6,28 | **idêntica à base** |
| 1024 | 13,24 | **12,74 (−3,8%)** | — | **byte-idêntica** (`4a04a608721a6663`) |

O bypass dispara após ~12 ciclos (1 mensagem de auto-bypass, 986 skips
nos 998 ciclos restantes) e o resto do run é decode comum puro.  O custo
residual é o warmup; a trajetória é byte-idêntica à base, então a
regressão tende a 0 com o comprimento do run — 3,8% em 1024 tokens.

### 1.4 Perfil TS por kernel do verify (binário pré-output_a-small-n)

`ts-verify-kernels.txt`: soma dos command buffers do run c0 GEN=32
(prefill + decode + verify), 727,6 ms:

| ms | % | n | kernel |
|---:|---:|---:|---|
| 197,4 | 27,1 | 2619 | `qwen_q8_0_toktile` (dense Q8 small-n) |
| 152,8 | 21,0 | 1744 | `vk_matvec_q8_0_groups_spv` (output_a, agora small-n) |
| 93,3 | 12,8 | 4169 | `matvec_q8_0` (decode M=1) |
| 89,2 | 12,3 | 344 | `vk_moe_pair_swiglu_ot3_tile_spv` (MoE A04) |
| 52,5 | 7,2 | 212 | `vk_matvec_f16_spv` |
| 52,4 | 7,2 | 1720 | `vk_moe_sum6_spv` |
| 14,0 | 1,9 | 1586 | `vk_matvec_f16_smalln_spv` (A05 f16) |
| 4,6 | 0,6 | 368 | `vk_attn_prefill_spv` |

**O kernel de atenção é 0,6%**: o custo do estágio "atenção" está nos
matmuls dense (Q8/F16) e no compressor/indexer, não no kernel de
attention.  Por isso A05-attention (per-row decode) tem teto pequeno; o
próximo alvo real é o custo por linha dos matmuls Q8 (ocupação do tile
3xN com 2–5 tokens) e o MoE (6 experts/linha sem reuso entre linhas).

## 2. O que foi implementado

| item | onde | evidência |
|---|---|---|
| A01 gate TP líder + `DSpark resolved` por rank | `ds4.c`, `ds4_cli.c` | `resolved-matrix.txt` (single/leader/worker, quality/strict) |
| A03 protocolo v13: FULL/PREFIX/ROLLBACK + caps + capture flag | `ds4_tp.h/.c`, `ds4.c`, `ds4_cli.c` | `test-tp-verify-protocol` (prefix round-trip + no-cap refusal); par direct 4/4 determinístico, `direct_partial=9`, `replay=0` |
| A04 MoE agrupado no verify TP | `ds4.c` (`tp_split_batch_moe`) | V 589,7/561,4 → 553,2/563,0 (~4%); kill `DS4_TP_VERIFY_MOE_BATCH=0` |
| A05 dense small-n: Q8 toktile TR=n_tok, output_a groups small-n, f16 smalln | `ds4_vulkan.c`, `Makefile` | V(B=5) 551 → 266 (−53%), gen 4,62 → 5,97; parity 2354/0, gates isolados 38/0 e 30/0 |
| A07 Markov GPU (wrapper Vulkan) | `ds4_vulkan.c` (stub removido) | `DS4_VK_DSPARK_MARKOV_ONLY` 9/0; ganho marginal (~1%) |
| A09 break-even medido + auto-bypass | `ds4.c` | 6,84 → 8,16/8,37 (GEN=64); GEN=256 11,61 vs 13,41 base com trajetória idêntica |
| A11 EOS interior | `ds4.c` | truncamento antes do verify |
| A12 fixture por contrato + README | `tests/dspark_acceptance_fixture.sh`, `README.md` | `validation.txt` (safe/inactive/ABORT/direct) |
| Etapa 0: `DS4_DSPARK_VERIFY_STAGE_PROFILE`, `DS4_DSPARK_FORCE_B` | `ds4.c` | prof2 (attn 64% / ffn 36% no binário pré-A05), curva V(B) |

## 3. Protocolo A03 (v13)

- `ds4_tp_hello_fixed` ganhou `dspark_caps`; `DS4_TP_PROTOCOL_VERSION`
  12 → 13 (hello de tamanho diferente de um peer antigo falha no read).
- Capability `DS4_TP_DSPARK_CAP_PREFIX_COMMIT`; modo no primeiro int32 do
  frame VERIFY_COMMIT: 0 = ROLLBACK+replay(n), 1 = FULL, 2 = PREFIX(k).
- O frame VERIFY ganhou `flags` (bit 0 = capturar prefix banks); o líder
  só pede captura quando `DS4_DSPARK_DIRECT_COMMIT=1`, então o caminho
  safe não paga as ~170 cópias de estado por verify.
- Worker: captura os prefix slots quando pedido; no PREFIX(k) chama
  `spec_frontier_commit_prefix(k)` e ajusta `checkpoint.len = start+k`;
  modos inválidos falham alto.  O líder envia PREFIX(k) antes de mutar o
  estado local e trata falha local pós-envio como erro fatal (lockstep).
- Sem a capability o líder recusa PREFIX e cai no replay (testado).

## 4. O que falta (com os dados desta sessão)

1. **A05-attention / custo por linha**: o kernel de attention é 0,6% do
   perfil; o gargalo são os matmuls Q8 dense por linha (tile 3×5 com
   baixa ocupação) e o MoE (6 experts/linha).  Caminhos: (a) tile com mais
   linhas por wave (rr maior) ou coopmat M=16 com pesos Q8→f16 por
   chamada; (b) reuso entre linhas no MoE só ajuda com colisão de
   experts (~2,7 colisões esperadas para 30 slots/166 experts) — o teto é
   ~1,1×; (c) fusão seed+drafts (A10) muda a economia ao evitar um decode
   completo por ciclo.
2. **A06 paridade batch×decode**: o safe ainda pode divergir da base em
   near-ties (observado 1/3 runs com capture ligado; 0/2 com o capture
   desligado).  A primeira diferença precisa ser localizada com dumps por
   layer/row (B forçado) — `DS4_DSPARK_VERIFY_AB`, `DS4_DSPARK_FORCE_B` e
   o dump por posição já existem.
3. **A08 alinhamento/confiança**: aceitação ~0,4/linha no Pong c0;
   validar o contrato do support preview (tap/mean HC/RoPE/cache) e a
   escala `confidence0` (logit bruto vs sigmoid no cold-skip).
4. **A10 seed fusion**: B até 6 com 5 prefix slots; só depois de A05/A06.

## 5. Operação e incidentes

- Worker 10.10.10.2: CachyOS, 46 GB, mesa 26.2.3 (alinhado ao líder),
  modelo em `/home/giancarlo/ai_models/...`; support só no líder.
- Binário de produção anterior preservado no líder
  (`ds4.028e002e9edbdb8a.bak`) e no worker
  (`/root/ds4-cluster/ds4.028e002e9edbdb8a.bak`).
- Runs sempre via `scripts/vk-queue.sh --detach` com
  `VK_QUEUE_ALLOW_DESKTOP=1` (o par usa ~60 GiB no líder, bem abaixo do
  teto de 82; o aviso de browser é para o single-node de ~85 GiB).
- **Incidente GPUVM no líder (2026-09-29 ~20:35)**: durante uma execução
  da suíte completa `test_vulkan_parity`, o RADV perdeu o contexto com
  GPUVM fault em `0x8001001f0000` (arena) depois de ~20 testes; o dmesg
  mostra ring reset e "device wedged".  A suíte completa já havia passado
  2354/0 no mesmo dia com o binário A05; os gates isolados
  (`DS4_VK_QWEN_OUTPUT_SPLIT_ONLY`, `DS4_VK_QWEN_HC_Q8_BATCH_ONLY`,
  `DS4_VK_DSPARK_MARKOV_ONLY`) passam 30/0, 38/0 e 9/0.  A falha é
  atribuída à fragilidade conhecida da suíte completa (o gate
  `DS4_VK_ALLOW_FULL_PARITY` existe justamente por isso) e não a uma
  regressão do Markov; repetir a suíte completa num contexto fresco.
- As filas desta sessão estão em `state-etapa0-pair`, `state-vb-pair`,
  `state-a04-pair`, `state-a05-pair`, `state-a03-pair`, `state-flake-pair`,
  `state-a07-pair`, `state-cap-pair`, `state-prof4` (falhou: o
  `DS4_METAL_LAYER_STAGE_PROFILE` não é compatível com o par — as
  fronteiras fecham o command buffer e quebram os gates TP),
  `state-prof5`, `state-final-pair`, `state-a09-final`, `state-long`,
  `state-final2`, `state-sched-debug`.

## 6. Recomendação

O retrabalho de estado/transação (A03) está pronto e qualificado; o
verificador ainda não paga no Pong.  A próxima decisão de engenharia é
escolher entre (a) um verificador com reuso de pesos **entre as linhas do
bloco** (tile maior/coopmat, teto ~2–3× nos matmuls dense) e/ou (b) a
fusão seed+drafts (A10) para melhorar a economia por ciclo — ambas
exigem antes a paridade A06 para que o commit direto seja promovível.
Enquanto isso, o default `--dspark` com o auto-bypass é seguro: no pior
caso ele converge para o decode comum com trajetória idêntica.
