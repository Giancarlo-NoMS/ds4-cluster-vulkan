# PROMPT — resolver a divergência do primeiro decode Vulkan do Qwen, 2026-09-18

Você está retomando o worktree `/home/terminator/ds4` (o **worktree**, não o
HEAD, é a referência: meses de mudanças não commitadas por design).  A Fase 8
do MTP está **PAUSADA**.  A missão desta sessão não é MTP nem performance:
é **encontrar e corrigir o bug do target Vulkan no primeiro decode após o
prefill**.  O MTP de aceitação zero é consequência desse bug, não causa.

## 1. Leia primeiro (obrigatório, completos)

1. `docs/handoffs/HANDOFF-2026-09-17-qwen-target-vulkan-first-decode-divergence.md`
   — quadro completo, evidências, hipóteses e experimentos ranqueados.  É o
   documento central desta sessão.
2. `docs/audits/AUDIT-2026-09-17-qwen-mtp-pre-phase8.md` — auditoria que
   ordenou a investigação (Etapa A.1: comparar target antes de depender do
   preditor).  Hipótese #1 ("target/residual já divergente") confirmada.
3. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-semantics-llama-oracle-stop.md`
   — limitação do oráculo llama.cpp para o **head MTP** (não carregável); o
   llama.cpp continua válido como oráculo **só do target**.
4. `docs/handoffs/HANDOFF-2026-09-17-qwen-mtp-phase7b-ep-verifier.md` —
   estado da Fase 7b (transação EP) que deve permanecer intocado.

## 2. Estado atual (fatos medidos, todos guardados/drenados, sem faults)

Prompt fixo `docs/handoffs/artifacts/qwen-mtp-phase8-20260917/prompt-ipv4.txt`
(94 tokens; tokenização idêntica ds4/llama.cpp), temp=0, seed=42:

| Runtime | primeiros IDs gerados |
|---|---|
| llama.cpp build 10774 CPU (só target) | `5236 4045 958 47812 62 18185 466 59828` (coerente) |
| ds4 `--cpu` | `5236 524 2830 866` (coerente) |
| ds4 `--vulkan` (com ou sem preditor MTP; single ou EP) | `5236 82 275 1199 82 82 82 82...` (loop degenerado) |
| ds4 Vulkan prefill fresco de 95 tokens (batch QSA) | `4045` (correto) |
| ds4 Vulkan prefill fresco 95 tok com `DS4_QWEN_QSA_BATCHED=0` | `4045` (correto) |
| ds4 Vulkan prefill `chunk=1` + decode | `5236 82 275 275` (errado) |

Diagnósticos adicionados (só test hooks; `ds4.c`/`ds4.h`/test têm hashes no
handoff):

* `ds4 --vulkan ... --decode-consistency 1`:
  `max_abs=19.81` em 4045; live top1=82 "s"@7.92 (distribuição achatada) vs
  fresh top1=4045 " NOT"@20.29 (afiada).
* `DS4_QWEN_STATE_DIFF=1 DS4_QWEN_STATE_DIFF_ONLY=1` em
  `tests/test_qwen_mtp_session` (pos 27/27):
  `gdn=DIFF conv=DIFF ple=DIFF qsa_k=DIFF qsa_v=DIFF idx_raw=DIFF idx_blk=DIFF
  ple_host=match qsa_len=match top1=82/9419 max_abs=12.79`.
  Ou seja: **metadados host (PLE história, QSA lengths, posição) batem; todo o
  estado device divergiu**.

Conclusão de trabalho: o **prefill de uma única chamada está correto** (inclusive
com a atenção per-row); o que quebra é **qualquer avanço de estado em um
segundo submit/chamada** (eval de 1 token ou `prefill_chunk=1`).  O suspeito
principal é o handoff de estado entre submits: cache híbrido hot/cold da QSA
(`x->qsa_kv_hybrid`, `qsa_hot_window`, `qsa_cold_capacity`), escrita/leitura
de cache da QSA batch, recorrência batch do GDN, ou buffer cujo conteúdo só
vale dentro do próprio submit (barreira/flush faltando).

Observação secundária (não confundir): ds4 CPU vs llama.cpp divergem no token 2
(`524` vs `4045`) mas ambos coerentes — provável precisão (F32 vs F16 KV) ou
segundo detalhe do caminho CPU.

## 3. Tarefas, em ordem

1. `DS4_QWEN_QSA_BATCHED=0 DS4_QWEN_VULKAN_PREFILL_CHUNK=1 ./ds4 --vulkan ... -n 4`
   (sob guard/drain).  Se ficar coerente ⇒ o estado por chamada da **QSA
   batch** com `n_tokens=1` é o culpado; se continuar errado ⇒ investigar
   recorrência/histórico GDN batch e demais estados por chamada.
2. Adaptar o state-diff para um prompt de 1-2 tokens e comparar o estado
   device após **1 chamada** (`sync` de 1 token) contra um prefill fresco de
   1 token, usando `ds4_test_session_qsa_state_hash` (já existe, com hashes
   de QSA K/V, indexer raw/block, PLE host e QSA lengths).  Isolar o primeiro
   cache que diverge.
3. Primeira divergência por camada: dumpar hashes do residual HC (ou R) por
   camada no primeiro decode vs prefill fresco da mesma sequência; a primeira
   camada que difere aponta a família (GDN vs QSA vs MoE/HC).
4. Ler o tratamento hot/cold em `qwen_vulkan_full_attention_device` e os
   commits de cache da `qwen_vulkan_full_attention_batch_device`; checar se
   as linhas hot F32 são relidas após um novo submit e se `qsa_kv_hybrid`
   ativa no ctx em teste.
5. Corrigir **apenas** a causa encontrada; revalidar com o mesmo harness
   (tokens vs llama.cpp/CPU, `--decode-consistency 1`, state-diff, suíte
   `tests/test_qwen4exp_vulkan_session` + `tests/test_qwen_mtp_session`).
6. Só depois: regenerar baseline congelado **correto** (primeiros ~32 tokens
   conferidos contra llama.cpp) e re-rodar o truth harness do MTP
   (`HANDOFF-2026-09-17-qwen-target-vulkan-first-decode-divergence.md` e o
   prompt do MTP) antes de qualquer retomada da Fase 8.

## 4. Restrições

* Todo run GPU: `bash docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/drain_local.sh 62000`
  e depois `scripts/vk-test-guard.sh` (snapshot + watchdog).  Um processo de
  modelo por nó; checar dmesg.  Worker em `root@10.10.10.2`.
* **Não** otimizar nada, **não** retomar a matriz da Fase 8, **não** alterar
  quantização/pesos/defaults de produção, **não** ajustar prompts.
* Não usar "CPU ds4 == Vulkan ds4" como prova semântica; o oráculo externo é
  o llama.cpp com o **target** (o head MTP compacto não carrega nele).
* Manter as Fases 7a/7b (transação EP) intactas; os diagnósticos novos são
  test-hooks e podem permanecer.

## 5. Ambiente

* Target: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-0000{1,2,3}-of-00003.gguf`.
* MTP head: `.../mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (SHA256 `cd87e5d1...`).
* llama.cpp: `/home/terminator/llama.cpp`, commit `159b74142`, build 10774;
  rodar com `LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin` e
  `LLAMA_DS4_TRACE=1` para IDs amostrados (CPU: `-ngl 0`).
* Binários de teste com hooks: `tests/test_qwen_mtp_session` (rebuild com
  `make tests/test_qwen_mtp_session -j16`), `tests/test_qwen4exp_vulkan_session`.
* Envs de diagnóstico: `DS4_QWEN_STATE_DIFF`, `DS4_QWEN_STATE_DIFF_ONLY`,
  `DS4_QWEN_MTP_SEMANTICS`, `DS4_QWEN_QSA_BATCHED`,
  `DS4_QWEN_VULKAN_PREFILL_CHUNK`, `DS4_QWEN_QSA_COMPACT_KV`.
* Artefatos desta investigação:
  `docs/handoffs/artifacts/qwen-mtp-semantics-20260917/`.

## 6. Critérios de sucesso

1. Primeiros ~32 tokens greedy do ds4 Vulkan batem com o llama.cpp (mesmo
   target/prompt/tokenização) no fixture ipv4 e em mais um prompt.
2. `--decode-consistency 1` com `max_abs` ~0 entre live e prefill fresco.
3. state-diff live vs fresh: todos os componentes `match`.
4. Suítes Vulkan/Qwen existentes verdes (sem regressão).
5. Causa raiz documentada com evidência mínima e correção mínima.
