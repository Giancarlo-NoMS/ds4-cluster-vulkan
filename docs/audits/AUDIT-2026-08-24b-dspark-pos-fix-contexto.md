# AUDIT-2026-08-24b — DSpark após o fix de contexto longo: consolidação, verificação de código e novos achados

> **Data:** 2026-08-25 · **Escopo:** auditoria estática do caminho DSpark (`--dspark`) na árvore
> atual (working tree pós-sessões 2–7, **não commitado**), com foco na pergunta do usuário:
> *"o DSpark nunca funcionou muito bem e depois da correção de contexto (repetição/vazio com
> prompts longos) ficou pior"*.
> **Método:** leitura dos audits/handoffs 08-19→08-24b, inspeção do código (`ds4.c`,
> `ds4_vulkan.c`, `ds4_tp.c`, shaders, `tests/test_vulkan_parity.c`) e re-execução do harness
> de paridade local (sintético, sem modelo). **Nenhuma carga de modelo foi feita nesta
> máquina** (regra do usuário respeitada); o único teste executado foi
> `./tests/test_vulkan_parity` → **1854 checks, 0 failures**, incluindo
> `test_verify_n1_vs_decode`: batch-n1 vs decode **7.45e-08**, batch-n2-row0 vs decode
> **7.8e-03** (ruído de redução multi-row, informativo).
> **Antecessores:** `AUDIT-2026-08-24-dspark-artefatos-causa-raiz.md`,
> `HANDOFF-2026-08-24b-dspark-n1-paridade-local.md`, `AUDIT-2026-08-23-vulkan-long-context-degeneration.md`.

---

## 1. Resumo executivo — por que "ficou pior" após o fix de contexto

A percepção do usuário está correta e tem causa documentada em cadeia — o fix de contexto
não é *a* causa, mas foi o evento que expôs uma pilha de defeitos latentes do DSpark:

| Etapa | O que aconteceu | Efeito percebido |
|---|---|---|
| Antes do fix (≤ 08-23) | Aliasing em `embed_tokens_hc` (`rows` = view de `out_hc`) corrompia prefill longo (>~440 tok) **e** os caminhos DSpark rodavam com estado sutilmente errado sem crash | "DSpark nunca funcionou muito bem": ganho zero/negativo, drafts ruins |
| Fix `rows` view→alloc (08-23) | Corrigiu a degeneração de contexto longo **mas** introduziu UAF no Vulkan quando o embed roda dentro de command buffer aberto — padrão que **só o DSpark usa** (`block=5` tokens dentro de begin/end) | DSpark passou a **crashar** (GPUVM fault) — objetivamente pior |
| Sessão retire (08-24) | UAF contido (`retire`); mas o `main` estava atrás do AUDIT-08-20 ⇒ F-01..F-04 reintroduzidos e re-corrigidos; sobrou texto com artefatos (`加哥/игры`) | Sem crash, mas texto sujo |
| Causa raiz dos artefatos (08-24 §5–§11) | Commit direto mantinha estado do verifier **batched**; blocos n=1 divergem 100% (E6: 14/14 DIFF, maxdiff 33–52) e instalavam logits envenenados | Mecanismo fechado com A/B TCP |
| Default atual | Replay-safe (todo bloco aceito faz rollback + replay por decode exato) + supressão de propostas n=1 + fix de âncora RDMA | Texto limpo (E3/E5), **porém** custo estruturalmente negativo: gen **6.84 t/s vs 10.06 t/s** do TP sem DSpark (E5 vs E1) |

**Conclusão central desta auditoria:** o DSpark hoje está *correto* (texto limpo, sem crash,
paridade 1854/1854) mas **economicamente inviável por construção** no modo default — ver §4
(A1). A piora relatada é a soma: crash transitório do UAF (resolvido), e o modo seguro que
converteu um DSpark "errado mas às vezes mais rápido" em um DSpark "certo e sempre mais lento".

---

## 2. Verificação da árvore — fixes documentados presentes e corretos

Todos os fixes das sessões 08-23/08-24 foram conferidos no código:

| Fix | Local | Status |
|---|---|---|
| `embed_tokens_hc`: `rows` alloc separado (aliasing) | `ds4_vulkan.c:6757-6795` | ✅ presente; alocação via span allocator (`ds4_gpu_tensor_alloc` → `ds4_vk_span_alloc`), sem criação de buffer por chamada |
| UAF do embed: `retire` quando CB aberto/capture | `ds4_vulkan.c:6787-6792` + lista `g_retired[64]` (`:199-218`) | ✅ presente; drain em `end_commands`/submit com wait (`:1516-1526`). Nota: durante capture (`capture_cb`), `end_commands` retorna cedo **sem drenar** (`:1520`) — acúmulo limitado a 64 e a fallback de wait completo; OK para o volume atual (1 embed/ciclo) |
| F-01 (fd global → arena do support copiada do base) | `ds4.c:58285-58289` instala `mtp_model.fd` **antes** da arena | ✅ presente |
| F-02 (split 4 GiB cortando `ffn_down_exps` 704 MiB) | `ds4.c:58291-58327` spans por-tensor; fallback `set_model_map_range` só se `n_tensors==0/>10000` | ✅ presente |
| F-03 (`tensor_write/copy/read` racy) | `ds4_vulkan.c:1109-1151` — `submit_cb(true)` antes do memcpy/memmove quando CB aberto com trabalho | ✅ presente (custo: sync total por write dentro de CB aberto — ver A5) |
| F-04 (`packed_owned` UAF no stage0) | retire condicional em `stage0_batch` | ✅ presente (relato docs; não re-auditado linha a linha) |
| Bypass TP do MoE do support | `ds4_vulkan.c:4427-4434` (`is_support_moe` → `tp_first/tp_owned = 0/full`) | ✅ presente e **cobre os três sítios** de uso de `tp_first/tp_owned` (`:4542, :4647, :4790` — mesmo escopo de função). Além disso a stage chain suspende TP inteiro (`ds4.c:32812-32820`: `tp_world=0` + `tp_suspend_expert_sharding`), o que desarma também o lane-slice da shared expert (`tp_split_shared = tp_world==2`, `ds4.c:24354/24834`) — a pendência 1 do HANDOFF-08-24 está **mais completa do que o documento sugere** |
| Âncora RDMA (corrida drain×chunks precoces, E4) | `ds4_tp.c:2374-2405` (batch) e `:2513-2532` (big): `recv_anchor_base` capturado **antes** de `post_first_recvs`; exchange usa âncora thread-through (`:1610` com comentário E4 seq 818) | ✅ presente; validado em produção no E5 (209 ciclos, 0 falhas) |
| Replay-safe default | `ds4.c:63016-63030` (`DS4_DSPARK_DIRECT_COMMIT` opt-in) + rollback/replay (`:63397-63451`) | ✅ presente |
| Supressão de propostas n=1 | `ds4.c:61701-61711` | ✅ presente |
| Banner de startup nos dois modos | `ds4.c:57844-57860` | ✅ presente |
| Harness `test_verify_n1_vs_decode` | `tests/test_vulkan_parity.c:4980` | ✅ presente e verde (re-executado nesta auditoria) |
| Maquinaria AB=2 removida (dumps inline) | ausente do código | ✅ confirmado (só AB nível 1 permanece, leituras puras) |

---

## 3. Falhas encontradas nesta auditoria

### A1 — ALTO — A hipótese §5.2 do handoff (cadeia de KV "fused vs split") é falsa no Vulkan — o próximo passo planejado do harness não vai reproduzir nada

`HANDOFF-2026-08-24b` §5.2 manda estender o harness comparando:
- verify-batch: `matmul(attn_kv)` → `dsv4_qkv_rms_norm_rows` → `rope_tail` → quantize → `store_raw_kv_batch`
- decode: `matmul(attn_kv)` → `dsv4_qkv_rms_norm_rows_kv_rope` (**fused**) → store

Inspecionando o backend: **no Vulkan o wrapper "fused" não existe como kernel** —
`ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor` (`ds4_vulkan.c:5399-5440`) literalmente chama
`dsv4_qkv_rms_norm_rows_tensor` + `rope_tail_tensor`, **os mesmos dois kernels do caminho
batch**. O matmul também é o mesmo wrapper nos dois lados
(`metal_graph_matmul_q8_0_named_tensor` é passthrough de `matmul_dense_quant_tensor`,
`ds4.c:26127-26143`). Os stores finais são matematicamente equivalentes pela leitura dos
shaders: decode usa `vk_kv_fp8_store.comp` (quantize E4M3FN + escrita f16-rounded no raw);
batch usa `vk_kv_fp8_quantize.comp` + `vk_store_raw_kv.comp` (quantize idêntico + cópia
f16-rounded) — mesmo chunking de 64, mesma escala `exp2(ceil(log2(amax/448)))`, mesmo RNE.

**Consequência:** executar o plano §5.2 vai produzir diff ≈ 0 e consumir um ciclo de
investigação à toa. Como os kernels de atenção já bateram (7.5e-08, §12 do audit anterior) e
agora toda a cadeia KV pós-hidden também é kernel-idêntica, o diff do E7
(`layers_diff=43/43 worst≈8.9`) só pode nascer **do estado de entrada**: o hidden/norm que
alimenta o matmul `attn_kv` (`metal_graph_attn_norm(g)` no decode vs
`metal_graph_batch_attn_norm(g)` no batch) é construído por cadeias HC diferentes
(`hc_rms_scale_project`+sinkhorn do batch, `ds4.c:28321-28350`, vs a sequência de decode em
`eval_token_raw_swa`). Note ainda que `fuse_hc_norm` só ativa com `n_tokens > 1`
(`ds4.c:28330`) — o caminho n=1 batched é exatamente o ponto onde as duas composições se
encontram.
**Recomendação:** redirecionar o harness sintético para comparar `attn_norm` × `batch_attn_norm`
(mesmo token, mesma layer, mesmos pesos) entre as duas composições HC, não as cadeias de KV.

### A2 — ALTO — No modo replay-safe (default), o DSpark é deficitário por construção; `net_saved` mascarado pela contabilidade de `saved_ms`

Com replay obrigatório, cada bloco aceito custa: proposer + verify batched + **replay
sequencial dos próprios tokens aceitos** (`ds4.c:63453-63495`, `metal_graph_eval_token_raw_swa`
— o mesmo decode normal). O contrafactual (K decodes normais) não é evitado: é literalmente
executado como replay. Logo `saved` real = 0 e o custo líquido = proposer + verify.
A telemetria, porém, computa `saved_ms = dspark_last_target_eval_ms × accepted_drafts`
(`ds4.c:49723-49731`) — conta como "economia" exatamente o trabalho que o replay re-fez.
O `net_saved` reportado subestima a regressão; qualquer A/B futuro baseado nele será
otimista. (Herdeiro direto do F-15, que separou telemetria de decisão, mas não corrigiu a
semântica no modo replay.)
**Recomendação:** em modo replay-safe, contabilizar `saved=0` por bloco (ou medir `saved` só
do último logit readback) e reportar `overhead_ms = propose+verify`; assim o break-even do
STUDY-08-20 volta a ser mensurável honestamente.

### A3 — MÉDIO — Decisão de produto pendente: com n=1 suprimido, o commit direto deixou de ter o mecanismo conhecido de envenenamento — vale um experimento antes de alinhar kernels

O E6 mostrou: n=1 diverge 100% (era o mecanismo dos artefatos via commit direto), **n≥2 bateu
20/20 no argmax** (com maxdiff residual 0.2–1.7). O default atual desativa *todo* commit
direto — inclusive o n≥2 que nunca gerou artefato observado. Com a supressão de n=1 agora em
`ds4_session_prepare_dspark_draft_impl`, a combinação `DS4_DSPARK_DIRECT_COMMIT=1` +
supressão **pode já estar limpa** (o envenenamento vinha dos logits n=1 instalados), o que
recuperaria ~0.5–0.6 t/s sem tocar em kernel (E5: 6.84 vs retire4 direct: 7.47; baseline 10.06).
Risco residual: os maxdiff 0.2–1.7 dos n≥2 podem flipar argmax em margens baixas — o
experimento precisa de inspeção de texto, não só stats. Está dentro da árvore de decisão do
audit anterior (§4), mas **nunca foi executado** nessa combinação específica.
**Recomendação:** E10 no par (TCP, memória respeitada): `DIRECT_COMMIT=1` + n=1 off + texto
inspecionado. Se limpo em ≥2 runs, avaliar default híbrido (direto p/ n≥2, replay p/ n=1 —
que hoje nem chega ao verify).

### A4 — MÉDIO — Inconsistência do plano: re-habilitar propostas n=1 (HANDOFF-24b §5.3) contradiz a economia do F-14

F-14 (AUDIT-08-20) demonstrou que bloco de comprimento 1 é **sempre deficitário** — aceitar
o draft exige avaliar o alvo de qualquer forma, não há avaliação a economizar; por isso virou
no-draft. Se isso é verdade, o passo §5.3.1 ("remover o guard de supressão n=1" após alinhar
o batch n=1) só faria sentido para continuidade de cache do proposer, nunca para throughput.
Alinhar o kernel batch n=1 é útil para **correção geral** (o mesmo caminho serve ao GLM/legado),
mas não deve ser vendido como recuperação de desempenho do DSpark.
**Recomendação:** manter a supressão permanentemente (ou até mover o corte para antes do
compute de confiança — ver A6) e re-classificar o item §5.3.1 como higiene, não ganho.

### A5 — BAIXO/MÉDIO — O fix F-03 serializa o proposer: todo ciclo paga um drain completo da fila no meio do setup block

Em `metal_graph_prepare_dspark_setup_block` (`ds4.c:31810-31875`) a sequência é
begin → dispatches (embed/repeat) → `tensor_copy(stage_input←target)` → dispatch implícito
acabado → `tensor_copy(←draft_hc)` → end. Como `tensor_copy` agora faz `submit_cb(true)` com
CB aberto e trabalho pendente (`ds4_vulkan.c:1137-1151`), o primeiro copy **fecha o CB e
espera a timeline inteira**; o segundo copy roda fora de CB. Correto, mas converte o setup em
2 sincronizações por ciclo de propose (end_commands faz a segunda). É parte do custo escondido
atrás de `propose_ms` e uma das razões do delta 7.47→6.84 t/s junto com o replay.
**Recomendação:** não reverter o F-03; se `propose` voltar a ser alvo de otimização,
substituir os copies host por dispatches de cópia em GPU (stream-ordered) ou reordenar para
copiar antes dos dispatches.

### A6 — BAIXO — Supressão n=1 aplicada tarde: paga markov+confiança e descarta

O guard (`ds4.c:61707`) roda **depois** de stage chain, base logits, markov e confiança
(`prop_chain/conf/logits` ≈ 2.9 ms dos 3.1 ms de propose no retire4). Um proposal len-1 do
markov é conhecido logo após a cabeça Markov; a confiança só encurta prefixos. Cortar len-1
antes do probe de confiança pouparia o `confidence_ms` por ciclo suprimido (histórico: 7/25
blocos eram n=1).
**Recomendação:** mover o guard para imediatamente após `markov_proposal_len` known, mantendo
o registro em `no_draft`.

### A7 — BAIXO — Caminho diagnóstico `DS4_DSPARK_FAKE_ARGMAX_PROPOSAL` bypassa a supressão n=1

`ds4.c:61716-61722`: o fake argmax cria drafts len-1 **depois** do guard de supressão. Com
`DS4_DSPARK_DIRECT_COMMIT=1` + fake argmax (combinação plausível de debug), os logits n=1
envenenados voltam a ser instalados. Risco só diagnóstico, mas barato de fechar.
**Recomendação:** aplicar o mesmo guard ao ramo fake-argmax ou documentar a combinação como
inválida.

### A8 — BAIXO — Retenção de `g_dspark_ab_kv_before` em saídas de erro

O snapshot do probe A/B é alocado em `ds4.c:63285-63305` e liberado apenas no fluxo com
`replayed_drafts > 0` (`ds4.c:63610`). Nas saídas -1 (rollback failure, replay decode failed)
o ponteiro fica retido até o fim do processo. É uma única alocação (~87 KiB, reutilizada nos
ciclos seguintes), sem crescimento — semelhante a leak, não leak compounding.
**Recomendação:** mover free/reset para o epílogo comum da função se tocar ali novamente;
prioridade mínima.

### A9 — INFO — Embed GPU do fix de contexto: sem impacto no DSpark, churn pequeno, mas gate de memória novo em prefill grande

`metal_graph_upload_prompt_embeddings_hc` só usa GPU com `n_tokens >= 512`
(`ds4.c:27871-27887`), então o verify (n=2..5) e o replay continuam no CPU embed — o aliasing
antigo nunca afetou esses caminhos, e o novo `alloc` não pressiona memória neles. Para prefill
grande, o temporário é ~64 MB @4096 tok, alocado/liberado por chunk via span allocator — OK.
Ponto de atenção: em pressão de memória extrema, `span_alloc` falhar ⇒ `embed` retorna 0 ⇒
prefill falha (antes do fix, a view nunca falhava por alocação). Nesta máquina (88 GiB
disponíveis hoje; worker já rodou com 10.3 GiB — E5), é um novo modo de falha sob OOM,
coerente com o gate `REFUSING arena` existente, mas vale conhecer.

---

## 4. Análise estrutural: onde o DSpark está e o que fazer

1. **Correção:** ok por default (replay-safe + n=1 off + âncora RDMA). Texto validado limpo
   em E3/E5; paridade 1854/1854 re-confirmada nesta auditoria.
2. **Desempenho:** structuralmente negativo no default (A2): 6.84 vs 10.06 t/s. As rotas para
   reverter isso, em ordem de custo:
   - **E10 (barato, 1 run):** `DIRECT_COMMIT=1` + supressão n=1 + inspeção de texto (A3).
     Recupera ~0.5–0.6 t/s se limpo.
   - **Médio:** corrigir a contabilidade (A2) para que A/Bs e o scheduler econômico usem
     números verdadeiros — hoje o scheduler pausa por `measured_unprofitable` usando `saved`
     inflado, o que na prática é o que mantém o DSpark majoritariamente dormindo.
   - **Caro:** alinhar kernels batch×decode (trilha §11.3/§5.2 **redirecionada conforme A1**)
     para devolver o commit direto com segurança por construção.
3. **Higiene:** commitar a árvore. Há **805 inserções em 11 arquivos + docs/logs não
   trackeados** representando três sessões de fixes validados (UAF, F-01..04, âncora RDMA,
   replay-safe, harness). Qualquer reset/perda da árvore apaga a única cópia do estado que
   funciona — risco hoje maior que qualquer bug restante.

---

## 5. Pendências operacionais carregadas (não-bug, mas bloqueiam medições)

| Item | Estado | Referência |
|---|---|---|
| Worker suspeito de NIC RoCE travada (ou OOM no touch da arena, MemAvailable 10.3 GiB) | aguardando power-cycle pelo usuário; protocolo `ip a/ping/dmesg` no HANDOFF-24b §5.1 | E8c/E9 |
| Regra de memória `free -g ≥ 86` antes de run pesado; nunca `single --dspark` (≈87 GiB > RAM útil) | vigente; telemetry MemAvailable agora logada no bind TP | HANDOFF-08-24 |
| F2 (`DS4_GPU_ATTN_COMP_CACHE_F16`) revertido (corrompe @1300 tok independente do aliasing) | `ds4.c:14965-14982`; ganho +2–3% preservado para re-flip futuro | AUDIT-08-23 §6 |
| Hardening transporte RDMA adicional (counters PFC/ECN) | não-bloqueante | AUDIT-08-24 §10 |

---

## 6. Ordem recomendada

1. **Commitar** a árvore + docs (hoje; risco de perda).
2. **E10** no par: `DIRECT_COMMIT=1` com n=1 suprimido, TCP, texto inspecionado (A3) — decide
   se recuperamos 0.5–0.6 t/s sem tocar em kernel.
3. Corrigir telemetria `saved_ms` no modo replay (A2) — pré-requisito para qualquer A/B honesto
   e para o scheduler não dormir/basear-se em números falsos.
4. Redirecionar o harness n=1 conforme A1 (comparar construção do hidden/norm entre as vias,
   não as cadeias de KV) — mantendo o gate existente de attention (5e-4).
5. Micro-higiene: A6 (guard antes da confiança), A7 (fake argmax), A8 (free do probe).

---
*Execução desta auditoria: somente `./tests/test_vulkan_parity` (sintético, segundos, sem
modelo). Nenhum run de modelo/DSpark foi feito nesta máquina, conforme instrução do usuário.*

---

## 7. Apêndice — correções aplicadas (2026-08-25, sessão seguinte)

Todas as falhas acionáveis em código foram corrigidas nesta árvore; build Vulkan limpo,
harness **1876 checks, 0 failures** (estável ×3), binário `ds4` smoke OK.

| Achado | Correção aplicada | Local |
|---|---|---|
| A2 telemetria | `ds4_session_dspark_scheduler_note()` ganhou parâmetro `commit_kept_state`; `saved_ms` só é creditado em commits DIRETOS (estado batched mantido). No modo replay-safe `saved=0` por construção — o replay re-executa os decodes-alvo. Stats imprimem `commit=replay-safe\|direct`. Heurísticos do scheduler (low_accept/no_draft/slow_accept) preservados; break-even medido não dispara no modo replay (documentado no comentário) | `ds4.c` |
| A6 supressão n=1 | Guard movido para logo após o Markov e ANTES do probe de confiança (`suppress_len1_proposal`); ciclos len-1 deixam de pagar `confidence_ms/features`. Guard tardio mantido como defesa (prefixo confiante aparado). Probe log ganha status `len1-suppressed` | `ds4.c` |
| A7 fake argmax | WARNING one-shot quando `DS4_DSPARK_FAKE_ARGMAX_PROPOSAL` ativo: combinação com `DS4_DSPARK_DIRECT_COMMIT=1` reinstalaria logits n=1 envenenados (mecanismo E6) | `ds4.c` |
| A8 leak probe A/B | `g_dspark_ab_kv_before` liberado na entrada de cada ciclo especulativo — sem retenção após saídas de erro | `ds4.c` |
| A9 embed OOM | `metal_graph_upload_prompt_embeddings_hc`: falha do embed GPU (ex.: span_alloc sob pressão) faz fallback para CPU embed com warning one-shot, em vez de matar o prefill. Seguro: `out_hc` só é escrito pelo último dispatch e o caminho CPU sobrescreve integralmente via write ordenado (F-03) | `ds4.c` |
| A1 harness | Novo caso permanente `test_verify_n1_kv_chain_identity`: fixa (i) wrapper "fused" ≡ cadeia split norm+rope **bit-exato**, (ii) `vk_kv_fp8_store` ≡ `quantize`+`store_raw_kv_batch` na linha raw-cache **bit-exata**, (iii) round-trip FP8 in-place idêntico na linha 0. Refutação da hipótese §5.2 agora é guard executável, não só prosa | `tests/test_vulkan_parity.c` |
| A4 docs | Adendo no HANDOFF-2026-08-24b (§5.2 refutado; §5.3.1 reclassificado como higiene, não ganho) | `docs/handoffs/` |

**Não alterado de propósito:** A5 (serialização F-03 no proposer — correto; otimização só se
`propose` voltar a ser alvo), A3/E10 (experimento de cluster, requer autorização/execução no
par), commit da árvore (feito nesta sessão).

### 7.1 Nota de investigação — falso alarme e lição de método

Durante a implementação do guard A1, uma primeira versão do caso comparava os buffers
in-place `kvf`×`kvs` DEPOIS da seção de stores. Como decode muta in-place apenas a sua
linha única e o batch quantiza todas as linhas, a comparação pós-store não era
like-for-like e produziu um falso alarme ("shift de linhas", valores em grade FP8/F16)
que consumiu várias iterações de debug — incluindo probes com leitura além do buffer
escrito (stack garbage). O caso final compara a cadeia ANTES dos stores e as linhas
raw-cache (o estado que a atenção consome) DEPOIS, cada um like-for-like. Lição
registrada no comentário do teste: nunca reintroduzir comparação whole-buffer pós-store.

### 7.2 Estado pós-correção

- Paridade local: **1876 checks, 0 failures** (antes das correções: 1854/1854).
- Comportamento production default inalterado: replay-safe + n=1 off + RDMA âncora fixa.
- `DS4_DSPARK_STATS` agora reporta `saved=0` honestamente no modo default; use
  `DS4_DSPARK_DIRECT_COMMIT=1` para A/Bs de performance onde `saved` tem significado.
