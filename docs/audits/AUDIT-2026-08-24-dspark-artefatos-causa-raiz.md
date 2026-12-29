# AUDIT-2026-08-24 (sessão 2) — Artefatos DSpark: análise de causa raiz + patch diagnóstico

> **Data:** 2026-08-24 · **Base:** working tree pós-`retire4` + patch desta sessão (não commitado)
> **Estado:** crash `GPUVM` já resolvido (AUDIT-2026-08-24 §3); restam artefatos linguísticos
> esparsos (`加哥/Didžiulis/жди/emset`) no texto commitado sob `TP --dspark`. Esta sessão fez
> análise estática completa do caminho propose→verify→commit/replay e preparou o experimento
> discriminatório para o cluster (não executado ainda — requer autorização por risco de memória).

## 1. Cadeia de raciocínio que localiza o problema

Com `--temp 0`, um verificador especulativo correto garante: todo token aceito é o argmax do
alvo. Logo artefato no texto final exige um destes: (a) verificador computa logits diferentes
do decode sequencial; (b) estado pós-commit corrompido; (c) caminho TP base já diverge.

O próprio código documenta que (a) é real, três vezes:

1. `metal_graph_verify_decode2_exact` (ds4.c): *"The generic batch prefill path is fast, but it
   is not a safe substitute for autoregressive decode: small row-wise differences in HC/MoE/
   output kernels are enough to flip future greedy tokens."*
2. Verify GLM MTP (ds4.c): *"Verify MUST run in the same compact/indexed attention world the
   decode path writes: the full-KV batch branch attends over rows the indexed decode never
   populates, corrupting every prediction."* (bug real já vivido neste codebase)
3. Banner de startup: *"greedy output may differ from one-token decode due to batched
   floating-point operation order"*.

**O MTP legado verifica K=2 com o verificador EXATO (`decode2_exact`). Já o DSpark verifica
K≤5 pelo caminho batched genérico (`metal_graph_verify_suffix_tops` → `encode_layer_batch`),
exatamente o caminho declarado inseguro.** Sob TP o verify batched usa ainda mais kernels
distintos do decode (MoE por-linha no slab + `tp_batch_gate` RDMA + combine), maximizando a
divergência. No commit *direct-full* (18 dos 20 blocos aceitos no `retire4`) esse estado
batched (KV/compressor/HC das linhas do bloco + `row_logits`) é mantido e a geração segue
dele — perturbação sistemática que se acumula e flipa argmax em posições de margem baixa,
produzindo tokens raros multilíngues em texto senão coerente. Padrão observado bate: ~5
artefatos em ~256 tokens ≈ fração dos ~47 tokens commitados por spec.

Evidência adicional de consistência: bypass parcial do TP no support reduziu os artefatos de
5 tipos → 2 (propostas deixaram de ser lixo grosseiro), mas não zerou — o resíduo vem da
outra ponta (verify/commit), não do proposer. Propostas ruins geram *rejeição*, não artefato.

## 2. Suspeitos examinados e descartados nesta sessão

| Hipótese | Veredito | Evidência |
|---|---|---|
| Gates RDMA/batch corrompem silenciosamente | descartado | falha de gate → `ok=false` → abort limpo + rollback; fallback TCP completa a troca |
| Overflow em `spec_row_logits` | descartado | leitura de 1 linha `N_VOCAB` por chamada; buffer `N_VOCAB` |
| Bypass TP incompleto no support (§5 audit anterior) | improvável como causa primária residual | `stage_chain` suspende TP (`tp_world=0` + `tp_suspend_expert_sharding`), `routed_moe` tem bypass por mapa, shared expert rola full quando `tp_world!=2`, attention/matmul sem shard no Vulkan |
| `retire` com overflow/capture-CB | seguro no fluxo atual | overflow espera timeline antes de free; ≤64 retires entre drenos no fluxo DSpark; paridade 1844/1844 |
| `vocab_split` sem merge no verify | descartado | head de output é replicado nos dois ranks (`include_output` nos spans); verify computa full-vocab redundante; merge existe no eval normal e no replay |
| Rollback (`spec_frontier_restore`) incompleto | descartado | raw cache é append-only invisível acima de `n_raw`; compressor/indexer/dspark-window todos salvos/restaurados |

Controles ausentes identificados: **TP sem `--dspark` nunca teve o texto inspecionado**
(passo 4 §7 do audit anterior ficou pendente) e `--dspark-strict` desliga a especulação por
completo (serve de controle, não de fix).

## 3. Patch implementado (env-gated, default off)

`ds4.c`: `DS4_DSPARK_NO_DIRECT_COMMIT=1` — desativa os dois caminhos de commit direto
(full/partial) que mantêm estado do verificador batched; todo bloco aceito faz rollback +
replay pelos kernels exatos de decode single-token (`eval_token_raw_swa`), cuja saída já era
usada pelos partial accepts de TP e pelo modo estrito. Stats mostram o modo
(`direct_full=0 replay=N`). Sem a env, comportamento idêntico ao `retire4`.

Validação local (esta máquina, líder, sem cluster): build ok · paridade **1844/1844** ·
smoke single-GPU sem DSpark limpo e igual ao controle de ontem (9.46/7.84 t/s).

## 4. Protocolo cluster (REQUER autorização — base+support juntos)

Regra do handoff: `free -g ≥ 86` antes de cada run pesado; nunca `single --dspark`;
abortar a sessão ante qualquer `GPUVM fault`.

```sh
# E1 — controle TP sem DSpark (fecha o passo pendente §7.4)
# líder
DS4_TP_RDMA_RC=1 ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 \
  -m ds4flash.gguf --temp 0 -c 32768 -p "faca um jogo pong html js" -n 256 \
  > /tmp/e1.out 2> /tmp/e1-leader.log
# worker: comando padrão do handoff (sem --mtp)
```
```sh
# E2 — reprodução instrumentada
# líder (worker idem handoff)
DS4_TP_RDMA_RC=1 DS4_DSPARK_STATS=1 DS4_DSPARK_SPEC_LOG=1 \
  ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 \
  -m ds4flash.gguf --mtp gguf/DeepSeek-V4-Flash-DSpark-support.gguf --dspark \
  --temp 0 -c 32768 -p "faca um jogo pong html js" -n 256 \
  > /tmp/e2.out 2> /tmp/e2-leader.log

# E3 — mesmo comando de E2 + DS4_DSPARK_NO_DIRECT_COMMIT=1 (e opcional
#      DS4_DSPARK_VERIFY_TOPS_CHECK=1) → /tmp/e3.out /tmp/e3-leader.log
```

**Árvore de decisão:**
- E1 sujo ⇒ bug no caminho TP puro (fora do DSpark); corrigir lá primeiro.
- E1 limpo + E3 limpo ⇒ causa raiz confirmada = estado batched mantido no commit direto;
  decidir default (`NO_DIRECT_COMMIT` on custa ~replay dos aceitos, medir Δt/s em E3 vs E2).
- E1 limpo + E3 sujo ⇒ divergência não vem do commit direto; próximo passo = dump A/B por
  camada (`DS4_METAL_GRAPH_DUMP_TRACE`) comparando verify-batch × decode sequencial no mesmo
  bloco, mais suspeito vira poluição persistente do proposer ou restore.

## 5. Resultado do A/B TCP (2026-08-24, sessão 3) — causa raiz CONFIRMADA

Runs sobre transporte **TCP puro** (`--transport tcp`, sem RDMA — isola a classe de falha
de batch-gate RDMA da manhã):

| Run | Commit | Texto (256 tok) | Stats |
|---|---|---|---|
| E1 TP RDMA sem DSpark | — | **limpo** (controle; 10.13/10.06 t/s) | — |
| E2-TCP DSpark commit direto | batched state | **sujo** (artefatos) | observação do usuário |
| E3-TCP DSpark `NO_DIRECT_COMMIT=1` | replay exato | **limpo** | `cycles=209 proposed=48 accepted=38 (79.2%) direct_full=0 replay=22 errors=0`, gen 6.95 t/s |

Conclusão: o estado mantido pelo *direct-full commit* (KV/compressor/HC/logits escritos
pelo caminho batched de verify) diverge do decode sequencial e é a causa dos artefatos.
Replay pelos kernels exatos de decode elimina os artefatos. Custo: replay dos tokens
aceitos (~Δ −0.5 a −1 t/s vs commit direto; `net_saved` −10.0 s vs −7.3 s no retire4 RDMA).

Falhas de transporte da manhã (E2/E3 RDMA: desync de header no seq 174, `0/3 recvs` no
seq 44) são um problema separado do caminho RDMA/batch-gate sob memória apertada — não
se reproduziram sobre TCP. Fica em aberto como hardening de transporte (trilha separada).

## 6. Fix aplicado (default)

`ds4.c`: replay-commit passa a ser o **default**. Novo env `DS4_DSPARK_DIRECT_COMMIT=1`
(opt-in) restaura o comportamento legado de manter o estado batched — útil para A/Bs de
performance até que a divergência batch×decode seja alinhada kernel a kernel. Banner de
startup atualizado nos dois modos. Paridade 1844/1844 após a mudança.

Trilha de performance futura (para recuperar o commit direto com segurança): alinhar os
kernels batched de verify com os de decode sequencial (atenção mista/MoE gate/head),
validando por dump A/B por camada (`DS4_METAL_GRAPH_DUMP_TRACE`) — aí o opt-in volta a ser
seguro por construção, ou vira default de novo.

## 7. Pendências

1. Commitar este audit + patch (default seguro) junto com o material de ontem.
2. Hardening do batch gate RDMA (desync seq 174 / `0/3 recvs` sob memória apertada) — trilha separada; TCP funciona como fallback operacional.
3. Alinhar kernels batched×decode para reabilitar o commit direto sem artefatos (recupera ~0.5–1 t/s).
4. Break-even econômico do DSpark segue em aberto (STUDY-2026-08-20); medir novamente após o rebalanceamento de hardware (8700G nesta máquina).

---

## 8. Hardening transporte RDMA (sessão 4) — instrumentação da janela de decodificação

**Mapa dos três failures** (todos em *batch gates de verify* do DSpark; nunca em prefill
nem decode puro — E1 rodou 256 tok × 86 row gates limpo):

| Run | Gate falho | Posição | Sintoma (líder) |
|---|---|---|---|
| retire5 (00:22) | seq 818 = verify nº19, layer 0 | após 18 verifies OK | `timeout bulk round (0/2 recvs, send=1)` |
| E2 (10:43) | seq 174 = verify nº5, layer 1 | layer 0 do bloco OK | header lixo (`l=21300 rows=68`) |
| E3 (10:45) | seq 44 = verify nº1, layer 0 | primeiro verify | `timeout bulk round (0/3 recvs, send=1)` |

Assinatura constante: **sends do líder completam, zero chunks do peer chegam** dentro do
cap de round (5 s). Candidato primário: divergência entre ranks no estado da
`recv_window_active`/contadores na transição row-gates (decode) ↔ bulk/batch (verify),
ou chegada tardia do worker ao gate. **Gap de evidência: nenhum dos failures tem stderr
do worker** (o arquivo `worker-dspark-fixed-retire5.log` na pasta é cópia byte-idêntica
do log do líder — `cmp` confirma).

**Implementado (validado local, sem modelo):**

1. `ds4_tp.c`: telemetria `DS4_TP_GATE_TRACE=1` no caminho suspeito — entrada do batch
   gate (`window_active`, `bulk_done`), início/fim do drain (`nwr`), entrada da exchange
   (`bytes`, `direct`, `first_recvs`, âncora, janela). Simétrico nos dois ranks.
2. `ds4.c`: `MemAvailable` logado no bind TP dos dois ranks (warning alto < 8 GiB — a
   regra `free -g ≥ 86` agora deixa rastro no próprio log); wrappers de row/batch gate
   logam falha (com elapsed) e gate lento > 2 s sempre, sem env.

**Validação:** build ok · paridade 1844/1844 · `tests/test_tp_rdma_bulk` 3/3 rounds RDMA
multi-round com traces simétricos · fallback assimétrico (`DS4_TP_TEST_RDMA_FAIL=1`) OK
(peer detecta ABORT, ambos caem para TCP e completam) · `tests/test_vk_tp` FULL: row +
batch (2 rows) + big + large big (5 MiB) OK.

**Protocolo da próxima rodada no par (decide a causa):** binário novo nos DOIS nós,
`DS4_TP_GATE_TRACE=1` nos dois, **stderr do worker redirecionado a arquivo NA MÁQUINA
do worker**, mesmo comando dspark RDMA, respeitar memória entre runs. Se falhar: os
traces mostram qual rank pulou/descontou errado o drain ou chegou tarde; se passar:
acumular amostras. Interinamente, runs DSpark podem usar TCP (comprovado estável hoje).

---

## 9. E4 (sessão 5) — causa raiz do transporte ENCONTRADA e corrigida

E4 rodou com os traces. Falhou igual ao retire5 (seq 818, verify com `draft_n=2`) —
mas desta vez com **os dois lados**:

| t (s) | Líder | Worker |
|---|---|---|
| 13459.7 | entra no gate 818; **bloqueia no header handshake** | — |
| 13461.6 | header completa; post recvs; drain: bulk_done 2193→**2195 (+2!)** | chega; handshake; drain: 2193→2193 (+0); envia 2 chunks; **ok=1 em 0.507 ms** |
| 13461.7→13466.7 | exchange espera âncora 2195+2=2197 → **timeout (0/2 recvs)** | já está no gate 819 |
| ~13511+ | fallback TCP escreve header+payload no stream | lê esses bytes como header do 819 → **desync lixo** |

**Causa raiz:** corrida drain×chunks-precoces. Quando um rank chega ~2 s atrasado ao gate
(aqui: líder esperando o worker no handshake) e o outro executa o gate inteiro em 0.5 ms,
os chunks reais do peer chegam **durante o drain local** e consomem os round-0 recvs
postados pré-drain (§7.22 cumpriu seu papel na ENTREGA). O crédito de WCs BULK do drain
(AUDIT 3.5) inflava `bulk_recv_done`; a exchange, ancorada **depois** do drain, passava a
esperar completions duplicadas que nunca viriam — timeout com o dado correto já gravado
no staging (`direct=1`). O fallback assimétrico subsequente corrompia o stream (o desync
lixo do E2 é este mesmo mecanismo um passo depois).

Por que não pegamos antes: no harness local os ranks entram em lockstep (janela da corrida
~µs); no produção o skew de chegada é de segundos. O seq 818 idêntico ao retire5 indica
que o gatilho é determinístico no fluxo dspark (posição/número de verifies), não aleatório.

**Fix (`ds4_tp.c`):** a âncora da exchange passa a ser capturada **antes de
`post_first_recvs`** e thread através de `tp_rdma_big_gate_exchange(..., recv_anchor_base,
deadline)` nos dois call sites (batch + big). Com a âncora pré-post, os chunks precoces
contam como as próprias completions do round-0 → sucesso imediato, dado já no lugar
(`direct`). O crédito do drain permanece (3.5 intacto para o cenário run-6).

**Validação:** build ok · paridade 1844/1844 · `test_tp_rdma_bulk` 3/3 ×5 repetições ·
fallback assimétrico OK · `test_vk_tp` FULL (row/batch/big/5 MiB) OK.

**Próximo:** re-run do par RDMA com dspark (binário novo nos dois nós) para confirmar o
fix em produção; traces podem ficar ligados sem custo relevante.

---

## 10. E5 (sessão 6) — hardening RDMA CONFIRMADO em produção

209 ciclos / 256 tokens, ambos os ranks até o fim (`tp worker: leader finished`).
Zero falhas de transporte nos dois lados (~22 mil gates). Stats idênticos ao E3-TCP:
proposed=48, accepted=38 (**79.2%**), 22 blocos via replay seguro, gen **6.84 t/s** RDMA
(vs 6.95 TCP — empate técnico; o commit direto antigo dava 7.47, a diferença ~0.5–0.6 t/s
é exatamente o custo do replay seguro que o item 2 mira recuperar). Novo log de memória:
worker iniciou com apenas **10.3 GiB MemAvailable** — confirma a correlação pressão de
memória ↔ instabilidade matinal.

**Item 1 encerrado.** Restam só commits e os counters PFC/ECN da rede (não-bloqueante).

---

## 11. Item 2 — reabilitar o commit direto (A/B batched vs sequencial)

Objetivo: medir se o verificador batched diverge do decode sequencial e localizar onde.

**Fase 1 implementada (`DS4_DSPARK_VERIFY_AB=1`, diagnóstico, default off):** para cada
bloco full-match, compara em-processo (a) logits da última linha do verify **batched** vs
os do **replay sequencial** do mesmo bloco no mesmo estado (argmax igual? maxdiff/l2?),
e (b) a cada passo do replay, argmax sequencial vs o próximo draft que o batched aceitou
— mismatch aqui É o mecanismo do artefato, contado como `A/B MID`.

Árvore de decisão da fase 1 (uma run RDMA basta):
- Tudo `MATCH` com maxdiff ~1e-5..1e-4 → divergência é ordem-FP benigna → soak test com
  `DS4_DSPARK_DIRECT_COMMIT=1`; texto limpo ⇒ default volta a ser commit direto.
- `A/B MID`/`argmax=DIFF` presentes → divergência real → fase 2: dump por camada
  (`DS4_METAL_GRAPH_DUMP_TRACE`+prefix por via: setenv antes de verify/replay) e diff
  offline para achar a primeira camada/kernel divergente. Suspeito inicial da leitura
  estática: fusões ativas só com `n_tokens>1` (`fuse_hc_norm`) — mas prefill também as
  usa com texto limpo, então a hipótese precisa do dado.

### 11.1 E6 (fase 1 executada) — resultado: divergência exclusiva de n=1, massiva

| n do bloco | argmax(batched) == argmax(sequencial)? |
|---|---|
| n=1 | **0/14 MATCH — 100% DIFF, maxdiff 33–52, l2 ≈ 2300** |
| n=2 | 9/9 MATCH |
| n=3 | 6/6 MATCH |
| n=4 | 1/1 MATCH |
| n=5 | 4/4 MATCH |
| mid-blocks (n≥2) | 8/9 MATCH |

**Mecanismo do artefato fechado:** no commit direto, cada bloco n=1 instalava os logits
batched envenenados como `s->logits`; o próximo token saía dessa distribuição → artefato.
(n=1 era o bloco mais comum ⇒ ~5 artefatos/256 tokens.) No modo replay-safe o texto é
clean porque quem commita é sempre o decode sequencial — os resultados batched de n=1
são descartados (trabalho puro perdido, aliás). A divergência é determinística (14/14),
não corrida — algum caminho do verify batched trata `n_tokens==1` de forma materialmente
diferente. A teoria da fusão HC caiu: para n=1 o caminho batched usa os MESMOS kernels
não-fundidos do decode.

### 11.3 Reversão da fase 2b e novo caminho de investigação

A abordagem de dumps no caminho quente do TP provou-se inviável (E8: prefill morto por
desync de command buffer; E8b: segfault por UAF de views enfileiradas; E8c/E9:
instabilidade na conexão do par). **Toda a maquinaria AB=2 foi removida** — as funções
de dump voltaram ao estado original.

**O que permanece (tudo validado em produção):** default replay-safe · opt-in
`DS4_DSPARK_DIRECT_COMMIT=1` · fix de âncora RDMA (E5 limpo) · telemetria de
MemAvailable/gates lentos · diagnóstico A/B nível 1 (`DS4_DSPARK_VERIFY_AB=1`, leituras
puras, E6/E7) · **supressão de propostas n=1** (novo default: elimina a única fonte
conhecida de artefatos e o trabalho morto do verify n=1).

**Novo caminho para o bug do batch n=1 — sem cluster:** estender o harness de paridade
local (sintético, sem modelo — mesmo molde das 1844 checks) com um caso composto que
execute a sequência de kernels do bloco n=1 pelas DUAS vias sobre os mesmos tensores
sintéticos e compare. Iteração local, segura, sem tocar no par. O caso n≥2 já bate
(20/20 no E6), então o diff sintético n=1 deve expor o kernel culpado diretamente.

---

## 12. Sessão local — paridade sintética reproduz e confina o problema

Novo caso permanente no harness (`tests/test_vulkan_parity.c`,
`test_verify_n1_vs_decode`): mesmo estado sintético (raw ring + comp f16 + sinks),
todos os kernels de atenção de produção com 1 token:

| Comparação | maxdiff |
|---|---|
| `attention_decode_heads` (decode seq.) vs `…_mixed_batch_heads` n=1 (verify) | **7.5e-08** |
| decode vs `…_indexed_mixed_batch` com top-k identidade (caminho real do decode) | **7.5e-08** |
| mixed_batch n=2 row0 vs decode | 7.8e-03 |

**Conclusões:** (1) os kernels de atenção concordam em n=1 sob estado consistente — o
problema de produção NÃO está neles; (2) há ruído de redução ~8e-3 entre lançamentos
batched multi-row e single-row (nível de heads) — explica o maxdiff 0.2–1.7 dos blocos
n≥2 no E6 sem flipar argmax na maioria dos casos; (3) o modo ZEROS que reproduzi com
estado inconsistente (query "atrás" da própria história) é a assinatura do falha
catastrófica — a divergência de produção 14/14 com maxdiff 33–52 exige que a produção
alimente o kernel com estado diferente entre as vias.

**Suspeito primário (estático, a confirmar no harness):** a cadeia de escrita da KV é
diferente entre as vias no Vulkan — verify-batch: `matmul(attn_kv)` →
`dsv4_qkv_rms_norm_rows` (norm separada) → `rope_tail` → `quantize` →
`store_raw_kv_batch`; decode sequencial: `matmul` → `dsv4_qkv_rms_norm_rows_kv_rope`
(norm+rope FUNDIDOS, default ON via `DS4_CUDA_QKV_KV_ROPE_FUSE`) → `quantize` →
`store`. E7 mediu a KV da layer 0 divergindo (worst ≈8.9) exatamente como essa
assimetria preveria. O próximo passo local é estender o harness com a comparação das
duas cadeias de KV sobre entrada sintética idêntica e, confirmado o diff, decidir qual
cadeia é a referência e alinhar a outra.

### 11.2 E7 (fase 2a executada) — a KV do batch n=1 já nasce errada na layer 0

`A/B KV: layers_diff=43/43 first=0 worst_maxdiff≈6.3–9.4` em todos os 11 ciclos n=1.
A linha de KV crua escrita pelo verify batched difere da sequencial **desde a layer 0** —
o bug está no estágio de atenção/KV do caminho batched quando `n_tokens==1`, não em
processamento posterior. (Calibração do E6: mesmo os MATCH têm maxdiff 0.2–1.7 nos
logits — o batched diverge sempre; n≥2 só sobrevive ao argmax.)

**Fase 2b implementada (`DS4_DSPARK_VERIFY_AB=2` + `DS4_DSPARK_VERIFY_AB_POS=<pos>`):**
dump por tensor nomeado das DUAS vias num único run, sem colisão: um gate de fase no
`metal_graph_debug_dump_tensor` sufixa os arquivos com `.batch`/`.seq`. Rodar com
`DS4_METAL_GRAPH_DUMP_PREFIX=/tmp/ab` e `DS4_DSPARK_VERIFY_AB_POS` = uma posição n=1 que
deu DIFF (ex.: 31 no E7). Diff offline ordenando por estágio do pipeline localiza o
primeiro kernel divergente (hc_attn_pre → KVcur → attn_out → ffn_moe_out → …). Overhead:
syncs extras só dentro do ciclo alvo (~centenas de ms/camada, longe dos deadlines de gate).

---
*Antecessores: `AUDIT-2026-08-24-dspark-vulkan-retire-artifacts.md`, `HANDOFF-2026-08-24-dspark-artifacts.md`, `AUDIT-2026-08-23-vulkan-long-context-degeneration.md`.*
