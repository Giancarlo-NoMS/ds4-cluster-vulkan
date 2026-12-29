# HANDOFF — 2026-09-15/16 — E0/E1: correção do contrato GDN, manifesto efetivo, matriz single×EP e perfil EP

Status: **E0 executado (correção do contrato GDN + manifesto efetivo + matriz
single×EP contemporânea) e E1 iniciado (perfil EP por estágio emitido; custo
exposto por fase ainda não isolado). Direção: escala EP, meta 1,2×–1,5× em
prefill e geração. TP-expert congelado. Binário final `fc52fcc24e12be82` nos
2 ranks.**

## 1. E0-2 — contrato GDN corrigido (REFERENCE §4.1)

**Bug confirmado e corrigido.** `qwen_vulkan_tp_gdn_split_enabled` aceitava
`n_tokens >= 2`, mas a helper de value heads devolve a linha CHEIA para M≥2;
o kslice então contraía K=[0,6144) nos dois ranks e o exchange somava duas
cópias completas (2× a projeção). Afetava **prefill do EP com a flag ligada**,
não só TP-expert — a minha afirmação anterior de "inerte no EP" estava
errada, como a referência apontou.

Correção (ds4.c): o predicado agora exige `n_tokens == 1` **e**
`ds4_tp_qwen_expert_tp_requested()`. O split denso só existe onde é uma
partição real (decode com partição de value heads ativa); o prefill fica
replicado, sem gate denso adicional (REFERENCE §8 E4c).

**Verificação em produção** (`v45-e0-contract-ep-split1-r1`, EP com
`GDN_SPLIT=1` — a combinação que antes duplicava o prefill):
- prefill **58,36** / gen 14,42 — igual ao baseline EP (58,3–58,7);
- nenhuma linha "GDN ssm_out split active" nem "partial exchange failed" nos
  dois ranks;
- a linha efetiva do engine reporta `gdn_split=1` (pedido) e
  `expert_mode=ep`; o caminho denso não é tomado.

## 2. E0-3 — manifesto efetivo do engine (REFERENCE §4.6)

- EP pair: linha resolvida emitida no `ds4_engine_tp_bind` com
  `expert_mode=ep ... gdn_split=<pedido> attn_split=<pedido>
  arena_substitutes_experts=0`, atrás de `DS4_QWEN_EFFECTIVE_TRACE=1`.
- Single: linha emitida na validação de política Vulkan com
  `expert_mode=single`, mesmas chaves, também sob a env.
- Mesmo rótulo `Qwen TP effective:` nos três casos → o append R07 do
  `run_with_monitor.sh` captura sem mudança de harness.
- Exemplo EP (v45): `expert_mode=ep dense_mode=replicated hc_mode=replicated
  shared_split=0 vocab_split=0 gdn_split=1 attn_split=0 fast_rows=64
  fast_ring=4 arena_substitutes_experts=0`.
- Limitação: `gdn_split` é o **pedido** (o valor resolvido é por fase e exige
  o scratch de decode); documentado no próprio código.

## 3. E0-5 — matriz single×EP contemporânea (`v45-e0-matrix`)

10/10 rc=0, zero faults, dmesg limpo nos 2 nós, 32 tokens nos dois modos,
snapshot pré-voo + drenagem dupla por rodada, ordem balanceada (par ímpar
single→EP, par par EP→single). Mesmo binário, mesma política GTT-only, mesmo
workload (story2k, CTX=4096, N=32).

| modo | prefill (5 rodadas) | geração (5 rodadas) |
|---|---|---|
| single | 52,46 / 52,56 / 52,56 / 52,54 / 52,57 (mediana **52,56**) | 15,00 / 15,00 / 15,03 / 14,99 / 15,05 (mediana **15,00**) |
| EP | 58,39 / 58,30 / 58,74 / 58,39 / 58,47 (mediana **58,39**) | 14,61 / 14,29 / 14,65 / 14,59 / 14,48 (mediana **14,59**) |

**Razões pareadas (mediana):** prefill **1,112×** (1,109–1,118);
geração **0,973×** (0,953–0,975). Latência de decode: EP 68,54 ms/token vs
single 66,67 ms/token → **déficit de 1,87 ms/token** para superar o single
e **12,5 ms/token** para o alvo 1,2× (17,89 t/s).

Isto qualifica a conclusão do handoff P3: o par **ganha prefill e perde
decode**; o "quase empate" de 0,981× anterior era contra um single medido em
outra condição. Não há vencedor de decode a celebrar.

## 4. E1 — perfil do EP atual (`v46-e1-ep-profile`)

Perfil emitido com `DS4_QWEN_PROFILE=1 DS4_QWEN_GPU_PROFILE=1` (a falha
anterior era a env faltando). Rodada: 58,43/14,40, rc=0.

**Estágios por token no EP (mediana; 31 tokens perfilados):**

| região | EP v46 (ms/token) | single v34 (referência antiga) |
|---|---:|---:|
| `moe` (wall do estágio) | **31,91** | 14,18 |
| `attn_gdn` | **16,35** | 7,46 |
| `attn_qsa` | 4,19 | 1,85 |
| `hc_ffn` / `hc_attn` / `hc_combine_attn` | 3,36 / 3,29 / 3,07 | 1,52 / 1,56 / 1,37 |
| total/token (perfil ligado) | 70,23 (p95 78,91) | 101,66* |
| dispatch/token | 2781 | 2517 |

\* v34 medido em condição/build antigos: ordem de grandeza, não A/B.

**Kernels × wall no EP:** a tabela de estágios GPU do run dá `batch_moe`
(GPU) ≈ 581 ms somados em 48 camadas para prefill+decode; o wall do estágio
MoE no decode é 31,9 ms/token. Os kernels locais do MoE são ≈metade do
single, mas o **wall é ~2,2× o single** → o excedente é espera/comunicação
**exposta** (ou submissão/merge), não compute. Essa é a rubrica a atacar
para o 1,2×.

**Limites da medição (não repetir os erros do P3):**
- A soma de kernels do relatório agregado **não separa prefill de decode**;
  não usar 581/48 como custo por token.
- O trace `DS4_QWEN_TP_EP_TRACE` mede apenas o tempo de **gravação no host**
  (router 0,001 / expert 0,006 / exchange 0,002 ms): as submissões são
  assíncronas e a espera não aparece ali. Rodado em `v47-e1-ep-trace-r1`
  (58,46/16,02 em N=8; N=8 não é comparável a N=32).
- `%sum` mistura escopos aninhados (moe inclui down/gate_up/router; hc inclui
  up/down). Não somar pais e filhos.
- Falta medir, por rank e camada: submit→chegada da GPU, service thread,
  staging, envio/recepção, espera do peer, merge e início do consumidor.
  O timeline/T0–T19 existe; é preciso expor os intervalos por token.

## 5. E1 fechado — orçamento medido do decode EP (2026-09-16)

Rodadas adicionais: `v48-*` (RDMA×TCP com perfil), `v49/v50/v51-*` (kernels),
`v52` (PROFILE_SPLIT, falhou — ver limites).

**Métricas consolidadas do decode no EP (N=32 salvo indicado):**

| grandeza | valor medido | fonte |
|---|---|---|
| wall/token | 68,54 ms (dos t/s) | matriz v45 |
| wall/token com perfil | 70,03 ms mediana, 68,82 min | v48 rdma, N=8 |
| wall da etapa `moe` | 25,2 ms mediana, p95 30,9 | v46 (com GPU_PROFILE) |
| gravação da etapa `moe` | 0,85 ms (960 dispatch) | v48 (sem GPU_PROFILE) |
| kernels GPU somados | ≈985 ms no run inteiro (5037 pares) | v50 |
| déficit vs single | **+1,87 ms/token** | matriz v45 |
| RDMA vs TCP (N=8) | RDMA 15,89 t/s vs TCP 15,26 (≈0,6 ms/token) | v48 |

**Leitura fechada:**
1. O `moe` do EP tem kernels locais rápidos (~metade do single), mas a
   etapa wall fica 25,2 ms/token (p95 30,9): quase todo o tempo da etapa é
   espera de sincronização, não compute — o número de gravação (0,85 ms)
   confirma que o custo não está no host de comando.
2. O déficit real contra o single é **+1,87 ms/token** (não 12 ms). Desse,
   uma parte é transporte: trocar RDMA por TCP piora ≈0,6 ms/token no
   decode e ~3,6% no prefill. Ou seja, o transporte atual já é bom e **não
   há 12 ms de rede escondidos**: o 1,2× exige recuperar compute denso
   dividido (E4c) ou reduzir as esperas de gate/merge, não "consertar a
   rede".
3. A hipótese de orçamento do E4c (QKV ~2,2 + Z ~2 + recorrência ~1,4 +
   ssm_out ~3,1 ≈ 8,7 ms antes de comunicação) continua sendo a rota com
   magnitude para pagar o 1,2×, e o teto superior de comunicação é baixo
   (uma única redução FFN/densa por camada já existe; +1 gate denso por
   camada em decode custou ~1 ms/token no P3).

**Limites de medição (não reutilizar como verdade):**
- O total de kernels do relatório agregado **não separa** prefill/decode: o
  N=8 e o N=40 deram 986/982 ms com o mesmo `closed=5037` — o pool de
  timestamps "recicla" a janela e o total não é aditivo por token.
- `DS4_QWEN_PROFILE_SPLIT=1` (isolamento por estágio) **quebra o prefill EP**
  (`tp: worker prefill sync failed`); é modo diagnóstico incompatível com a
  cadeia batch atual. Não usar para medir.
- `DS4_QWEN_GPU_PROFILE=1` sozinho agora emite a tabela no teardown
  (correção `31cf3e7c`); antes, só com `DS4_QWEN_PROFILE=1`, e aí o
  readback do query pool por token **infla o wall** (v46: 25,2 ms de `moe`
  contra 0,85 ms reais de gravação).
- Continua faltando a espera exposta **por gate/rank** (submit→peer→merge).
  Com o déficit medido de 1,87 ms/token, essa instrumentação fina deve
  mirar os ~2 ms de sincronização, não uma rubrica de 12 ms.

## 5b. Próximo (E2)

1. **E2a shared split** (`DS4_QWEN_TP_SHARED_SPLIT=1` em EP): requalificar
   com a matriz; é independente e remove um gate dense por camada.
2. **E2b EP local/balanceamento**: distribuição de escolhas por rank no
   decode (0–10 selecionados), skew por camada; sentinelas remotas.
3. **E4b head de vocabulário** (opt-in existente): requalificar em EP.
4. **E4c GDN completo por heads sobre EP** só com orçamento medido da
   ilha (a rota com magnitude para 1,2×).
5. Não reabrir TP-expert (§9 da referência); não adiar reduções entre
   camadas dependentes; não dividir por dois como remendo.

## 6. Artefatos

- Contrato/manifesto: `v45-e0-contract-ep-split1-r1*`.
- Matriz: `v45-e0-{single,ep}-r{1..5}*`, sumário
  `v45-e0-matrix-summary.txt`, script `run_e0_matrix.sh`.
- Perfil: `v46-e1-ep-profile*`, script `run_e1_profile.sh`; trace de fase
  `v47-e1-ep-trace-r1*`.
- Binário final `fc52fcc24e12be82` nos 2 ranks (fallback do contrato:
  `ds4.db8bdb79.bak` no líder).
- Plano: `plan_qwen.md` §143.55 (referência) — atualizar com esta seção
  num próximo toque.

---

# E2a — shared split requalificado e promovido (2026-09-16)

## Veredito

**Promovido como nova base EP** (default; TP-expert segue congelado e o
override `DS4_QWEN_TP_SHARED_SPLIT=0` restaura o shared replicado nos dois
ranks). Binário `e8a37d5f933473e9` nos 2 ranks.

## 1. Validação da cadeia completa (EP, `DS4_QWEN_TP_SHARED_SPLIT=1`)

- Par rc=0, 32 tokens `limit token=none`; split ativo nos 2 ranks e nos 2
  caminhos (batch e token), janelas 0..320 / 320..640.
- **Determinismo:** 2 rodadas com stdout byte-idêntico (`fe531f40…` também
  bate com o histórico de 13/09 sob chunk64; o EOG precoce do story1k da
  época não se repete no build atual).
- **Logits (prefixo fixo, 1º token pós-prefill):** top-1 **321** nos dois
  modos; margem top1−top2 2,350 (control) vs 1,598 (shared); Δlogits médio
  0,35 / máx 2,50. Top-1 estável, margem comprimida.
- **Checksums por camada** (hook novo `DS4_QWEN_VALIDATE_MOE_CKSUM=1`,
  kind=4 no ring do `ATTN_TRACE_CKSUM`): FNV difere já no layer 0
  (rel_sum=0), com rel_sumsq ~4e-3 na mediana por camada no prefill.
- **Mecanismo da diferença (não é erro de soma):** o caminho full do
  shared usa WMMA F16 (peso Q8_0 dequantizado para F16 + ativação F16); o
  split usa o kslice Q8_0 com ativação quantizada em Q8_0. É contrato de
  precisão do kernel (1e-3 relativo), no mesmo patamar dos testes de ilha
  compact-vs-full (1,46e-7 de soma) — a soma dos parciais está correta; a
  cascata de 48 camadas amplifica a perturbação, como já ocorre entre
  EP/single e nas reassociações aceitas (P3).
- **Parada/qualidade:** 3/3 control e 3/3 shared com `generated=32`
  `limit/none`; sem EOG precoce, sem repetição anômala nova.

## 2. A/B intercalado single / EP-control / EP+shared (mesmo build, 3 rounds)

| arm | prefill (t/s) | geração (t/s) |
|---|---|---|
| single | 52,58 / 52,62 / 52,55 (m **52,58**) | 14,93 / 15,08 / 14,93 (m **14,93**) |
| EP control | 58,38 / 58,76 / 58,40 (m **58,40**) | 14,59 / 14,45 / 14,40 (m **14,45**) |
| EP+shared | 59,55 / 59,32 / 59,19 (m **59,32**) | 14,58 / 14,54 / 14,28 (m **14,54**) |

- **shared/control: +1,35% prefill** (1,0095–1,0200, 3/3 positivas),
  **−0,07% geração** (neutro; 0,9917–1,0062).
- EP/single segue 1,111× prefill e 0,978× geração; o shared não muda a
  conclusão de decode (o denso replicado continua o alvo).
- Ordem rotacionada por rodada; drenagem dupla + snapshot por rodada;
  dmesg limpo nas 9 rodadas.

## 3. Reprofile (E1) do novo default

`v56-e2a-profile` (EP com o default promovido, N=32): prefill 59,08 /
geração 14,49; kernels do run: `batch_moe` 393,1 ms vs 397,5 ms do controle
E1 — coerente com o ganho pequeno (o shared split troca o down WMMA pelo
kslice Q8_0 meia-largura e dobra o trabalho de gate/up; o saldo é modesto).

## 4. Limitações registradas

- O ganho é pequeno (+1,35% prefill) e o custo de precisão é real
  (F16→Q8_0 no down do shared). Não vender como "exato".
- A margem top-1/top-2 caiu no prefixo fixo (2,35→1,60) sem mudar o top-1;
  monitorar em prompts diversos antes de tratar como neutro.
- N=32 é sensível a warmup; o próximo passo de medição (E4b/E4c) deve usar
  N maior com p50/p95 por token.

## 5. Próximo

E2b **só se** o perfil mostrar skew persistente entre ranks (a medição por
camada/token de quantos dos 10 experts caem em cada rank, max(rank) de
compute e espera no gate ainda não foi feita). Depois: vocab split (E4b) e
ilha do GDN completo por heads sobre EP (E4c), sem retomar TP-expert.

---

# E4b — vocab split promovido; E2b fechado (2026-09-16)

## E4b: medições (mesmo build, mesma política de memória)

| braço | prefill | geração | p50/token (N=64, perfil) | p95 |
|---|---|---|---|---|
| single | 52,58 / 52,55 | 14,75 / 14,81 | — | — |
| EP+shared control | 59,31 / 59,35 | 14,19 / 14,35 | 69,97 / 69,46 ms | 77,2–79,2 ms |
| EP+shared+vocab | 59,24 / 59,26 | **14,55 / 14,68** | **68,16 / 67,98 ms** | 75,7–77,6 ms |

- **vocab/control geração +2,4%** (1,0230–1,0254); prefill −0,1%.
- **Fidelidade (greedy):** stdout byte-idêntico ao control (`b093c50e…`).
- **Sampling:** `--temp 1` com o fetch lazy de logits byte-idêntico ao
  control (`ad89f0d7…`) — o caminho de sampling/logprobs funciona no split.
- **Determinismo:** vocab 2/2 idêntico em N=128; 4/4 considerando
  greedy+sampling. O flake de 13/09 (1/6–1/8 sob o transporte antigo) não
  reproduz no build atual.
- **Troca do argmax (decode):** mediana **20,3 µs**, p95 74 µs, máx 252 µs
  (0,03% do token) — 8 bytes por rank, nenhuma coletiva nova.
- **Promoção:** `DS4_QWEN_TP_VOCAB_SPLIT` default **1** em EP
  (`=0` rollback simétrico). Binário `dad56072b1cee451` (com a mudança do
  default) nos 2 ranks.

**Novo baseline EP+shared+vocab:** prefill 59,30 / geração 15,08 (verificação
`v61-e4b-default-r1`), contra single 52,56/14,78 → **1,129× prefill e 0,989×
geração** (antes do E4b a geração era 0,978×). A geração ainda não supera o
single por margem clara; o restante é o denso replicado (E4c).

## E2b: diagnóstico leve e fechamento

- `DS4_QWEN_MOE_ANALYSIS=1` adicionado ao caminho de análise existente
  (prefill): 1536 pares layer×chunk; hits por rank mediana **310/326** de
  640 (2,5% off-center, ruído), `max|r0−r1|=238` em camadas isoladas sem
  correlação persistente.
- O decode não emite o analysis (só o batch path). Medição de skew por
  token no decode fica como diagnóstico futuro, piggybacked numa rodada já
  necessária.
- **Decisão: fechar E2b sem alterar ownership** — não há evidência de skew
  persistente correlacionado com espera.

## Instrumentação adicionada (útil para os próximos passos)

- `DS4_QWEN_TP_VOCAB_XCHG_TRACE=1`: custo da troca do argmax no decode por
  token (média acumulada).
- `DS4_QWEN_VALIDATE_MOE_CKSUM=1`: checksum por camada do FFN combinado
  (kind=4 no ring do `ATTN_TRACE_CKSUM`), usado no E2a.
- `DS4_QWEN_LOGIT_DUMP`: dump dos logits completos (só no caminho sem split;
  a tentativa de forçar o fetch lazy no prefill dessincroniza o protocolo —
  documentado no código).
- `DS4_QWEN_GPU_PROFILE` sozinho emite a tabela coarse no teardown.

## Próximo: ilha E4c (GDN completo por heads sobre EP)

Ver `plan_qwen.md` §143.59 (fim): a ilha deve provar, em formas reais,
`C_full` vs `max(C_half_rank)+G_exposto` para QKV (Q/K replicados, V
dividido), controles Z/alpha/beta, recorrência com estado dividido e
ssm_out local + reconstrução uma vez antes do HC combine. Pré-requisito:
separar ownership de `expert_mode=tp`. Prefill permanece replicado sem
gate denso. TP-expert não retoma.

---

# E4c — ilha do GDN completo por heads sobre EP+shared+vocab (2026-09-16)

## Mudança de código

- `DS4_QWEN_DENSE_GDN_SPLIT=1`: knob dedicado que ativa o split denso do
  GDN no decode **sem** exigir `DS4_QWEN_EXPERT_MODE=tp` (expert mode segue
  EP). A flag legada `DS4_QWEN_TP_GDN_SPLIT` continua funcionando dentro do
  expert-TP. Prefill fora por construção (`n_tokens != 1`), sem gate denso
  adicional. Default off; nenhum default alterado.
- Binário da ilha: `01be2e1325082e5b` (2 ranks).

## Orçamento medido (kernels GPU por token, 36 camadas, N=32)

| estágio | control | dense split | Δ |
|---|---:|---:|---:|
| qkv | 7,41 ms | 7,40 ms | 0 (Q/K replicados; V não dividido) |
| control | 4,10 | 4,07 | 0 |
| recurrence | 3,42 | **1,19** | **−2,23** |
| ssm_out | 6,13 | **9,51** | **+3,38** |
| **total do bloco** | **21,06** | **22,17** | **+1,11 ms/token** |

- Wall/token: control p50 68,44 ms; dense 69,26 ms (+0,8 ms), coerente com
  os kernels; generation 14,88 → 14,77 t/s.
- A rodada dense completou 32 tokens (`limit`), split ativo nos 2 ranks
  ("24/48 value heads, window 0..3072"), dmesg limpo, sem falha de exchange.

**Causa do veredito:** o kslice local do ssm_out + a redução única custam
mais do que a recorrência dividida economiza — a redução por camada não se
paga nestas shapes (mesma conclusão do P3, agora medida no EP com o default
promovido).

**Decisão (critério do dono): parar antes de integrar 36 camadas.** Não há
margem clara. Knob mantido como diagnóstico opt-in; nenhuma layer integrada.

**Hipótese remanescente (não é próximo passo):** "recurrence-only" (estado
por head, saída completa reconstruída por um exchange próprio) economiza
2,23 ms de kernel e pagaria ~1 gate denso extra/layer. Fica registrada para
uma medição dedicada futura; requer desenho próprio do exchange da saída
completa.
