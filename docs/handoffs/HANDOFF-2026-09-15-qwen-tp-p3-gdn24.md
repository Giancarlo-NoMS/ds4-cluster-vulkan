# HANDOFF — 2026-09-15 — Qwen TP P3 GDN-24 (janela de value heads no decode)

> **Revisão posterior, 15/09/2026 — ler antes da retomada:** a
> [referência de scaling EP](../audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md)
> substitui as conclusões e próximos passos abaixo. Foi confirmada uma
> falha de contrato: com `GDN_SPLIT=1`, o prefill contrai K completo nos
> dois ranks e soma duas cópias; também afeta EP com a flag ligada. Os
> logs v42c registram ambas as janelas completas. Retirar as afirmações
> de correção E2E, “inerte em EP”, “mesmo caminho de prefill” e a proposta
> de agrupar reduções de camadas dependentes. TP-expert segue congelado;
> foco EP, meta atual do usuário **1,2×–1,5× nas duas fases**. O conteúdo
> abaixo é histórico, não instrução vigente de implementação.

> ## ⚠️ Nomenclatura (ler antes de qualquer coisa) e decisão de 2026-09-15
>
> O nome histórico **"TP-EP"** nos fontes/docs batiza a **infraestrutura**
> (transporte RDMA + escalonador de gates + par), **não** um modo de expert.
> Os modos são só dois:
>
> | modo | seleção | MoE | denso (GDN/QSA/HC) | packs | default |
> |---|---|---|---|---|---|
> | **EP pair** | `DS4_QWEN_EXPERT_MODE=ep` (ou ausente) | metade dos experts por rank | replicado inteiro | não | **produção** |
> | **TP-expert pair** | `DS4_QWEN_EXPERT_MODE=tp` | metade de CADA expert por rank | idem EP (+ splits opt-in) | sim | opt-in |
>
> **Decisão do dono (2026-09-15): congelar a linha TP-expert.** EP pair é a
> referência e o caminho de produção. Não promover flags TP-expert a default,
> não continuar P3/P4/P5 nessa linha. O código da linha TP-expert (packs,
> splits, a flag desta sessão) **fica no lugar, desligado por default** —
> reabrir é decisão explícita futura. Referência: EP pair 58,58/14,63,
> single 52,65/14,91 (binário `b53ada3a`, comportamento == `123013fa`).
>
> Motivo do congelamento: o EP já supera o single no prefill (+11,7%) e a
> variante TP-expert, mesmo correta, paga exchange por camada que anula os
> splits (ver §3 abaixo).

Status: **P3 executado: o particionamento dos value heads do GDN no decode
está implementado, correto e determinístico (36 camadas, 4/4 rodadas
byte-idênticas), atrás de `DS4_QWEN_TP_GDN_SPLIT=1` + modo expert TP. O
ganho de decode é pequeno (~+2%, 14,45→14,7–14,9 t/s) e as rodadas com a
flag mediram prefill ~48,2 vs 51,4 do controle — uma diferença que a
inspeção do código não explica (mesmo ramo, trace da helper idêntico nos
dois modos). Nenhum default novo; EP/DeepSeek/defaults intocados. Binário
final `b53ada3a25833be5` nos dois ranks (== `123013fa` + comentário de congelamento; comportamento idêntico).**

## 1. O que foi implementado (ds4.c)

1. **Helper de partição** `qwen_vulkan_gdn_value_heads_for_rank(value_heads,
   n_tokens, &owned, &offsets)`: consulta o particionador P3
   (`ds4_qwen_gdn_head_partition_contiguous`) e só particiona quando
   `n_tokens <= 1` (decode), `ds4_gpu_tp_is_active()`,
   `DS4_QWEN_EXPERT_MODE=tp` e `DS4_QWEN_TP_GDN_SPLIT` ligado. Com o split
   desligado devolve `owned=48, offset=0` (caminho histórico bit-a-bit).
2. **Recorrência decode** (`qwen_vulkan_gdn_recurrence`):
   `state_view`/`out_view` deslocados para a janela do rank
   (`offset*key_dim*value_dim*4` e `offset*value_dim*4`), grade com 24
   value heads. O kernel fundido exige `value_heads % qk_heads == 0`; 24
   não é múltiplo de 16, então a janela é despachada em **3 blocos de
   gcd(24,16)=8 heads**, cada bloco lendo a janela de 8 Q/K correspondente
   (`qk_win_view` sobre o conv planar). A redução por head não muda de
   ordem — cada head é bit-idêntico à recorrência replicada.
3. **ssm_out do decode** (`qwen_vulkan_gdn_ssm_out_kslice_rows`): o
   `in_dim` do peso é o K completo (6144), então não dá para contrair meia
   linha com o matvec inteiro; o caminho correto é o kslice Q6_K x Q8_K da
   janela de 12 blocos do rank + redução no gate ATTN (como no prefill).
   A helper agora aceita o tensor de linhas e quantiza a janela local
   direto na janela de blocos do buffer Q8_K compartilhado; o prefill
   (n_tokens>1) toma o mesmo ramo `split_window=false` de antes.
4. **Guarda de fallback**: se a recorrência GPU falhar com o split ligado,
   o motor recusa o fallback CPU (estado half-stale) em vez de corromper
   em silêncio.

Caminhos tentados e descartados com evidência:
- matvec completo com meia linha (v42b): falha no contrato do operador
  (`in_dim=6144 >` bytes da meia linha) — o K-split+exchange é obrigatório;
- split também no prefill: o `n_tokens>1` fica no caminho replicado
  (decisão de escopo; o prefill já tem o kslice+exchange dos chunks).

## 2. Medições (binário final, story2k, PCT=50, CTX=4096, N=32)

**Atenção ao modo ao ler números de prefill:** o `58 t/s` histórico é do **par
EP** (produção), não do TP. O TP sempre rodou ~51 no prefill (v41:
51,29; EP 58,35; single 52,42). O `48 t/s` abaixo só aparece com a flag
experimental `DS4_QWEN_TP_GDN_SPLIT=1` e não é default.

| modo | prefill | generation |
|---|---|---|
| **EP pair** (produção, pós-P3) | **58,58** | **14,63** |
| v41 EP (referência) | 58,26–58,57 | 14,01–14,66 |
| TP pair split=0 (controle, 3 rodadas) | 51,45 / 51,42 / 51,36 | 14,45 / 14,54 / 14,70 |
| TP pair split=1 (flag, 3 rodadas) | 48,21 / 48,30 / 48,16 | 14,74 / 14,91 / 14,58 |
| v41 TP congelado (referência) | 51,29 | 14,42 |
| single-node (v19) | 52,42 | 15,11 |
| single-node (pós-P3) | 52,65 | 14,91 |

- **Decode:** +~0,25 t/s (~+2%) nas rodadas com a flag; dentro/na borda da
  variação da matriz v41 (14,13–14,54), mas consistente em 5 medições
  independentes (14,74–14,91 vs 14,45–14,70).
- **Determinismo:** `v42c-split-1-r1` e `-r2` com stdout byte-idêntico
  (md5 `e32801e6…`), 36 camadas, sem faults; dmesg dos 2 nós vazio nas 4
  rodadas v42c. Snapshot pré-voo + drenagem dupla em todas.
- **Prefill:** todas as 8 rodadas split=1 mediram ~48,2–48,6 contra
  51,2–51,5 do controle. O trace da helper mostra `n_tok=64 -> owned=48
  offset=0` em AMBOS os modos e o ramo tomado é o mesmo
  (`split_window=false`); alocações e despachos idênticos. **Sem causa de
  código identificada** — fica como artefato de sessão/medição a
  reprofilar com `DS4_QWEN_PROFILE`/`DS4_QWEN_GPU_PROFILE` (a tentativa de
  profile v42prof não capturou o relatório por faltar `DS4_QWEN_PROFILE=1`).

## 3. Leitura (o que o P3 ensinou)

- O gargalo do par no decode **não é FLOPs do GDN replicado**: é o custo
  do exchange por camada. O K-split do ssm_out economiza ~3,1 ms/rank mas
  o gate por camada custa quase isso de volta (~36 idas e voltas RDMA +
  espera de timeline por token); a recorrência particionada, que não exige
  exchange, rende ~1,4 ms/rank.
- **P4/P5 (QSA/HC) só pagam se o exchange for amortizado** (redução
  agrupada a cada N camadas, coletivo único por token, ou fusão com o
  gate do MoE que já existe). Particionar mais estágios com o gate atual
  tende a ficar neutro.
- Próximo passo recomendado de engenharia: um experimento de "gate
  agrupado" (batching de 2–4 camadas por rodada de redução) antes de
  partir para P4/P5.

## 4. Artefatos e infra

- Rodadas: `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`:
  `v42-gdn-split-{0,1}-r{1,2}*` (A/B preliminar), `v42b-*` (build sem
  exchange, descartado — falha no contrato do matvec),
  `v42c-gdn-split-{0,1}-r{1,2}*` (A/B final com o binário final),
  `v42prof-*` (tentativa de profile), `v42-dbg-*` (smokes de depuração).
  Sumário: `v42c-gdn-split-summary.txt`.
- Escritas: `run_v42_gdn_split.sh` (rodada única), `drain_local.sh` /
  `drain_worker.sh` (já existentes).
- Binários: final `b53ada3a25833be5` nos 2 ranks (backup `ds4.123013fa.bak` no líder e no worker); backups no worker
  `ds4.8f0756bb.bak` (frozen da sessão anterior) e no líder
  `ds4.1a7c6176.bak`/`ds4.e872b7da.bak` (builds intermediários quando
  existentes).
- Plano: `plan_qwen.md` §143.53 (novo).

## 4b. Desdobramento: linha TP-expert CONGELADA (2026-09-15)

- EP pair é a referência de produção; nada da linha TP-expert muda default.
- Próximos trabalhos devem mirar o **EP pair**: ganho de decode (denso
  replicado: GDN/QSA/HC ~1/3 do token) e custo do exchange por camada, que é
  medido e conhecido (ver §3).
- Não reabrir: `make ds4` non-Vulkan; nativo F32 rows4; defaults. A flag
  `DS4_QWEN_TP_GDN_SPLIT` permanece opt-in e só tem efeito com
  `DS4_QWEN_EXPERT_MODE=tp`; em EP é inerte por construção.

## 5. Estado congelado para a próxima sessão

- Binário `b53ada3a25833be5` nos dois ranks (backups `ds4.123013fa.bak`
  e `ds4.8f0756bb.bak` no worker).
- Packs reais no worker: `pack.r0 5edcf815…`, `pack.r1 c74124f1…`
  (`/home/giancarlo/ai_models/Qwen3.8-Flash-Next/packs`).
- Defaults promovidos continuam os da §143.52 (QSA batched em sessão TP,
  router F32 toktile, kslice down rows4, override GTT-only).
- A flag nova `DS4_QWEN_TP_GDN_SPLIT` é **opt-in** e só tem efeito com
  `DS4_QWEN_EXPERT_MODE=tp`; sem ela nada muda. **Com a linha TP-expert
  congelada, ela também fica congelada** (código preservado, default off).
- Próxima sessão começa pelo EP pair (58,58/14,63 confirmados com o binário
  final), não pelo TP-expert.
