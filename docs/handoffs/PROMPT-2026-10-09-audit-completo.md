# Retomada — COMPLETAR O AUDIT-2026-10-07 (execução contínua, 2026-10-09)

**Objetivo expresso do usuário: completar TODAS as campanhas do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
(§8), sem parar entre tarefas.**

Primeiro passo: ler `docs/handoffs/RESUME.md`, rodar
`scripts/pi-resume.sh`, ler `docs/AGENT.md` e o **§10 do audit**
(status completo: feito/falta) + os handoffs/planos citados nele.
Estado no fechamento desta sessão: binário `db491c703bfa409c` L+W,
default com T4 e M1 Q8_K promovidos, escala inteira Q4 batch promovida,
split GDN etapa 1 opt-in; nada commitado; ambos os ranks drenados.

## ORDEM DE TRABALHO (expressa: seguir direto, sem esperar o usuário)

**Protocolo obrigatório**: ao terminar CADA tarefa, documente antes de
seguir: (a) criar/atualizar o handoff ou artefato da campanha em
`docs/audits/artifacts/…`; (b) atualizar o §10 do audit (estado,
resultado, evidência, o que falta); (c) atualizar `RESUME.md` e o bullet
correspondente no `AGENT.md`.  Feito isso, **parta imediatamente para a
próxima tarefa** da lista.  Não pare para pedir confirmação entre
tarefas.  Ao final de todas, escreva o **resumo final consolidado** de
tudo o que foi feito (no §10, no RESUME e na resposta final).

### T1 — #3 etapa 2: QKV/control/conv row-split por heads (decode e prefill)

Maior ganho restante.  Base: `PLAN-2026-10-08-qwen-heads-split.md`,
`docs/audits/artifacts/qwen-gdn-split-20261008/stage1.txt` (etapa 1:
ssm_out Q8_0 + 4 fixes de geometria; split opt-in
`DS4_QWEN_DENSE_GDN_SPLIT=1`).
- Cada rank computa as linhas/janelas das suas 24/48 value heads nas
  projeções QKV e control (z/alpha/beta) com row-offset, e o conv por
  heads; o frontend replicado deixa de ser usado para o compute não
  dividido.
- Reutilizar o gate ATTN já validado (mesmo slot do ssm_out; uma camada
  tem GDN **ou** QSA).
- Qualificar: mesma-classe da etapa 1 (ON×ON determinístico, OFF×ON
  16/16 com near-tie/drift documentado) e A/B no par (decode gen 32 e
  prefill M64).
- Alvo do audit: ~metade do GDN (45,3 ms/token W + 23,6 L; 1121,6
  ms/M64 W + 297,9 L), descontado o gate — **~10–13 ms/token**.
- Se o ganho e a trajetória qualificarem: promover a default (kill
  switch) e atualizar §10.
- **Condição de parada**: se ficar claro que o row-split do prefill
  (batch) exige refactor profundo (estados/rollback), entregue o decode
  qualificado + a análise e siga para T2 (não travar a campanha).

### T2 — #3 etapa 3: QSA 12/24 query heads + 1/2 KV heads

- Indexer global preservado; KV cache local; projeções row-split;
  atenção por head; output K-slice + o mesmo gate ATTN.
- Teto: QSA 288 ms/M64 W + 74,7 L (prefill) e ~6,2/15,3 ms/token
  (decode L/W no perfil do audit).
- Qualificação como T1.

### T3 — #3 etapa 4: qualificação final e promoção do GDN/QSA split

- A/B E2E no par (decode e prefill), trajetória/digest same-arm
  (a flake de digest COMMON-RISK exige repetições e registro por
  assinatura), kill switch e documentação.
- Se não qualificar, registrar o motivo e manter opt-in.

### T4 — #6 Qwen PF router F32 token-tile

- Protótipo de mecanismo com oráculo antes de integrar (reuso de weights
  F32 entre 4–16 tokens, fronteira host logits/top-k/readback e ordem
  preservadas).
- Alvo do audit: ~139 ms/M64 L → provável **50–90 ms/M64** (2,5–6% E2E
  ref); risco alto de ties/digest.
- Paridade de ties + A/B PF; promover só se ganhar e não piorar digest.

### T5 — #4 restante: metadata words, NR4/T4, T8 condicional

- Pack de scales/min em words no Q4_K batch; NR4/T4 (pair/down hoje
  NR8) guiado por ISA/occupancy; T8 **só** se não perder occupancy e
  respeitar as rotas.
- Medir com o bench Q4_K de 21 reps (`DS4_VK_Q4K_BENCH` via
  `DS4_VK_MOE_Q4K_ONLY=1`) e o perfil PF; alvo do audit 10–25% do MoE.
- Bit-exatidão esperada (braço inteiro); E2E se o ganho for >2%.

### T6 — #5 (condicional): reader bounded sem fadvise

- Só vale no par homogêneo/servidor (no par atual o stage está
  escondido).  Implementar/medir apenas se houver hit-rate de
  linhas/páginas que sustente cache bounded ou reader sem fadvise com
  evidência; alvo 2–6 ms/token.  Documentar mesmo se negativo.

### T7 — consolidação final

- Revisar §10 do audit: todas as campanhas da ordem §8 com estado
  DONE/FECHADA; escrever o **resumo final** (o que foi feito, números,
  binário final, kill switches, hashes, pendências explícitas) no §10,
  no RESUME e na resposta final ao usuário.
- Deixar o §10 e o RESUME como fonte única de verdade.

## Critérios e regras (todas as tarefas)

- Preservar **50/50**, kernels válidos para o par 8700G/8000; worker
  provisório é TEMP-HW-IMBALANCE.
- Bit-exatidão quando possível; mudança de contrato exige oráculo,
  trajetória/digest same-arm e kill switch.
- Runs só por `scripts/vk-queue.sh --detach`, Xorg, admissão real
  (`DS4_SKIP_MEM_GATE=0`), guard 82 GiB/5000 MiB, um run por vez,
  drenagem dos dois ranks e checagem de ring resets.
- Toda tarefa termina com evidência em `docs/audits/artifacts/…` e o §10
  atualizado.
- **Nada commitado sem pedido explícito do usuário.**
- Ao final: resumo consolidado (quadro do §10) na resposta.
