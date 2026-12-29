# PROMPT de retomada — 2026-09-29 (campanha 5b: atenção indexada M=1)

Cole isto na próxima sessão (depois de `scripts/pi-safe.sh -c` e de ler
`docs/handoffs/RESUME.md`):

---

Retome o plano de otimização do decode C1 do DeepSeek exatamente pelo
ponto onde paramos ontem (2026-09-29 00:15). Estado no topo de
`docs/handoffs/RESUME.md`; handoff completo em
`docs/handoffs/HANDOFF-2026-09-28-deepseek-decode-optimization.md`
(§Campanha 5 e §5.3). Binário atual `ds4`=`ab111ff03a4acc79` nos dois
ranks, parity 2330/0, nada rodando.

**O que já está promovido e validado** (não reabrir): RMSNorm wide, matvec
f16 wide, atenção MH=2, e o indexer score multi-linha (R adaptativo 4/8,
campanha 5 fechada com +3,0% no F32K e dumps byte-idênticos no F8192).

**Tarefa nº 1 (5b-1): explicar o drift da atenção indexada M=1.**
O achado: com seleção indexada ativa (ctx ≥ 8K), 21 camadas do decode
chamam o kernel de PREFILL de atenção com `n_q=1` → 1,59 ms/chamada =
33,4 ms/token (31% do wall).  O fix (gather das linhas selecionadas +
`flash_attn_split_mh`, ligado por `DS4_VK_ATTN_IDX_M1=1`, default OFF)
derruba os kernels de atenção de 35,9 para 7,8 ms/token no F8192 com
trajetória 16/16 idêntica, **mas** o logit drift no step 0 é 0,85 (média
0,36), o que não se explica por reordenação de soma.

Passos sugeridos:
1. Rodar no par TP, F8192 c1024, `GEN_TOKENS=4`, três braços com
   `--dump-logprobs`: (a) produção direta (sem envs), (b) produção com
   `DS4_VK_ATTN_TOPK_MASK=1`, (c) `DS4_VK_ATTN_IDX_M1=1`.  O braço (b) é
   documentado como bit-idêntico ao (a); se (b)≈(a) e (c) difere, o
   problema é do caminho novo.
2. Checar hipóteses concretas no caminho novo:
   - `n_selected < top_k` em alguma camada (ids -1 no topk) e o gather
     deixando linhas velhas no scratch (o `flash_attn_split` sempre lê
     `top_k` linhas); considerar preencher as linhas inválidas com zeros
     ou passar `n_comp = número real de ids válidos`.
   - ordem raw→comp: o kernel de produção visita raw e depois os ids
     ascendentes; o `flash_attn_split` idem, mas confirmar o ring.
   - a ausência de ratio bound nos ids selecionados (o kernel de produção
     também não aplica; confirmar).
   - f16r nos dois caminhos (q, K, V) e o sink.
3. Se o drift for explicado e aceitável (classe RMSNorm wide: máx 2,97 /
   rms 0,56, trajetória estável), promover `DS4_VK_ATTN_IDX_M1` como
   default ON com kill switch e rodar: ABBA E2E no F8192 e no F32K
   (`promessi-tp32768.txt`, `--prefill-chunk 1024`), corpus de
   top-k/trajetória, e o reprofile final (`DS4_VK_TS=1`) no F1024 e F8192.
   Se não for explicável, manter opt-in e documentar o teto.

**Tarefa nº 2: fechar o passo 6 do plano** (reprofile com todos os wins).
Já medido no F1024: 60,0 ms/token de kernels contra wall 75,4 ms
(13,27 t/s); dense Q8 27,3 na roofline, MoE 14,9 a 75 GB/s (~4 ms de teto,
deferido ao Q4), f16 6,7, atenção MH 4,6, shared 3,4, rms 1,6, e ~15,4 ms
de gates/idle/host (driver, campanha 3).  Confirmar com um run de TS e
declarar o encerramento do C1 no Q2 se nada novo aparecer.

**Segurança/rotina**: usar `scripts/pi-safe.sh -c`; runs de modelo só via
`scripts/vk-queue.sh --detach` (há um browser aberto → exportar
`VK_QUEUE_ALLOW_DESKTOP=1` no comando da fila); um run por vez; conferir
`GTT`/`MemAvailable` antes; não commitar sem pedido.

---
