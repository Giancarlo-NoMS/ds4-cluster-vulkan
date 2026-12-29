# AUDITORIA — Fase 6: worker retornando ZERO no shared expert do decode TP (2026-08-17)

**Sintoma (dumps do par):** `ffn_shexp` (= `shared_out`, saída do shared
expert no decode) é **todo zeros** no worker (rank 1) e nonzero no líder
(rank 0), na mesma camada 0 pos 2, com pré-gate bit-exact entre as duas
máquinas (attn_norm, KV, router logits/topk, hc_attn_pre idênticos).

| tensor (camada 0, pos 2) | líder (dsfx) | worker (wkd) |
|---|---|---|
| `ffn_shexp` (shared_out) | rms 0.0887 (4096/4096 nz) | **ALL ZEROS** |
| `ffn_moe_out` (routed local) | rms 0.2325 (4 experts próprios) | rms 0.0138 (2 experts próprios) |
| `hc_ffn_post` | rms 0.1091 | rms 0.0756 |
| attn_out / ffn_moe_down | zeros nos 2 (esperado: combine dobrado no HC/ffn) | idem |

Isto é exatamente o "worker retornando zero em algo que deveria retornar
outra coisa": a contribuição do shared expert **(denso/replicado, metade
do K por rank no decode)** sai **zero** no rank 1. Como cada parcial do
gate FFN = shared_half + owned-routed, o worker envia ao líder um parcial
sem shared; **nos dois nós falta metade do shared** no block final →
divergência macroscópica do decode no par (a mesma classe de "Hello mm,
, user" vs solo).

---

## 1. Causa raiz — o lane-slice de ESCREVA do shared gate/up/swiglu

O decode TP divide o shared expert em duas metades do K (lane por rank):

```
ds4.c:24812  tp_split_shared (tp_world == 2)
             tp_half = shared_dim / 2
             tp_lane_off = tp_rank * tp_half * shexp_row_bytes   ← desloca os PESOS
             shared_gate_up_swiglu_q8_0_tensor(shared_gate, shared_up, shared_mid,
                                               gate_offset + tp_lane_off,
                                               up_offset   + tp_lane_off,
                                               in_dim, out_dim = tp_half, x, clamp);
```

O shader `vk_shared_gate_up_swiglu.comp` escreve gate/up/mid a partir do
**base do tensor** (`o = tok*ne01 + row`, `row ∈ [0, ne01)`), sem
deslocamento de coluna. O lado do peso foi deslocado (`tp_lane_off`),
mas o **destino não**:

- rank 0 → escreve `shared_mid[0..tp_half)` e o down-kslice lê
  `shared_mid[0..tp_half)` (`x_elem_off = 0`) → **funciona**.
- rank 1 → escreve `shared_mid[0..tp_half)` (sobrescrevendo a metade 0
  com os valores da metade 1) e o down-kslice lê `shared_mid[tp_half..full)`
  (`x_elem_off = k_off = half`, fix de cfb5a42) → **a metade lida nunca é
  escrita** (calloc) → `shared_out = 0`.

Ou seja: o fix do commit `cfb5a42` (x_off do READ do down-kslice) era
**necessário mas incompleto** — faltava o lado do WRITE do lane-slice.

## 2. Por que o prefill não pegava em cheio

O prefill é **row-split** (cada rank computa o shared inteiro para as
linhas de tokens que lhe tocam, `tp_row_split_ffn`), sem kslice/lane —
por isso o handoff 2026-08-16 registrava prefill "limpo" (drift 1e-7
por camada) e o decode divergindo ~0.5 rel já da camada 0. O bug é
**só do decode**.

## 3. Fix (commit XXXXX)

`ds4.c`, bloco `tp_split_shared` do decode: passar **views de lane** para
gate/up/mid (deslocamento de bytes `tp_rank * tp_half * 4`), de modo que
o kernel escreva a metade do rank **na lane que o down-kslice lê**:

```c
ds4_gpu_tensor lane_gate, lane_up, lane_mid;
const uint64_t lane_off  = (uint64_t)g->tp_rank * (uint64_t)tp_half * sizeof(float);
const uint64_t lane_bytes= (uint64_t)tp_half * sizeof(float);
ok = ok && metal_graph_borrow_tensor_view(&lane_gate, metal_graph_shared_gate(g),
                                          lane_off, lane_bytes) &&
           metal_graph_borrow_tensor_view(&lane_up,   metal_graph_shared_up(g),
                                          lane_off, lane_bytes) &&
           metal_graph_borrow_tensor_view(&lane_mid,  metal_graph_shared_mid(g),
                                          lane_off, lane_bytes);
```

gate/up/mid são buffers full `shared_dim`; apenas `mid` é consumido depois
(o down-kslice), mas as três views mantêm o layout da lane consistente
(ambas as sub-paths: fused Q8_0 e fallback matvec+swiglu).

## 4. Validação local (single-GPU, sem o par)

`tests/test_kslice.c` extendido com a receita da lane:

- `lane0` / `lane1` (fused gate/up/swiglu com `out_dim=half` + pesos
  deslocados + view de lane) == as metades correspondentes do full
  intermediate: **maxerr 0.000e+00** (exato).
- Reconstrução `kslice(k_off=0,x_off=0,x=lanes) + kslice(k_off=half,x_off=half,x=lanes)`
  == full down matvec: **rel 1.49e-07** (OK).
- Asserções originais do `x_off` continuam verdes (FIX 6.1e-4 / BUG 5.6e3).

Suíte: parity **1793/1793**, build vulkan completo. Binário `ds4` novo
md5 `f9e24b15467bc16b1b515e6e2d2933bb`.

Nota de teste: o erro absoluto do down é O(1) com mid ~900 (clamp 30
satura o swiglu) — as tolerâncias da seção de lanes são **relativas**.

## 5. Pendente — validação no par (precisa do worker)

- Rodar o harness de logits (`/tmp/logits_dump`, binário novo nos 2 nós):
  espera-se `ffn_shexp` do worker nonzero == metade do líder dentro do
  drift fp; `hc_ffn_post` **bit-exact entre os nós** (combinado =
  P0+P1, soma comutativa); decode convergindo para o run solo dentro do
  gate local-golden.
- O transporte na run 16:34 caiu para TCP a certa altura ("RDMA big gate
  seq 2 failed — TCP fallback, ... 5002.6 ms no gate"); rodar com
  `DS4_TP_RDMA_RC=1` nos 2 nós para validar o RC e eliminar os 5 s/run
  (pendência herdada).

## 6. Lição

Quando um grafo TP dividir uma projeção por metades (lane/kslice), o
deslocamento **deve ser aplicado dos dois lados**: no índice do peso
(leitura) e no índice do destino/entrada (escrita). O cfb5a42 corrigiu a
leitura do down; este AUDIT corrige a escrita do gate/up/mid. Um teste
de reconstrução full = lane0 + lane1 cobre as duas metades e deveria ter
existido junto com o fix original.

---

## 7. ADENDO (20:30) — fix VALIDADO no decode real; divergência restante é race de gate/timing, não compute

Após o fix (commit 2e4a03c), validação no par com dump:

**Fix confirmado no decode real (camada 0 = 1º token gerado, pos 2):**
- par-líder camada 0 vs solo: `hc_ffn_post` rel 1.5e-6, `ffn_out` rel 7.9e-7,
  `attn_norm`/`ffn_norm`/router logits MATCH (todos ≤ 1e-6) → a camada 0 do
  decode TP está CORRETA e igual ao solo dentro do drift.
- `ffn_shexp` do worker: **nz=4096/4096 rms 0.0943** (antes all zeros); líder
  lane 0.0887 — juntos reconstroem o shared full solo (rms 0.149).
- líder×worker camada 0: `hc_ffn_post` **bit-exact** (maxdelta 0) → o exchange
  é fiel (mesmo pelo TCP fallback, que atinge todo run pois o RC do drain falha).

**Divergência restante (decode além da camada 0):**
- run limpa (sem dump): step1 logit 23.42 ≠ solo 22.07; step2 tok 3955 ≠ 361
  (o 361 nem no top5) → NÃO é drift (local-golden), é bug.
- camada 2 (1ª comprimida, ratio-4), dump single-layer, mesma sessão:
  líder×worker **dIVERGEM** nos tensores replicados (attn_norm 0.2, KVcur 1.5,
  ffn_moe_logits 2.3) — os dois nós têm estados diferentes na camada 2
  (camada 0 era bit-exact). **Sem nenhum desync/timeout** reportado; o TCP
  fallback valida os headers de todos os gates → a transferência é fiel.
- Conclusão: o estado combinado de uma camada (provavelmente a 1) DIFERE entre
  os nós — race dependente de timing no caminho do gate do DECODE (o combine
  lê parcial do peer antes de pronto, ou a transição RDMA→TCP deixa estado
  inconsistente). Não é um bug de compute determinístico (senão seria
  node-simétrico).

**Experimentos pendentes para separar transporte×race:**
1. par em **TCP puro** (`--transport tcp`, sem RDMA/fallback) — se determinístico
   e == solo, a culpa é da transição do fallback/QP desabilitado.
2. dump single-layer da camada 1 (raw) — testa se a 1ª divergência é camada 1.

---

## 8. ADENDO 2 (21:15) — a divergência restante é DETERMINÍSTICA e ASSIMÉTRICA (não é transporte)

Experimentos TCP-puro (`--transport tcp` nos 2 nós + harness `DS4_TP_TRANSPORT_HARNESS=tcp`)
descartaram o fallback como causa:

- **Steps determinísticos** (run1 RDMA-fallback == tcp-2 TCP-puro, byte-a-byte): o
  resultado divergente do solo é REPRODUTÍVEL, não race.
- **Cada nó é determinístico entre runs** (camada 2: wkd3 RDMA == wkd4 TCP;
  sld3 RDMA == sld4 TCP — todos SAME) mas **os nós DISCORDAM entre si** na
  camada 2 (attn_norm 0.2, KV 1.5, router 2.3) — mesmo em TCP-puro, SEM
  desync/timeout reportados, com todos os headers de gate válidos.
- Camada 1 (raw): `hc_attn_pre_comb` do **líder ≈ solo (0.037)** mas o
  **worker ≈ solo (0.44)** — assimetria na montagem do estado pré-atenção;
  topk idêntico nos 3 (30,205,192,177,242,102).
- Camada 1: `attn_norm` (input) já diverge do solo nos 2 (0.087/0.080) — se
  camada 0 for solo-clean no TCP-puro, a primeira divergência é na montagem
  do `cur_hc` da camada 1 (= combine da camada 0) ou no pre comprimido/mHC.

**Hipótese:** um dos nós lê um parcial do peer (tp_in) ATRASADO/velho de forma
DETERMINÍSTICA no combine do decode (camada 0 FFN ou camada 1 pre) — o wait
de timeline do combine pode não estar ancorado no batch certo no decode
(no prefill é validado; no decode o combine clean usa tp_ffn_a/tp_ffn_b no
hc_expand_add_split). O run run3 (RDMA, dump layer 0) mostrou camada 0
bit-exact, mas no TCP-puro a camada 1 já assimétrica → falta dump da
**camada 0 no TCP-puro** pra confirmar se a 1ª divergência é a camada 0.

**Pendência:** dump LAYER=0 TCP-puro (par×solo×nós) + investigar o wait do
combine do gate no decode. Evidências: log/log_layer_1, log/log_layer_2,
log/log_layer_2_tcp.
