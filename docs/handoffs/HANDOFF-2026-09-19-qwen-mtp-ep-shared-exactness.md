# HANDOFF — EP shared batch: equivalência numérica e promoção (2026-09-19)

Tarefa focada: resolver a divergência do `DS4_QWEN_MTP_EP_SHARED_BATCH=1` no
EP 2k sem abandonar o ganho.  Base: `IMPLEMENTATION-2026-09-19-qwen-mtp-post-p35-audit.md`
e `HANDOFF-2026-09-19-qwen-mtp-post-p35-audit-impl.md`.

## Resultado em uma linha

`FIRST DIVERGENCE = nenhuma atribuível ao shared batch; todos os estágios são
bit-idênticos.  ROOT CAUSE = não-determinismo EP run-to-run já conhecido (o
"divergência" original era um outlier e os rótulos estavam invertidos).
BIT-EXACT FIX = sim (não havia o que corrigir no kernel; a equivalência foi
provada e o híbrido C foi corrigido).  CODING GAIN = ~+2.7 %;
2K GAIN = verify ~99→~97 ms, ciclo ~110→~108.6 ms, gen ~+1.5 %;
RECOMMENDATION = promover o shared batch (feito) e manter o híbrido C como
A/B opt-in.`

## 1. Reprodução controlada (2k, K=1, full-exact)

Matriz P×B no binário atual (P0=prime por linha, P1=prime batelado default;
B0=shared por linha, B1=shared batch):

| célula | prime | shared | md5 | gen t/s | verify ms | ciclo ms | E[c] |
|---|---|---|---|---|---:|---:|---:|
| eq2k-P0B0 | per-row | per-row | `cad717e7e931` | 16.39 | 98.70 | 109.95 | 1.803 |
| eq2k-P0B1 | per-row | batch | `cad717e7e931` | 16.64 | 96.98 | 108.30 | 1.803 |
| eq2k-P1B0 | batch | per-row | `cad717e7e931` | 16.27 | 99.50 | 110.75 | 1.803 |
| eq2k-P1B1 | batch | batch | `cad717e7e931` | 16.56 | 97.57 | 108.85 | 1.803 |

Repetições: 3× per-row (`eqdet-2k-A1..A3`) e 3× batch (`eqdet-2k-B1..B3`) —
**todas `cad717e7e931`**.  A divergência **não reproduz**.

Nota: nos artefatos originais os rótulos estavam invertidos.  O
`p1ep-2k-share-off` (per-row, `=0`) produziu `72880eee55ba` e o
`p1ep-2k-share-on` (batch, default daquele build) produziu `cad717e7e931`.
Os dois rodaram no **mesmo binário `8341b6bb`**; a execução per-row
`72880eee` é o outlier.  O per-row atual reproduz o valor do batch antigo.

## 2. Diagnóstico estágio a estágio

Instrumentação nova (inert por default):

* `DS4_QWEN_MTP_EP_SHARED_DIFF=1`: no verify band EP, captura em buffer de
  device o resultado exato per-row (A) e o batelado (B) para cada layer,
  linha e estágio — router, gate, up, `mid_swiglu`, `mid_down_in` (pós
  Q8-reconstruct), `out` (down), `scaled` (sigmoid) — **só com device
  copies**; a comparação/leitura acontece no fim do band
  (`qwen_mtp_ep_shared_diff_finish`), depois que o command buffer fechou,
  para não perturbar o producer submit do big-gate assíncrono.
* `..._PERTURB=1`: auto-teste que injeta `1e-7` no gate[0] do layer 0 do
  caminho B antes de comparar.
* `..._VERBOSE=1`: imprime o resumo de todos os ciclos (o default imprime
  só o ciclo 1).

Resultados:

* 2k, 48 layers, M=2, todos os ciclos: `all stages bit-identical`
  (`A_region = B_region = 2c6b4a64b3907108`, `nonzero_a=612696`).
* 8k, 48 layers, M=2: `A_region = B_region = 22943a636de528f0`,
  `nonzero_a=612862`.
* Auto-teste (perturbação): reporta exatamente
  `FIRST cycle=1 layer=0 row=0 stage=gate ndiff=1 first=0
  max_abs=8.94069672e-08 max_rel=2.52788425e-07`.
* Híbrido C (após correção): `A_region = B_region = f3253c62c138eb4e`,
  saída `967af8117f87` (igual a A/B).

Leitura dos kernels: `vk_matvec_q5_k_q8_k_dp4_rows4_packed_act_q5w`
(um cluster por (row,token), soma por blocos na mesma ordem),
`vk_matvec_q8_0_kslice` (um workgroup por (row,token), `subgroupAdd` fixo),
`vk_qwen_q8_k_quantize` (um workgroup por (bloco,token)) e
`vk_qwen_sigmoid_scale_rows` (por token) são todos independentes por linha;
a captura confirma que não há mistura/reordenação entre rows.

## 3. Causa raiz

Não existe diferença de ordem de redução no shared batch atual: o caminho
batelado reproduz a aritmética M=1 por linha em todos os estágios.  A
diferença de saída original é uma instância do **não-determinismo EP
run-to-run** já registrado no próprio comentário de
`qwen_vulkan_moe_tp_exchange_batch` (“forcing the merge synchronous … did
NOT fix it (1/8 still diverged)”).  O par original share-off/share-on rodou
no mesmo binário; a run `72880eee` caiu nesse outlier.  Os 3×A e 3×B atuais
são determinísticos e idênticos entre si.

## 4. Variante C (híbrida) — resultado

Implementação: `DS4_QWEN_MTP_EP_SHARED_HYBRID=1` faz o
`qwen_vulkan_moe_shared_batch` parar após o Q8-reconstruct quando
`m1_exact=true`, e o chamador roda o down/sigmoid/add por linha com os
kernels M=1 exatos.  **Bug encontrado e corrigido:** o early-return estava
gated só no env e também parava o **prefill agrupado EP**
(`m1_exact=false`), quebrando o estado inicial (a saída divergia desde o
primeiro ciclo).  A condição passou a exigir `m1_exact`.

Resultado (após correção): C é bit-exact com A/B (coding `967af8117f87`,
2k `cad717e7e931`) e o ganho quase se mantém:

| fixture | A per-row | B full batch | C híbrido |
|---|---:|---:|---:|
| coding gen t/s | 18.48–18.64 (med 18.53) | 18.97–19.12 (med 19.04) | 18.93–18.95 |
| 2k gen t/s | 16.19–16.39 | 16.47–16.64 | 16.44 |
| 2k verify ms | ~98.7–99.5 | ~97.0–97.6 | ~97.6 |
| 2k ciclo ms | ~109.9–110.8 | ~108.3–108.9 | ~108.8 |

Ou seja, o ganho vem sobretudo do **gate/up/ativação batelados**; o down
batelado contribui pouco.  C fica levemente abaixo de B, então B é o
caminho promovido.

## 5. Exactness (critérios da tarefa)

| item | resultado |
|---|---|
| coding A/B | saída `967af8117f87` nas 3×A + 3×B; C idem |
| 2k A/B | `cad717e7e931` nas 3×A + 3×B; buffer-level bit-idêntico em todos os 48 layers/2 rows/7 estágios/todos os ciclos |
| 8k smoke | A e B-diag `74f8374bc8b6`; buffer-level bit-idêntico |
| teste diferencial | `DS4_QWEN_MTP_EP_SHARED_DIFF` com auto-teste de perturbação aprovado; fase 6b m2 share passa |
| sanity da promoção | coding: A explícito `=0` 18.67/18.56 t/s vs default 18.95/18.98 t/s, mesmo `967af8117f87`; 2k: A 16.26 vs default 16.62 t/s, mesmo `cad717e7e931` |
| semântica routed/shared | routed M=1 exato inalterado; shared local/split uma vez por banda; **uma** exchange FFN por layer |

Ressalva documentada: o caminho EP continua sujeito ao não-determinismo
run-to-run conhecido, que é **independente** desta flag (o per-row puro
também é afetado, como o outlier `72880eee` mostrou).

## 6. Patch implementado

* `ds4.c`: `qwen_mtp_ep_shared_batch_enabled()` promovido a default ON
  (`DS4_QWEN_MTP_EP_SHARED_BATCH=0` restaura o controle).
* `ds4.c`: diagnóstico `DS4_QWEN_MTP_EP_SHARED_DIFF[_PERTURB|_VERBOSE]` +
  `qwen_vulkan_moe_shared_diff_capture`/`_finish`.
* `ds4.c`: híbrido C `DS4_QWEN_MTP_EP_SHARED_HYBRID=1` +
  `qwen_vulkan_moe_shared_hybrid_down_rows` (gated em `m1_exact` no batch).
* `ds4.c`: allowlist de flags atualizada.
* Nada de predictor, AUTO, K>1, head TM2, Q6_F32_TM2, PLE, prime, routed
  batching, RDMA ou quantização foi alterado.

## 7. Binário final

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `60fc6c8d71789ee9` |
| `ds4.c` | `e1c1dfdbb32f8785` |
| `ds4.h` | `42ba4e6b61d68382` |
| `ds4_cli.c` | `fe9d8a032840c114` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` |
| `tests/test_qwen_mtp_session` | `89b24499640de106` |

Qualificação fase 6b reexecutada no build promovido (`eqprom-qual.stdout`):
`qualified=0x3d`, 10 `pass=1`, 2 `pass=0` históricos (`prim=moe`/`prim=all`),
K sweep ok, `ok (prime_ms=27.83 steps=50)`.

### Sanity da promoção (build final)

| célula | flag | md5 | gen t/s |
|---|---|---|---:|
| eqprom-A coding | `EP_SHARED_BATCH=0` | `967af8117f87` | 18.67 |
| eqprom-D coding | default ON | `967af8117f87` | 18.95 |
| eqprom-A2 coding | `=0` | `967af8117f87` | 18.56 |
| eqprom-D2 coding | default ON | `967af8117f87` | 18.98 |
| eqprom-2k-A | `=0` | `cad717e7e931` | 16.26 |
| eqprom-2k-D | default ON | `cad717e7e931` | 16.62 |

## 8. Artefatos

`docs/handoffs/artifacts/qwen-mtp-post-p35-impl/`:
`run_eq_2k_ab.sh`, `run_eq_2k_matrix.sh`, `run_eq_2k_diff.sh`,
`run_eq_det.sh`, `run_eq_cell.sh`, `analyze_eq_final.py`, células
`eq2k-*`, `eqdet-*`, `eqcode-*`, `eq2k-C*`, `eq8k-*`, `eqprom-*`,
logs `eq-2k-*.log` e `eq-final.log`.

## 9. Conclusão obrigatória

```
FIRST DIVERGENCE = none (shared batch == per-row bit-exact em todos os
                   layers/rows/estágios); a "divergência" original era um
                   outlier de não-determinismo EP com rótulos invertidos.
ROOT CAUSE       = não-determinismo EP run-to-run conhecido, não o kernel
                   batelado do shared expert.
BIT-EXACT FIX    = yes (equivalência provada; híbrido C corrigido e exato).
CODING GAIN      = ~+2.7 % (18.53 -> 19.04 t/s; verify 97.6 -> 94.8 ms)
2K GAIN          = verify ~99 -> ~97 ms; ciclo ~110 -> ~108.6 ms;
                   gen ~+1.5 % (16.3 -> 16.6 t/s)
RECOMMENDATION   = promover EP_SHARED_BATCH (feito, default ON com opt-out);
                   manter HYBRID como A/B opt-in; documentar a ressalva de
                   não-determinismo EP independente da flag.
```
