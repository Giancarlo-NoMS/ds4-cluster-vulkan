# Handoff — DeepSeek Q4_K batch: escala inteira (#4) e gates (#7) — 2026-10-08

Executa o restante da lista DeepSeek do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8 depois da campanha #1 (M1 Q8_K, promovida em 2026-10-08):
**#4** fatoração da escala inteira/metadata/geometry no batch Q4_K e **#7**
residual de release/retomada dos gates.  Artefatos:
`docs/audits/artifacts/deepseek-batch-gate-20261008/`
(`perf-scale4.txt`, filas/estados `state-ab4`, `state-e2e`, `state-mb4`,
`state-ds7`, runs).

## #4 — fatoração da escala inteira (PROMOVIDA)

**Mudança**: nos 4 shaders Q4_K (`vk_moe_pair_swiglu_q4k_q8k_t4`,
`vk_moe_down_tile_q4k_q8k`, `vk_moe_pair_swiglu_q4k_q8k_m1`,
`vk_moe_sum6_q4k_q8k_m1`) o loop `isg += dotPacked4x8(...) * sc` virou
acumulação do dot cru e **uma** multiplicação por `sc` no fim do 32-group
(até 448/224 `v_mul_lo_u32` a menos, como o audit previa).  Aritmética
inteira exata (`|raw| ≤ 61440`, `×sc ≤ 63` cabe em int32) ⇒ resultado
bit-idêntico.

**Resultados**:
- Bench Q4_K 256 tokens (21 reps, único instrumento preciso): **72.0 →
  63.2 ms (−12.2%)**, 4 rodadas por braço com dispersão ~1%.
- E2E ABBA no par 50/50: **prefill 26.43 → 29.50 t/s (+11.6%)**, 6/6
  `verdict=OK`, zero ring resets; generation neutra (6.28 vs 6.23).
- Bit-exatidão: smoke final `stdout md5 fcc8bca29387e2f898e2cac955fdb82d`
  igual ao baseline do audit.
- M31 (decode M1): neutro dentro do ruído (+2-3% no estado rápido, empate
  no lento) — mantido.
- Paridade: **122/0** em before e after (M1 + TP 50/50/60/40 + bench), no
  líder; worker rodou o mesmo binário no E2E.

**Binário promovido**: `ds4`=`afbf4e6308cf4a9c` (líder+worker).  Backups:
`ds4.pre-scale4`=`f4e15a68a04d4ec4` (default anterior, o M1 Q8_K) e, no
worker, `ds4.scale-before`/`ds4.scale-after` da campanha A/B.
`ds4.pre-m1q8k`=`f2198e9540fe39c5` segue como backup do F32 original.
Nada commitado.

Hashes das fontes: `vk_moe_pair_swiglu_q4k_q8k_t4.comp`=`aa11ae6bcc803054`,
`vk_moe_down_tile_q4k_q8k.comp`=`42eaa712687e4529`,
`vk_moe_pair_swiglu_q4k_q8k_m1.comp`=`1b7aab72cf49aecf`,
`vk_moe_sum6_q4k_q8k_m1.comp`=`7b55d28f0b8dd545`,
`tests/test_vulkan_parity.c`=`271a1120ba5aacb4` (bench do Q4_K agora com 21
reps + mediana/min/max).

**Falta do #4**: `pack scales/min em words`, `NR4` e `T8` — não testados
nesta rodada; a fatoração inteira era o braço primário e fechou o alvo de
10–25% do MoE com 12.2%.  O bench de 21 reps ficou pronto para testá-los.

## #7 — residual de gates (DIAGNOSTICADO, sem campanha)

Perfil novo com o M1 promovido (2 runs, 14 tokens válidos): residual
exposto−transport = **16.09 ms/token no líder** e 34.24 no worker (era
23.70/42.50 no audit F32).  Teste causal `DS4_VK_GATE_SERIALIZE=1`:
residual 15.17 ms (−0.9 ms), wall/generation inalterados.  **Mesmo
veredito da Campanha 3** (serialização move idle sem ganho): sem alavanca
causal identificada, #7 fica sem campanha; o residual é majoritariamente
espera pelo peer (TEMP-HW-IMBALANCE) e latência de driver.

## Perfil novo do decode (baseline pós-M1)

L 69.6 / W 134.2 ms/token (TS serializado): no worker o dense Q8
(matvec+kslice+groups = 61 ms) domina; o MoE M1 é 24.6 ms no líder e
32.9 no worker.  A tabela completa está em `perf-scale4.txt` §"Perfil novo
do decode".

## Próximo

Qwen, na ordem do audit §8: **#2** (Q8 batch expert-major T4 no selected
Q8_0×F32), depois #3 (GDN/QSA por heads) — ver
[PROMPT-2026-10-08-qwen](PROMPT-2026-10-08-qwen.md).  Para o #2, o
primeiro passo é o protótipo de mecanismo (T4 no pair/down contra o
selected atual) antes de integrar no caminho de produção.
