# HANDOFF — DeepSeek #4 restante: metadata words Q4_K (2026-10-09)

Campanha #4 (restante) do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8: pack de scales/min em words, NR4/T4 e T8 condicional.

**Artefato principal**: [words.txt](../audits/artifacts/deepseek-q4k-words-20261009/words.txt)
(runs em `docs/audits/artifacts/deepseek-q4k-words-20261009/`).

## Implementado — metadata words (PROMOVIDO, bit-exato)

`q4ksm` (extração dos 6 bits de scale/min dos 12 bytes `scales[]` do
bloco Q4_K) dos **4 shaders Q4_K** passou a usar `q4ksm_words`: **três
loads `u32` alinhados** em `block+4/8/12` + seleção por grupo, no lugar
de 2–3 loads `u8` + shifts.

- `vk_moe_pair_swiglu_q4k_q8k_t4.comp` (gate+up batch)
- `vk_moe_down_tile_q4k_q8k.comp` (down batch)
- `vk_moe_pair_swiglu_q4k_q8k_m1.comp` (gate+up decode M=1)
- `vk_moe_sum6_q4k_q8k_m1.comp` (down/reduce decode M=1)

## Medições

- **Bench Q4_K 256 tok (21 reps)**: **62,8 → 55,9 ms (−11,0%)**;
  paridade Q4_K **122/0**; erros do oráculo M31 idênticos ao baseline
  (bit-exato).
- **M31 M=1 (6 experts)**: par Q8K 0,946→**0,728 ms (−23%)**, sum6
  0,725→**0,441 (−39%)**, expert 1,672→**1,169 (−30%)**; par a ~80% do
  teto do padrão de leitura do mesmo run.
- **E2E no par 50/50** (prompt 979 tok, gen 16, 3 runs/braço):
  **prefill 29,25 → 30,97 t/s (+5,9%)**, geração neutra e
  **`stdout md5 fcc8bca2…` idêntico nos 6 runs** (bit-exato E2E).
- Sem kill switch (bit-exato, sem caminho alternativo).

## NR4/T4 e T8 (medidos/documentados)

- **NR4/T4 (descartado)**: NR0 8→4 no pair/down batch baixa VGPRs
  144→112 / 96→80 e o bench isolado 62,8→60,0 ms, mas **não é bit-exato
  no batch** (E2E mudou de atrator: `e024bae9…` nas duas repetições de
  cada braço, com os dois braços determinísticos) e **não adiciona
  ganho** com as words (55,9 ms com ou sem).  Revertido, NR8 mantido.
- **T8**: não tentado — dobraria os acumuladores por tile (a mesma
  pressão que faz o NR8/T4 medir 144 VGPR/7 waves) e exigiria descritores
  de tile T8; a condição de ocupação do audit não se verifica.

## Binário

`8f14011e7f4f419a` L+W (inclui também o T4 do router Qwen, com A/B
próprio); base pré-T5 `16adcf4fe0f4a745`.  **Nada commitado.**

## Lição registrada

Geometry nova (NR) precisa de **gate de bit-exatidão E2E** (md5
same-arm): o bench isolado e a paridade com tolerância não pegam a
mudança de atrator.
