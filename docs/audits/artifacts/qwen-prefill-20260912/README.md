# Artefatos — AUDIT-2026-09-12 (Qwen prefill vs llama.cpp)

Índice da campanha de 12/09/2026. Relatório:
[`docs/audits/AUDIT-2026-09-12-qwen-prefill-vs-llama.md`](../../../AUDIT-2026-09-12-qwen-prefill-vs-llama.md).

## DS4

- `ds4-fixed-authority.{csv,log}` — autoridade do dia: story ctx2048,
  32 greedy, token fixo 54767 → prefill **24,88 t/s**, steady **15,57 t/s**.
- `ds4-fc512.{csv,log}` — `DS4_QWEN_EXPERIMENTAL_FULLCHUNK=1 CHUNK=512`,
  ctx2048 (4 lotes) → **26,66 t/s**, sem fault.
- `ds4-fc1024.{csv,log}` — fullchunk 1024, ctx2048 (2 lotes) → **27,90 t/s**.
- `ds4-fc1024-ctx4096.{csv,log}` — fullchunk 1024, ctx4096 (4 lotes) →
  **29,56 t/s**, sem fault (contador amdgpu permaneceu 0).
- `ds4-cap128-ctx4096.{csv,log}` — controle cap128 no mesmo ctx4096 →
  **26,07 t/s**.
- `ds4-prof-fresh.{csv,log}` — perfil GPU por estágio (`DS4_QWEN_GPU_PROFILE=1
  DS4_QWEN_PROFILE=1`, 16 chunks de 128 + 8 tokens de decode). Fonte da
  tabela de estágios do relatório (chunk mediano: 4.428,6 ms GPU).

## llama.cpp

- `llama-bench-pp.md` — sweep `-p 128,512,2048 -b 2048 -ub 128,512 -r 1`.
- `llama-bench-pp128ub128-prof.{md,log}` — per-op com ubatch 128 (mesmo M
  do chunk DS4). Grafo de 1.151,6 ms/128 tokens.
- `llama-bench-pp2048-prof.{md,log}` — per-op com ubatch 512. Grafo de
  2.876,6 ms/512 tokens.
- `llama-cli-story-ctx4096-ub{512,128}.log` — operacional no prompt story
  (~2.089 tokens): **140,6** e **83,3 t/s**; decode 16,8–17,0 t/s.
- `llama-cli-story-perf.log` — tentativa com o prompt de 31k tokens
  (rejeitada por contexto; mantida como registro).

## Implementação P0 (token-tiled GEMM, 12/09)

- `island-q5-toktile.log` — ilha Q5 [2560→10240]: base 156 GMAC/s vs
  candidato ~700–734 GMAC/s, `max_diff=0`, M=16..256, TM=16/32/64.
- `ds4-toktile-ctx2048.{csv,log}` — Q5 toktile: 33,92 t/s.
- `ds4-toktile-ctx4096.{csv,log}` — Q5 toktile: 35,63 t/s.
- `ds4-toktile56-ctx2048.{csv,log}` — Q5+Q6 toktile: 35,62 t/s.
- `ds4-toktile-default-ctx2048.{csv,log}` — default promovido: 35,79 t/s.
- `ds4-toktile-prof.log`, `ds4-toktile56-prof.log` — perfis por estágio.
- `smoke-*-ctx128.log` — trajetórias de 16 tokens.
- `matrix-{story,security}-toktile*.log` — matriz completa (byte-idêntica).

## P1 (MoE / large batch, 12/09)

- `ds4-toktile-fc1024-ctx{2048,4096}.{csv,log}` — FULLCHUNK 1024 com o P0.
- `ds4-fc1024-ts*.log` — histograma de kernels e gaps de submit no chunk 1024.
- `ds4-iq4r16-prof.{csv,log}`, `smoke-iq4r16-ctx128.log` — candidato R16
  (bit-exato, 3,3× mais lento, rejeitado/opt-in).
- `island-q5-wmma-v2.log` — WMMA Q5 barreira-reduzido vs toktile:
  bit-exato, 0,25× (4× mais lento). Opt-in `DS4_QWEN_WMMA_Q5_V2=1`.
- `ds4-final-default-ctx2048.{csv,log}` e
  `ds4-final2-default-ctx2048.{csv,log}` — confirmações finais do default
  (35,75–35,81 t/s).

## Atenção WMMA (12/09)

- `smoke-attnwmma-ctx128.log`, `smoke-attnwmma2-ctx128.log` — trajetória
  byte-idêntica com o WMMA dense causal ativo (opt-in).
- `ds4-attnwmma-ctx2048.{csv,log}`, `ds4-attnwmma-prof.log` — 35,0 t/s,
  atenção 272,6 ms vs 203,5 ms da produção.
- `ds4-attnwmma2-prof.{csv,log}` — variante split-2 (395 ms, rejeitada).
- `attn-wmma-isa/` — stats do kernel: 256 VGPRs, 1 subgroup/SIMD, 27,6 KB LDS.
- `ds4-final3-default-ctx2048.{csv,log}` — default final (35,68 t/s).

## Atenção H4 GQA sharing (12/09, promovido)

- `ds4-attnh4-prof.{csv,log}` — perfil: atenção 109,5 ms (1,86×).
- `ds4-attnh4-ctx2048.{csv,log}`, `ds4-attnh4-default-ctx2048.{csv,log}` —
  36,43/36,54 t/s (default promovido).
- `matrix-{story,security}-attnh4.log` — matriz byte-idêntica.
- `ds4-attnh6-prof.{csv,log}` — HG=6 (110,6 ms, sem ganho).
- `smoke-attnh4-ctx128.log` — trajetória curta idêntica.

## MoE staged / hipóteses rejeitadas (12/09)

- `smoke-iq4staged-ctx128.log`, `ds4-iq4staged-prof.{csv,log}` — staging
  hoisted do IQ4: bit-exato, mas 1.019 ms vs 764 ms (rejeitado, opt-in).

## MoE down IQ4 rows16 (12/09, promovido)

- `ds4-iq4r16b-prof.{csv,log}` — perfil: down 764,3 → 684,6 ms (1,12×).
- `ds4-iq4r16b-ctx2048.{csv,log}` — autoridade com flag (37,25 t/s).
- `ds4-iq4r16b-default-ctx2048.{csv,log}` — default promovido (37,38 t/s).
- `matrix-{story,security}-iq4r16b.log` — matriz byte-idêntica.
- `ds4-moe-r16-prof.{csv,log}`, `smoke-moe-r16-ctx128.log` — IQ2 rows16
  (bit-exato, sem ganho; opt-in).

## Comparação

- `prefill-compare.md` — tabela workload × GMAC/s contra llama ub512.
- `prefill-compare-ub128.md` — idem contra llama ub128 (base do relatório).
- `prefill-compare-ub128-full.md` — idem com as tabelas cruas.

## Microbench DS4

- `island-Q5_Q8K_PACKED_WEIGHT_WORDS.log` — kernel GDN qkv/z 2560×6144.
- `island-Q6_Q8K_PACKED_WEIGHT_WORDS.log` — kernel ssm_out 6144×2560.
- `island-IQ2_GROUPED_ME.log` — MoE agrupado 2560×640, M=1..128.

## Prompt e preflight

- `story-2048-prompt.txt` — story truncado para exatamente 2.048 tokens
  (busca binária no vocabulário do GGUF).
- `story-2047-rawprompt.txt` — mesma truncagem sem o BOS para o `llama-cli`.
- `session-before.txt`, `dmesg-fc1024-ctx4096-before.txt`,
  `dmesg-prefault-count.txt` — estado da máquina/GPU antes dos runs.

## Reprodução

Ver §2 do relatório. Nenhum `amdgpu` fault/reset/timeout em toda a
campanha; a máquina foi deixada sem processos `ds4`/`llama`.
