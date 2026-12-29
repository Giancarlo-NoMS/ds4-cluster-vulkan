# Artefatos — HC Q8_0 token-tiled (12/09/2026)

Índice da campanha do item #2 do backlog de
[SESSION_STATE-2026-09-12-qwen-prefill.md](../../handoffs/SESSION_STATE-2026-09-12-qwen-prefill.md).
Relatório: [HANDOFF-2026-09-12-qwen-hc-q8-toktile.md](../../handoffs/HANDOFF-2026-09-12-qwen-hc-q8-toktile.md).

## Ilhas

- `island-q8-toktile-sweep.log` — primeira varredura (2 linhas × 32 tokens
  e vizinhas): bit-exata mas não ganhava; levou ao diagnóstico de
  instruction count no ISA.
- `island-q8-toktile-prodorder.log` — v1 sem hoist das conversões
  int→float (down 0,971×, up 0,803× em (2,32)); rejeitada.
- `island-q8-toktile-hoisted.log` — v1 com o hoist no load: down 1,28×,
  up 1,17× em (2,32), `max_diff=0`.
- `island-q8-toktile-final.log` — varredura estendida ao shape shared
  `[640→2560]`: down 1,28×, up 1,17×, shared 1,31×.
- `island-q8-toktile-geometry.log` — re-execução focada (13/09) das 8
  geometrias de produção em 3 shapes × M=128/256/512, base 2×32.  Produção
  `(5,12)` para contração (down 1,465/1,458/1,432×) e `(3,16)` para
  expansão (up 1,225/1,224/1,223×; shared 1,326/1,339/1,348×);
  `max_diff=0` em todas as linhas.  (A linha `up n_tok=512 rr=5 tr=12` foi
  partida por um log intercalado do alocador — valor 1,122.)
- `island-q8a-sweep.log`, `island-q8a-hoisted.log` — ativação Q8_0
  compacta (`vk_matvec_q8_0_q8a.comp`): bit-exata, mas ≤0,93× em
  (2,32)/(2,16); melhor 1,23× em (4,16) — abaixo do kernel com ativação
  F32 na mesma geometria.  Rejeitada; não wired.

## ISA

- `isa-q8toktile-r5-t12.stats.txt` — ACO stats da geometria de contração:
  VGPRs=96, SGPRs=108, sem spills, LDS=0, 10 subgrupos/SIMD.
- `isa-q8toktile-r3-t16.stats.txt` — geometria de expansão: VGPRs=128,
  SGPRs=108, sem spills, LDS=0, 8 subgrupos/SIMD.
- (comparação) v1 sem hoist: corpo com 2185 instruções para 512 FMA;
  264 `v_cvt_f32_i32` e 460 `s_delay_alu` no loop interno.

## Modelo

- `hc-breakdown-profile.log` — perfil baseline (2×32) com os markers
  `batch_hc_*`: down 94,06 / up 116,86 / shared down 21,51 ms.
- `q8toktile-profile.log` — primeira passada com o toktile (seletor único
  4×8).
- `q8toktile-r3t16-profile.log` — geometria única (3,16).
- `q8toktile-final-profile.log` — default promovido com seletor por forma:
  down **63,55**, up **95,62**, shared down **16,21** ms; chunk GPU mediano
  2,66 s (pré-Q8 2,72 s).
- `hc-wmma-probe.log` — probe do opt-in
  `DS4_QWEN_EXPERIMENTAL_INT8_WMMA_HC_DOWN=1`: soma HC 549,6→475,4 ms mas
  down 70,1 vs 63,6 do toktile; rejeitado.
- `q8toktile-default-ctx2048.{csv,log}` — autoridade promovida:
  38,46 t/s / 15,45 steady.
- `q8toktile-default-ctx2048-rep2.{csv,log}` — rep 2: 38,51 / 15,43.
- `q8toktile-default3-ctx2048.{csv,log}` — rep 3 (13/09): 38,20 / 15,46.
- `q8toktile-rollback-ctx2048.{csv,log}` — controle
  `DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0`: 37,53 / 15,56.
- `q8toktile-rollback2-ctx2048.{csv,log}` — rep 2 (13/09): 37,61 / 15,57.
- `matrix-{story,security}-q8toktile.log` — matriz de trajetória
  (128/512/2048/8192); texto **byte-idêntico** a
  `../qwen-router-f32-20260912/matrix-{story,security}-routertoktile.log`
  (reconferido em 13/09).
- `fc1024-q8toktile-profile.log` — `FULLCHUNK=1 CHUNK=1024` em ctx4096
  (gen 8) com o default: 41,60 t/s (vs 40,90 do default triplo) e
  mensagem do seletor `rr=5 tr=12`; HC em ~3,7 %/2,5 %/0,6 % do tempo de
  GPU na janela.
