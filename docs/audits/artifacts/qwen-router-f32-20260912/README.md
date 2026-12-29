# Artefatos — router F32 token-tiled (12/09/2026)

Índice da campanha do item #1 do backlog de
[SESSION_STATE-2026-09-12-qwen-prefill.md](../../handoffs/SESSION_STATE-2026-09-12-qwen-prefill.md).
Relatório: [HANDOFF-2026-09-12-qwen-router-f32-toktile.md](../../handoffs/HANDOFF-2026-09-12-qwen-router-f32-toktile.md).

## Ilhas

- `island-router-f32-production.log` — config de produção `(4,8,LDS=1)`
  re-medida após o congelamento do shader: 0,5169 ms / 324,6 GMAC/s em
  M=128 (3,31×), `max_diff=0` em M=16..512.
- `island-router-f32-sweep.log` — primeira campanha (R=1, TM=8/16/32/64):
  bit-exato, mas só 1,9×; limitado pelas leituras de ativação 4×
  duplicadas.
- `island-router-f32-rtm-sweep.log` — sweep (R,TM) sem LDS: (8,8) chega a
  258 GMAC/s (2,6×) em M=128; (4,32)/(8,16) com 128 acumuladores colapsam
  por spills.
- `island-router-f32-rtmlds-sweep.log` — campanha final (R,TM,LDS):
  produção (4,8,LDS=1) = 0,5121 ms / 327,6 GMAC/s em M=128 (**3,35×**);
  (4,16,LDS=1) vence a partir de M=256; `max_diff=0` e erro zero contra a
  referência inteira em todos os 48 pontos.

## ISA

- `isa-toktile-r4-tm8-lds1.stats.txt` — ACO stats do pipeline de produção:
  VGPRs=64, sem spills, LDS=4096 B/workgroup, 16 subgrupos/SIMD.
- `isa-toktile-r4-tm8-lds1.Assembly.txt` — assembly correspondente.

## Modelo

- `baseline-profile.log` — perfil por estágio com o router rows4
  (autoridade de partida: projection 83,453 ms/chunk).
- `routertoktile-profile.log` — perfil com o default promovido
  (projection **23,874 ms/chunk**, −59,6 ms; demais estágios inalterados).
- `routertoktile-ctx2048.{csv,log}` — autoridade promovida: 37,86 t/s /
  15,55 steady.
- `routertoktile-ctx2048-rep2.{csv,log}` — replica de confirmação: 37,89
  t/s / 15,54 steady.
- `routerrows4-ctx2048.{csv,log}` — controle com
  `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0`: 37,24 t/s / 15,56.
- `smoke-routertoktile-ctx128.log` — trace de 128 tokens, texto idêntico e
  mensagem do caminho novo.
- `matrix-{story,security}-routertoktile.log` — matriz de trajetória
  (128/512/2048/8192); texto **byte-idêntico** a
  `../qwen-prefill-20260912/matrix-{story,security}-iq4r16b.log`;
  prefill incremental story 22,81/30,40/42,98/43,00 e security
  22,92/29,83/40,15/42,26.
- `fc1024-routertoktile-profile.log` — `FULLCHUNK=1 CHUNK=1024` em ctx4096
  com o seletor TM=16: 40,90 t/s (gen 8) e projection 170,8 ms por chunk de
  1024 tokens.
