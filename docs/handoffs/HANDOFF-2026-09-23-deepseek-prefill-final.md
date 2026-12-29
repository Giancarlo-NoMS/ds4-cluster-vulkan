# HANDOFF — DeepSeek V4 prefill: sessão final (2026-09-23)

Data: 2026-09-23 (-03) — a máquina ainda estava em 2026-09-22 23:xx.
Cobre os itens §4.2–§4.5 do `PROMPT-2026-09-23-deepseek-prefill-final.md`
(o §4.1, bisseção TP do F4096, tem handoff próprio:
`HANDOFF-2026-09-23-deepseek-tp-f4096-bisect.md`).

## 1. §4.2 Dequant no load (residual do rank 13) — ADIADO, com números

O caminho coopmat dequantiza os pesos Q8_0→f16 a cada chamada
(`vk_q8_0_to_f16`).  Medição no perfil TS do F1024
(`state-i/i-ts-cm-f1024.log`, binário do rank 13 + output_a):

| kernel | chamadas/chunk | µs/chamada | ms/chunk |
|---|---:|---:|---:|
| `vk_q8_0_to_f16` (pesos) | 301 | 405,1 | **121,95** |
| `vk_qwen_f32_to_f16` (ativações x) | 301 | 215,0 | 64,73 |

O total de kernels do F1024 é ~24,5 s; os 122 ms de dequant são **0,53%**
do E2E (44,7 t/s → ~44,94 t/s no melhor caso, dentro do ruído).

Custo do plumbing: pré-dequantizar **uma vez no load** exige um registro
dos tensores dense Q8 no backend (mapa `model_map+offset` → buffer f16
persistente) e mantém o caminho M=1 (decode) lendo o Q8 (ou um GEMV f16
novo).  O bloqueio real é **memória**: o conjunto Q8_0 dense do prefill é
5,62 GiB (6,146 GiB totais menos o `output.weight` de 536 MiB, que não
passa pelo coopmat); a cópia f16 é **11,24 GiB, +5,62 GiB de GTT**.  O pico
do F1024 com o binário atual é 80,86 GiB (`state-ts/ts-F1024.guard.gtt_peak`
= 86 828 167 168 B) e os tetos são 82 GiB (desktop) / 85 GiB (headless):
86,5 GiB **não cabe**.  Nem um subconjunto compensa (o maior tensor,
`attn_q_b` 1 462 MiB, vale ~0,13% por +1,46 GiB).

Decisão: **adiado** (plumbing grande, ganho de 0,5%, não cabe na memória
desta máquina).  Fica registrado para um host com mais RAM/GTT.

## 2. §4.3 Atenção coopmat (WMMA) — microbench com veredito CLARO

Shaders/medida novos (só microbench, nada de produção):

- `vulkan/shaders/vk_mb_attn_gemm.comp`: GEMM coopmat f16 16x16x16 com
  tile 16 (colunas de B) x 64 (linhas de A) por wave; modo 0 = QK^T
  (A=Q [M][hd], B=K lida ColumnMajor), modo 1 = PV (A=P [M][C], B=V
  RowMajor).  S e P **passam por memória global** (sem fusão/softmax),
  então o número é um **teto otimista** de uma flash-attention coopmat.
- `tests/test_vk_microbench.c` M16 (`DS4_MB_M16_ONLY=1`): shape real
  n_q=2048, 64 heads, hd=512, 128 raw + 512 comp = **640 chaves**, com a
  atenção de produção (densa e tiled) medida no mesmo shape.

| medida (M=131072 = 2048x64, 640 chaves) | tempo |
|---|---:|
| coopmat QK^T (K=512) | **14,455 ms** (5943 GFLOP/s) |
| coopmat PV (K=640) | **13,044 ms** (6585 GFLOP/s) |
| soma das duas GEMMs | **27,5 ms** |
| atenção de produção, kernel denso | 318,8 ms |
| atenção de produção, kernel tiled 16q/wg | 324,8 ms (+1,9% vs denso) |

**As duas GEMMs isoladas são 11,6× mais rápidas que a atenção completa**
(mesmo escrevendo/lendo S e P na memória, ~500 MB de tráfego extra).  Isso
confirma que o kernel atual é latency-bound (como J2/split-K já indicavam)
e que o coopmat tem folga de paralelismo; uma flash-attention coopmat
(softmax online + máscaras + sinks + topk) tem espaço para ganhar mesmo
pagando o round-trip de LDS do P e a cadeia serial do softmax.

**Veredito: candidato PROMISSOR, não integrado nesta sessão** (falta
orçamento; é um kernel novo grande).  Próximos passos sugeridos: protótipo
isolado por (query tile 16 x head) com S em fragmento → LDS (softmax por
linha) → P em fragmento A → PV no mesmo loop de chaves; preservar a
máscara por query e o sink; comparar com o tiled no shape real antes de
integrar.

Nota de bancada: a primeira versão do M16 usava `in_dim` como leading
dimension do B nos dois modos — no PV (V [C][hd]) isso lê fora do buffer e
derrubou o device (GPUVM fault 3× em `0x8001001e1000`, ring reset no
líder).  Corrigido (`bld = mode 0 ? in_dim : out_dim`); o M16 roda limpo
depois disso.  O `DS4_MB_M14_ONLY=1` roda M14→M15→M15b→M16 (nome do env é
misnomer) — foi assim que o bug apareceu no gate.

## 3. §4.4 F8192 long-context

Ver `state-z2/` (fila `queue-z-f8192b.queue`, guard relaxado:
`MEM_FLOOR_MIB=3300 GTT_LIMIT_GIB=85 VK_QUEUE_ALLOW_DESKTOP_BIGCTX=1`).
Números na tabela abaixo (preencher do `z-f8192-*.csv` / `queue.log`):

| F8192 | t/s | GTT pico | observação |
|---|---:|---:|---|
| `--prefill-chunk 1024` | **32,05** | 80,95 GiB (86 930 980 864 B) | rc=0; MemAvailable mín. 5 368 MiB; Xorg sobreviveu.  Baseline qualificação Q8K: 24,23 t/s → **+32%** |
| `--prefill-chunk 2048` | — | 81,78 GiB (87 817 011 200 B) | **device lost**: GPUVM page fault no líder (UTCL2/TCP) seguido de ring reset; rc=1.  **Adiado para headless**, como o prompt autoriza (o pico passou do envelope do desktop) |

Nota: o F8192 c1024 (4 chunks de 2048? não: 8 chunks de 1024) ficou no mesmo
pico do F4096 c1024 (80,95 GiB) — o KV extra do ctx 8192 é pequeno, mas o
c2048 (81,78 GiB) já não se sustenta com o Xorg vivo (o F4096 c2048 antigo
rodou a 81,72 GiB por sorte/timing; repetir com o X parado).

## 4. §4.5 Validação do binário final

Binário final = campanha J (atenção auto) + **gate TP do fill no CB**
(§4.1).  Hashes em §6 do handoff do TP.

- `DS4_VK_ALLOW_FULL_PARITY=1 tests/test_vulkan_parity` → **2002 checks,
  0 failures** (state-z/g-full.log).
- `DS4_VK_MOE_ONLY=1` → **96 checks, 0 failures** (state-z/g-moe.log).
- `DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 tests/test_vk_microbench` → T=8
  124,4 ms (1,89× vs FP32), sum6 Q8K 157,3 ms; rc=0 na re-execução
  (state-z2/g-mb14-r2.log; a primeira caiu pelo bug do M16, §2).
- Dump F1024 (`z-dumps-final/frontier_001024.logits.json`) →
  md5 `ce626fbfd489558fccdc3986c539906d`, **idêntico** ao dump default da
  era J (`v-dumps-f1024`, `o2-dumps-def`): o gate só toca o caminho TP, o
  single-node não muda um bit.
- Dump F4096 chunk 1024 (ctx 4096): `z-dumps4096/frontier_004096.logits.json`
  md5 `63fc638feff627dcf882740908ad1825`, **idêntico** a
  `q-dumps4096-def/` (mesmo config, binário 6915d7c7) — pico 80,96 GiB,
  MemAvailable mín. 5 570 MiB, Xorg vivo.  O single-chunk 4096 (pico ~84
  GiB) não foi re-rodado por segurança de memória; o gate é inerte
  single-node por construção (só age com `ds4_vk_tp_world_is_two()`).
- TP no binário final (handoff do TP): F4096 chunk 2048 37,59 t/s; F4096
  single-chunk 45,53 t/s; F1024 55,09 t/s; nenhum ring reset.

## 5. O que ficou aberto

- **Atenção coopmat**: protótipo/integração (veredito positivo no §2).
- **Dequant no load**: adiado por memória (§1).
- **Mecanismo raiz do hang do TP**: gate aplicado, mas a causa exata não foi
  isolada (§4.1); reavaliar após a reinstalação do worker.
- **F8192 chunk 2048**: adiado para headless (page fault no líder a 81,78
  GiB com o Xorg vivo); o c1024 está medido e seguro.
- O **Xorg sobreviveu** a todos os runs desta sessão (F8192 c2048 faultou
  o processo ds4, não o X).

## 6. Artefatos

`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`:
`state-tp-bisect/` (runs do TP), `state-z/` (gates), `z-dumps-final/`,
`state-z2/` (F8192), `state-z3/` + `z-dumps4096/` (dump F4096), `queue-z-*.queue`.
