# HANDOFF — Flake single-node do Qwen: causa raiz é hardware (memória) — 14/09/2026

## Resumo executivo

O "flake" run-a-run do Qwen4Exp em single-node (hashes `02139cf8` /
`aca76e55` / `956b2bb2`) **não é race de software e não é do QSA batched**.
É corrupção transiente de 1 bit na RAM do host, confirmada por teste de
memória dirigido: **um bit flip em ~12 GiB após ~3 min de carga** no host
`ai-terminator` (8700G/B850M, RAM em EXPO). O par TP e os resets do worker
(`HARDWARE-BLOCKER-20260912`) são a mesma classe de problema.

## 1. A/B decisivo (20 pares, 40 runs, intercalado AB/BA)

Binário `395ea3ebcf6dde90`; story2k 2025 tok; `-c4096 -n32 --temp 0 --seed 42`.

| braço | runs | `02139cf8` | `aca76e55` | `956b2bb2` | flakes |
|-------|-----:|-----------:|-----------:|-----------:|-------:|
| on  QSA batched (default)     | 20 | 19 | 1 | 0 | 1/20 |
| off `DS4_QWEN_QSA_BATCHED=0`  | 20 |  0 | 19 | 1 | 1/20 |

As taxas são idênticas (~5%). Desligar o QSA batched só troca o atrator
dominante; não elimina o flake. A hipótese B10 (QSA batched não
determinístico) explicava a **diferença determinística de trajetória**,
não a corrida. Logs normalizados de flake e run estável do mesmo braço são
byte-idênticos (mesmos dispatches, mesma velocidade, rc=0).

## 2. Bissecção determinística (v12)

- `SCALAR_PROJ=1`, `SCALAR_OUT=1`, ambos, `QSA_Q6_TILED=0`,
  `BF16_TILED=0`: todos `02139cf8` (não mudam a trajetória).
- `GDN_Q6_Q8=1`: `aca76e55` (aritmética quantizada conhecida).
- `PROJ_NOBARRIER=0`: deu `853d0c95` uma vez; v14 (20 runs) repetiu
  `02139cf8` 19x + `da9d75cc` 1x → **não é estável, não corrige**.

## 3. Perturbações internas capturadas (checksum in-stream por camada)

Infra `attn_ck` (`DS4_QWEN_TP_ATTN_TRACE_CKSUM`), sem rebuild, 49.345
registros/run (12 camadas QSA × 2056 posições × 2 kinds). 24/25 runs do
v13 são byte-idênticos (baseline `345013dc5a44b38f`).

| run | 1ª divergência | delta | registros divergentes | stdout |
|---|---|---|---|---|
| v13-off-r7 | layer 15, pos 1962, kind 0 | sum ~2 ULP | 1 (absorvida) | `aca76e55` |
| v15-r2 (`NOBARRIER=0`) | layer 47, pos 1317, kind 0 | sum ~20 ULP | 1469 (só layer 47, pos 1317→2055) | `aca76e55` |
| v16-r3 | layer 23, pos 672, kind 0 | pequeno | 19376 | `aca76e55` |
| v16-r8 | layer 31, pos 1658, kind 0 | FNV difere, sum/sumsq iguais | 1 (absorvida) | `aca76e55` |

**4/4 em `kind 0` (`attn_gated`), em (layer, posição) diferentes a cada
run**, magnitudes de 1 ULP a ~20 ULP, às vezes absorvidas pela quantização
Q8_K antes da projeção, às vezes persistindo — nenhuma flipou a saída nesses
~35 runs com ck. Esse padrão (local aleatório, valor minúsculo) não é
compatível com nenhuma race determinística dos kernels auditados
(attention compact/splitk/raw_splitk/reduce, quantize Q8_K, matvecs
Q4/Q5/Q6, BF16 tiled, sigmoid/rope/norm: sem `atomicAdd`, barreiras
corretas). Desligar `PROJ_NOBARRIER` não muda nada (v15 mantém a
perturbação).

## 4. Prova direta: memtest host

`/tmp/memtest` (fonte e log em artifact): 12 GiB, 6 threads, escrita+leitura
com padrão PRNG, executado às 14:11:35 com o ds4 rodando em paralelo.

```
MEMTEST ERRO thread=5 iter=215 off=1399266126
  esperado = cb848cdd7a11ba6c
  lido     = cb848cdd6a11ba6c
xor = 0x0000000010000000 (1 bit, bit 36; offset 1,303 GiB)
```

Erro após ~3 min de carga; sem ECC corretivo aparecendo. Um segundo teste
(48 GiB, 10 threads, máquina **ociosa**, sem ds4) reproduziu em ~1 min:

```
MEMTEST ERRO thread=7 iter=25 off=5102542028
  esperado = 85ab7523666ccbf3
  lido     = 85ab7523266ccbf3
xor = 0x0000000040000000 (1 bit, bit 30; offset 4,75 GiB)
```

Dois erros de 1 bit, em offsets (1,30 e 4,75 GiB) e posições de bit (28 e
30) diferentes, em dois testes independentes — logo é corrupção transiente
distribuída, não uma célula má fixa. Taxa observada: ~1 bit errado por
poucos TB de tráfego, compatível com ~1 erro por run do ds4 e com a taxa
de flake de ~5% (a maioria dos bits errados é absorvida; só os que caem em
near-ties do greedy flipam a trajetória).

## 5. Leitura

1. A RAM do host entrega bits errados sob carga (a 8000 MT/s EXPO). O ds4
   mantém o modelo ativo (arena GTT ~46 GiB) e o iGPU lê essa RAM; um bit
   errado em qualquer ativação/cache vira uma diferença de ULP que, num
   near-tie do greedy, flipa a trajetória — exatamente o flake observado.
2. A máquina já tem histórico documentado de resets sem MCE/EDAC sob carga
   (worker, `HARDWARE-BLOCKER-20260912`). O `plan_qwen §143.32` já dizia:
   divergência em single-node → máquina suspeita.
3. O "QSA batched não determinístico" (B10) foi um falso positivo de
   correlação: desligá-lo mudou o atrator, e com isso a exposição do
   near-tie, mas não a taxa de bits errados. A correção do TP (desligar
   batched) mascarou o sintoma naquela configuração.

## 6. Recomendação

**Ferramenta pronta:** `./memtest_stress.sh` (fonte `memtest_stress.c`) roda o
teste de RAM e mostra os erros com offset/GiB/xor/bit. Exemplos:

```bash
./memtest_stress.sh                          # 12 GiB, 6-8 threads, 10 min
./memtest_stress.sh -g 48 -t 10 -s 1800      # teste forte, 30 min
./memtest_stress.sh -g 16 -k -s 900          # conta todos os erros
```

O script mantém headroom automático de 12 GiB (20 GiB se detectar `ds4`
rodando) e nunca chega perto do OOM. A taxa de erro é intermitente: o
teste de 32 GiB/10 threads/3 min de 14/09 não pegou nenhum, enquanto os
dois erros reais saíram com 12 GiB sob carga de ds4 (~3 min) e 48 GiB
ocioso (~1 min). Para reproduzir com mais frequência, rode com `-g` grande
e/ou em paralelo com o ds4/iGPU.

1. **Baixar a RAM** (EXPO off / JEDEC 4800/5600, ou 6400) e repetir o A/B
   de 20 pares: se os flakes zerarem, fecha o diagnóstico.
2. Se ainda houver flake em JEDEC: testar um pente por vez, checar
   VSOC/IMC, e rodar memtest86+ (boot) por várias horas.
3. Nada no código do QSA precisa mudar por causa deste flake; a
   instrumentação `attn_ck` fica útil como detector de regressões de
   determinismo (baseline ck `345013…`).
4. O `stress_test.sh` do worker já trata story2k como stress de hardware;
   vale criar o equivalente local e usá-lo como gate antes de campanhas.

## Artefatos

- `v11-ab-result-20260914.txt` — A/B completo.
- `v12-bisect-summary.txt`, `v14-nobarrier-summary.txt`,
  `v15-noBarrier-tokwise-ck-summary.txt`, `v16-ck-series-summary.txt`.
- `v13-ck-perturbacoes-20260914.txt` — detalhe das perturbações.
- `memtest-20260914-1414.log`, `memtest48-20260914-1417.log`,
  `memtest-source-20260914.c` — evidência.
- Checksums ck: `/tmp/v13-ck/`, `/tmp/v15-ck/`, `/tmp/v16-ck/`.

## Atualização — 14/09/2026, tarde

O diagnóstico foi fechado sem baixar a RAM: o usuário **aumentou ligeiramente
o VDD** (mesmo EXPO) e o `memtest_stress.sh` dirigido (48 GiB, 10 threads, 960
iterações, ~46 TiB) passou **sem nenhum erro**, contra a reprodução em ~1–3
min dos dois testes anteriores. Smoke pós-fix: 10/10 single-node no atrator
`02139cf8` (0 flakes) e par base `956b2bb2…`. A corrida fica registrada como
corrupção transiente de RAM resolvida no hardware; nada no código do Qwen
precisa mudar. Ver `HANDOFF-2026-09-14-qwen-tp-promotion-gdn-kslice.md`.
