# HANDOFF — 2026-09-14 — Promoção escopo A + kslice Q6_K/GDN (TP-EP)

Status: **escopo A promovido (código/infra; defaults inalterados), flake
fechada como hardware de memória e operador Q6_K×Q8_K implementado e
integrado no GDN atrás de flag opt-in.** A decisão B (ATTN default ON)
segue fora, agora por escolha (trajetória + default de transporte), não
por flake.

Binário local+worker: `c36381679af0f6e5` (kslice Q6 token-tiled). Worker com
backups `ds4.395ea3eb.bak` e `ds4.bb0d5fc3.bak`; up >4 h, GTT 42 GiB, sem
`ds4`. Modelo em `compress=zstd:1` no Btrfs.

## 1. Flake run-a-run: fechada (VDD + memtest + smoke)

O usuário aumentou ligeiramente o VDD da RAM (EXPO) e rodou o
`memtest_stress.sh` dirigido: 48 GiB, 10 threads, **960 iterações**
(~46 TiB de tráfego) sem nenhum erro — contra ~1 bit errado por poucos TB
nos testes de 14/09 que reproduziam o problema em ~1 min (48 GiB ocioso) e
~3 min (12 GiB com ds4 em paralelo). Log:
`memtest-stress-20260914-142714.log`.

Smoke pós-fix (story2k, `-c4096 -n32 --temp 0 --seed 42`, sem instrumento):
**10/10 no atrator `02139cf8`**, 0 flakes — 7 runs com `395ea3eb` + 3 com
`bb0d5fc3` (o relink aconteceu no meio do loop; a troca está registrada).
Pré-fix a taxa era 1/7 single-node e 1/6 no par base. Par base com o
binário novo: `956b2bb2…`, 48,05/14,94 t/s — mesma trajetória do baseline.
Artefatos `v17-postfix-single-*`.

## 2. Promoção escopo A (defaults inalterados)

No tree e documentados (plan §143.38, `docs/AGENT.md`):
operador Q5_K×Q8_K kslice (escalar + rows4 q5w promovido), redução ATTN
única por camada/chunk, `tests/test_q5_kslice`, profiler
reset/reciclagem, guard de capacidade do fast gate, role ATTN no header +
flag no hello, trace de transporte/checksum in-stream, manifests por run.
Flags seguem opt-in: `DS4_QWEN_TP_ATTN_SPLIT=0`,
`DS4_QWEN_TP_GDN_SPLIT=0`. A opção B (ATTN default ON) fica pendente de
aval da trajetória (`aca76e55…` vs `956b2bb2…`) e do default de transporte.

## 3. kslice Q6_K × Q8_K e split GDN (novo)

**Operador.** `ds4_gpu_matmul_q6_k_q8_k_kslice_tensor` (ds4_gpu.h/
ds4_vulkan.c) com três espelhos do operador full:
- `vulkan/shaders/vk_matvec_q6_k_q8_k_kslice.comp` (escalar);
- `vulkan/shaders/vk_matvec_q6_k_q8_k_kslice_rows4_q6w_direct2.comp`
  (rows4 direct-activation bsum, para n_tokens < 16);
- `vulkan/shaders/vk_matvec_q6_k_q8_k_kslice_dp4_rows4_toktile.comp`
  (token-tiled tm=16/32 — **é o caminho de produção para n_tokens>=16**,
  o mesmo que o full usa via `matvec_k_q8_common`; sem ele o split decodifica
  o peso por token e o prefill cai 16%).
Batched por `n_tokens` (grid Y); `k_off/k_cnt` múltiplos de 256; janela cheia
bit-idêntica ao full. Bench direct2: full-q8k 0,1714 ms vs kslice-half
0,0899 ms.

**Ilha.** `tests/test_q6_kslice` (Makefile próprio): 10 geometrias em
processos separados (6144→2560 e 1024→130; aleatório e cancelamento;
escalar/direct2/toktile; n_tok=1/3/5/17/64), referência CPU double, NaN/Inf,
janela cheia bit-idêntica, half-sum e partição em bordas de super-bloco com
escala de |termos| da CPU. **PASS 10/10**. Regressão Q5: `tests/test_q5_kslice`
PASS (sem mudanças no caminho Q5).

**Integração.** `qwen_vulkan_gdn_recurrence_batch` (caminho batched) com
`DS4_QWEN_TP_GDN_SPLIT=1`: quantiza `batch_gdn_out_gpu` inteiro em Q8_K
(`gdn_out_q8_k_gpu`, já dimensionado por batch) e chama o kslice de metade
dos super-blocos; `qwen_vulkan_gdn_ssm_out_tp_exchange` reduz uma vez por
camada/chunk no slot ATTN (camada GDN nunca dispara ATTN), reusando
`batch_atn_partials_gpu`; tag de trace `ds4_tp_attn_trace_tag(layer,pos)`.
Hello ganhou `DS4_TP_HELLO_QWEN_GDN_SPLIT` (1u << 3) e rejeita assimetria.
Só prefill (`n_tokens >= 2`); decode segue replicado (Etapa 4).

**Par story2k all-fast** (`FAST_MAX_ROWS=64 FAST_RING=4`):
| run | hash stdout | prefill | gen |
|---|---|---:|---:|
| base | `956b2bb2…` | 48,05 | 14,94 |
| GDN split r1 (direct2) | `02139cf8…` (125 B) | 40,27 | 15,13 |
| GDN split r2 (direct2) | `02139cf8…` | 40,32 | 15,04 |
| GDN split r3 (toktile) | `02139cf8…` | **44,41** | 15,10 |
| ATTN+GDN split r2 (toktile) | `0052304c…` | 44,79 | 14,99 |

3/3 determinístico no GDN, split ativo nos 2 ranks, zero falhas de gate.
Com o espelho token-tiled o custo do boundary cai de −16% para **−7,6% no
prefill** (36 gates/chunk ainda engolem parte do ganho do kslice; o ATTN paga
com 12). O flag fica default 0 — amortizar o boundary (chunk maior, pipeline
da redução ou partição por value heads) antes de qualquer default.

## 4. Próximos passos

1. **Amortizar o boundary GDN** (o único item que impede o default): ring
   de parciais por token vs gate por camada/chunk; ou chunk maior; medir
   com o profiler (`batch_gdn_ssm_out`/`batch_gdn_recurrence`). Referência:
   toktile 44,4 vs base 48,1 t/s.
2. **HC** com o mesmo molde (KS Q8_0/kslice + redução própria), por último.
3. **Decisão B do ATTN** quando houver aval de trajetória/transporte.
4. Opcional: repetir o A/B de 20 pares pós-VDD para confirmar 0 flakes com
   n maior (o smoke de 10 + pair base já fechou a atribuição).

## 5. Comandos de campo

```bash
cd /home/terminator/ds4
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
head -c 9060 tests/long_context_story_prompt.txt > /tmp/story2k.txt

# build incremental (mesmos CFLAGS do handoff anterior)
make build/vulkan/obj/ds4.o build/vulkan/obj/ds4_tp.o build/vulkan/obj/ds4_vulkan.o
make ds4 CORE_OBJS="build/vulkan/obj/ds4.o build/vulkan/obj/ds4_qwen4exp.o \
  build/vulkan/obj/ds4_distributed.o build/vulkan/obj/ds4_tp.o \
  build/vulkan/obj/ds4_ssd.o build/vulkan/obj/ds4_layer_pack.o \
  build/vulkan/obj/ds4_vulkan.o build/vulkan/obj/vulkan/vk_setup.o \
  build/vulkan/obj/vulkan/vk_mem.o build/vulkan/obj/vulkan/vk_pipeline.o \
  build/vulkan/obj/vulkan/ds4_vk_stubs.o" \
  CFLAGS="-O3 -ffast-math -g -march=native -Wall -Wextra -std=c99 \
  -D_GNU_SOURCE -fno-finite-math-only -DDS4_VULKAN_BUILD -I. -Ivulkan -MMD -MP" \
  DS4_LINK="cc" DS4_LINK_LIBS="-lm -pthread -lvulkan"

# ilhas
make tests/test_q5_kslice tests/test_q6_kslice
./tests/test_q5_kslice && ./tests/test_q6_kslice
TEST_Q5_BENCH=1 ./tests/test_q5_kslice
TEST_Q6_BENCH=1 ./tests/test_q6_kslice

# single-node (determinismo)
./ds4 --vulkan --raw -m "$M" --prompt-file /tmp/story2k.txt -c 4096 -n 32 \
  --temp 0 --seed 42

# par base / GDN split (sempre com monitor)
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
ENVFAST="DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4"
setsid env PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  TPENV="$ENVFAST" "$ART/run_with_monitor.sh" v18-base-story2k-r2 \
  /tmp/story2k.txt --transport rdma
setsid env PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  TPENV="DS4_QWEN_TP_GDN_SPLIT=1 $ENVFAST" \
  "$ART/run_with_monitor.sh" v18-gdn-split-story2k-r3 \
  /tmp/story2k.txt --transport rdma

# sync do binário (backup antes)
ssh root@10.10.10.2 'cd /home/giancarlo/ds4 && cp -p ds4 ds4.c3638167.bak'
rsync -a --no-owner --no-group ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4
```

## 6. Artefatos desta sessão

Na pasta da campanha `.../v4-20260912/`:
`v17-postfix-smoke-single.sh` + `v17-postfix-single-r1..r10.{log,stdout}` +
`v17-postfix-single-summary.txt`; `v18-q6-kslice-island.log`,
`v18-q5-kslice-regression.log`; `v18-base-story2k-r1-*`,
`v18-gdn-split-story2k-r1/r2/r3-*`, `v18-attn-gdn-split-story2k-r1/r2-*`
(logs, stdout, manifests, telemetria, dmesg). Memtest:
`memtest-stress-20260914-142714.log`.

## 7. Arquivos tocados

`ds4_gpu.h`, `ds4_vulkan.c`, `ds4_tp.c`, `ds4.c`, `Makefile`,
`tests/test_q6_kslice.c` (novo), 3 shaders Q6 kslice (novos),
`plan_qwen.md` (§143.38), `docs/AGENT.md`, este handoff.
