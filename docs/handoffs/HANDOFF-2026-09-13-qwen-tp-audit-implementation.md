# HANDOFF — 2026-09-13/14 — Qwen TP-EP: auditoria implementada e atribuição da flake

Status: **auditoria de retomada implementada (etapas 0, 1 e 3 + instrumentação
da etapa 2). O split ATTN está correto e sem regressão; a divergência
run-a-run foi atribuída ao caminho base/máquina (reproduz em single-node) e
NÃO ao split.** Promoção pendente de decisão de escopo (código × default).
Para retomar amanhã: §7 (comandos) e §6 (decisões pendentes).

> **Resolvido em 14/09:** escopo A promovido (defaults inalterados), flake
> fechada como hardware (VDD) e kslice Q6_K/GDN implementado — ver
> [HANDOFF-2026-09-14-qwen-tp-promotion-gdn-kslice.md](HANDOFF-2026-09-14-qwen-tp-promotion-gdn-kslice.md).

Binário local+worker: `395ea3ebcf6dde9099ca3491eda7e3c3b7cf782ce8a1dc4b3fbee8055d163e40`.
Worker up >6 h, GTT 42 GiB, sem `ds4`. Modelo em `compress=zstd:1` no Btrfs.

## 1. O que foi implementado (a partir da AUDIT-2026-09-13-qwen-tp-retomada)

**A1 — operador de produção Q5_K × Q8_K.**
`ds4_gpu_matmul_q5_k_q8_k_kslice_tensor` (ds4_gpu.h/ds4_vulkan.c) com dois
shaders:
- `vulkan/shaders/vk_matvec_q5_k_q8_k_kslice.comp` (espelho escalar);
- `vulkan/shaders/vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w.comp`
  (espelho do kernel **promovido** rows4 packed-act q5w; janela cheia
  bit-idêntica ao full).
Ativação completa de 6144 quantizada Q8_K igual nos 2 ranks
(`ds4_gpu_qwen_quantize_q8_k_tensor`), janela de blocos completos de 256.
O split QSA (`qwen_vulkan_full_attention_device`) deixou o caminho F32.

**Etapa 3 — uma redução ATTN por camada e chunk.**
Flag `defer` no caminho token-wise: cada token grava só o parcial
(`batch_gdn_block_out_gpu`) e ao fim da camada um único gate ATTN com
`rows=n_tokens` (peer `batch_atn_partials_gpu`) reduz antes do HC combine.
Story2k chunk64: 384 gates no prefill em vez de 24.144.

**A2 — teste-gate.** `tests/test_q5_kslice` reescrito: referência CPU double
de linha inteira, bit 31 do F16 correto, 6 geometrias em processos separados
(6144→2560 e 1024→130; aleatório e cancelamento; escalar e promovida),
comparação de todas as saídas, NaN/Inf, retornos/alocações, janela cheia
exata, partição em bordas, tolerância por magnitude
(`5e-5·Σ|termos| + 1e-5·|ref|`). Também valida o checksum in-stream e tem
stress (`TEST_Q5_STRESS=1`).

**A4 — profiler.** Pool com `VK_QUERY_POOL_CREATE_RESET_BIT_KHR` + reset
explícito, 256K pares, reciclagem do range em ordem de fila (fim do
"capacity exhausted" truncando o perfil).

**A5/A6 — transporte.** Guard valida rows/ring/stride/slab e teto de 1 MiB;
gate ATTN carrega role/layer/posição no `proposal_id`
(`DS4_TP_ATTN_TRACE_TAG`); o hello ganhou
`DS4_TP_HELLO_QWEN_ATTN_SPLIT` e rejeita config assimétrica antes da
inferência.

**A8 — observabilidade.** Allowlist atualizada (inclui TRACE/TRACE_CKSUM);
mensagem do QSA batched corrigida; `run_with_monitor.sh` grava
`<label>-manifest.txt` (hashes de binário/fontes/shaders, modelo, env dos 2
ranks, cap, kernel).

**Etapa 2 — instrumentação.**
- `DS4_QWEN_TP_ATTN_TRACE=<arq>`: FNV local/peer por gate no transporte
  (ds4_tp.c), ring + dump no exit.
- `DS4_QWEN_TP_ATTN_TRACE_CKSUM=<arq>`: checksums **in-stream**
  (`vk_checksum_f32.comp` + `ds4_gpu_checksum_f32_tensor`) de input,
  ativação Q8_K, parcial local e merged por gate; zero readback durante o
  run; flush no teardown do scratch.

## 2. Medições

**Ilha (`tests/test_q5_kslice`)**: PASS 6/6; `cksum_check=PASS`; stress
5000 iters `mismatches=0`. Bench: full-q8k 0,108 ms vs kslice-half
0,0574 ms (2×half=0,115).

**story2k, chunk64, all-fast (`FAST_MAX_ROWS=64 FAST_RING=4`)**:

| config | prefill t/s | gen t/s | stdout |
|---|---:|---:|---|
| base (6 runs limpos) | 47,09–47,18 | 15,12–15,38 | `956b2bb2…` 5/6; 1× `aca76e55…` |
| split (9+ runs) | 47,31–47,64 | 14,98–15,26 | `aca76e55…` dominante; 1× `17cac00f…` |
| single-node (7 runs) | 54,67–55,34 | 15,31–15,48 | `02139cf8…` 6/7; 1× `c31e7577…` |

**ENSO N=32 split**: `fe531f40…` (idêntico ao base).
**Perfil GPU (10 janelas, base → split)**: `batch_qsa_out` 807,6 → 435,7 ms
(−46%); `batch_attn_qsa` 4052,8 → 3954,3; `qsa_proj`/`gdn`/`moe` inalterados.
**Trace transporte**: 756 gates/run, local do rank0 == peer no rank1 e
vice-versa, 756/756.

## 3. A divergência run-a-run (achado principal)

- Reproduz **em single-node** (1/7), no **base TP** (1/6, e e5/e7 com
  checksum) e no split (1/8). Portanto **não é do split** (nem vocab, nem
  shared, nem attn).
- No split, a primeira diferença (vs a trajetória dominante) foi localizada
  em **layer 31, token 144, parcial do rank0** (input kind0 idêntico;
  worker só difere no merged) — valores bimodais 2,0501647 × 2,04955339.
  No base, as primeiras diferenças foram em layer 19/731 e layer 3/992
  (inputs), i.e., o glitch nasce em região não instrumentada
  (GDN/MoE/HC) ou antes.
- Kernels determinísticos isolados: stress 5000× quantize+kslice sem
  mismatch; barreiras e semântica shared conferidas no SPIR-V
  (`OpControlBarrier … 264`).
- Assinatura: raro, localização varia entre runs, sensível a timing
  (mudar o command stream mascara), sem erro de gate/transporte.
- **Modelo/storage**: sha256 das 3 partes idêntico nos 2 nós
  (`a4f3b21e…`, `2e3bf1ee…`, `ec8c1067…`), leitura completa de 79 GB,
  sem csum nova. Btrfs: 275 `corruption_errs` no líder (pré-existentes,
  provavelmente journal) e 1 no worker; NVMe SMART: 0 media integrity
  errors, 6.148 error-log entries, 381 unsafe shutdowns.
- Sem ECC/EDAC exposto; sem MCE no boot atual.
- Posição do usuário (13/09): a instabilidade veio das tentativas de
  ajuste de OC e **foi resolvida**; rodar a 6000 MT/s está fora de questão.
- Leitura: ou race latente no caminho base, ou corrupção silenciosa de
  máquina. O smoke pós-fix (§6) decide se a taxa caiu.

## 4. Estado do transporte (pré-requisito do split)

O ring do fast gate só tolera uma classe de payload por conexão. Para o
split ATTN (ATTN 1 row + FFN rows no mesmo run) use **ou**:
- all-fast: `DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4`
  (todos os gates ≤64 rows no fast path; ring cabe no slab), **ou**
- uniform legacy: `DS4_QWEN_RDMA_FAST_GATE=0`.
Default (rows=16) é inseguro; o guard em
`qwen_vulkan_tp_attn_split_enabled()` detecta e cai no matvec replicado com
aviso. O hello rejeita flags assimétricas.

## 5. Decisões pendentes (discutidas, não implementadas)

1. **Escopo da promoção**:
   - **(A) código/infra** (recomendado): mergear operador, redução por
     chunk, teste-gate, profiler, trace, guard, manifests; defaults
     inalterados (`DS4_QWEN_TP_ATTN_SPLIT=0`, `VOCAB_SPLIT=0`,
     `SHARED_SPLIT=0`).
   - **(B) default ON**: exige (i) smoke de determinismo pós-fix, (ii)
     decisão sobre o default do transporte (rows=64/ring=4 ou negociação no
     hello), (iii) aval para a mudança de trajetória (`aca76e55…` vs
     `956b2bb2…`), (iv) matriz de IDs top-1 ENSO/story64/story1k.
2. **Encerramento da Etapa 2**: como **atribuição** (não fix): "não é o
   split; reproduz no base/single-node; kernels determinísticos; modelo
   hash-idêntico". O fix de hardware/OC é do usuário; o gate de retomada é o
   smoke pós-fix (§6.1).
3. **Próximo desenvolvimento**: GDN com o mesmo molde (kslice **Q6_K** +
   redução por chunk; estado replicado primeiro, particionamento por value
   heads depois). HC por último. Só depois decidir decode/GDN pelo custo
   medido do boundary (audit §6/§7 Etapa 4).

## 6. Próximos passos (amanhã)

1. **Smoke de determinismo pós-fix** (o usuário diz ter resolvido a
   instabilidade): 10× single-node + 10× par base, mesmo binário, sem
   instrumento; contar divergências. Comparar com 1/7 e 1/6 de hoje.
2. **Decidir escopo A/B** e, se A, atualizar `plan_qwen.md`/handoff com o
   texto final e dar por encerrada a Etapa 2 como atribuição.
3. **GDN**: implementar `vk_matvec_q6_k_q8_k_kslice` (espelho do rows4 q5w
   promovido do Q6_K) + `ds4_gpu_matmul_q6_k_q8_k_kslice_tensor`; ilha no
   `tests/test_q5_kslice` (ou teste irmão); integração em
   `qwen_vulkan_gdn_matvec_tensor_ex`/`qwen_vulkan_gdn_frontend_batch` atrás
   de flag própria; redução por chunk como no QSA.
4. **HC**: só depois, com as reduções de norm/down tratadas como
   boundaries próprios.

## 7. Comandos para retomar

```bash
cd /home/terminator/ds4
# build (incremental; usar make vulkan se preferir rebuild completo)
make build/vulkan/obj/ds4.o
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
make tests/test_q5_kslice && ./tests/test_q5_kslice
TEST_Q5_BENCH=1 ./tests/test_q5_kslice
TEST_Q5_STRESS=1 TEST_Q5_STRESS_ITERS=5000 ./tests/test_q5_kslice

# par (story2k, split, all-fast) — sempre com monitor
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
label=v8-split-story2k-r1
setsid env PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  TPENV="DS4_QWEN_TP_ATTN_SPLIT=1 DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4" \
  "$ART/run_with_monitor.sh" "$label" /tmp/story2k.txt --transport rdma

# single-node (controle de determinismo)
M=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
./ds4 --vulkan --raw -m "$M" --prompt-file /tmp/story2k.txt -c 4096 -n 32 --temp 0 --seed 42

# sync do binário (backup antes)
ssh root@10.10.10.2 'cd /home/giancarlo/ds4 && cp -p ds4 ds4.395ea3eb.bak'
rsync -a --no-owner --no-group ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4
```

Regras de campo: worker up ≥2 min, `mem_info_gtt_total == 45097156608`,
sem `ds4`; binários idênticos nos 2 nós (manifest por run); reset do worker
→ registrar no `HARDWARE-BLOCKER-20260912.md` e esperar o boot.

## 8. Artefatos desta sessão

Em `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`:
`v7-attn-q8k-*` (base/split/prof/ENSO), `v7-attn-ck-*` e `v7-attn-ck3-*`
(split com checksum), `v7-attn-ckbase-*` (base TP com checksum),
`v7-attn-cleanbase-*` (base sem instrumento), `v7-attn-q8k-trace-*`
(trace de transporte), `single-ck-*` em `/tmp` (single-node),
`v7-attn-*-manifest.txt` por run.

## 9. Arquivos tocados

`ds4.c`, `ds4_gpu.h`, `ds4_vulkan.c`, `ds4_tp.c`, `ds4_tp.h`,
`vulkan/vk_pipeline.c`, `Makefile`, `tests/test_q5_kslice.c`,
`vulkan/shaders/vk_matvec_q5_k_q8_k_kslice{,_rows4_packed_act_q5w}.comp`,
`vulkan/shaders/vk_checksum_f32.comp`, `plan_qwen.md` (§143.34/§143.35),
`docs/handoffs/HANDOFF-2026-09-13-qwen-tp-attn-split.md` (§6),
`run_with_monitor.sh` (manifest).
