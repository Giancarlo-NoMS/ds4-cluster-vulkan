# Handoff — DeepSeek Q4_K decode M=1: Q4_K×Q8_K packed/DP4 (2026-10-08)

Implementa a campanha 1 do
[AUDIT-2026-10-07-finais-performance-readonly.md](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8: trocar o par/sum6 **Q4_K×F32** "correto porém tosco" do decode M=1 do
DeepSeek por um caminho **Q4_K×Q8_K packed/DP4** de verdade, mantendo o
contrato canônico do CPU (`ds4_quantize_row_q8_K` +
`ds4_vec_dot_q4_K_q8_K`), ownership TP-EP e ordem dos 6 slots.

**Status: implementado, gates e microbench OK, trajetória E2E qualificada,
E2E ABBA fechado e PROMOVIDO a default em 2026-10-08** (kill switch
`DS4_VK_MOE_Q4K_M1_Q8K=0` restaura o F32).

## 1. O que mudou

Dois shaders novos (M=1, sem tiles de tokens, mesmo contrato de push
constant dos irmãos F32/`pair_q4k_args_t`/`sum_q4k_args_t`):

- `vulkan/shaders/vk_moe_pair_swiglu_q4k_q8k_m1.comp` — par gate/up: lane
  `= 8*c + g` (c=256-block do grupo de 4, g=32-group), `u32` word de qs +
  `dotPacked4x8EXT`, `subgroupClusteredAdd(...,8)` reduz os 8 grupos do
  bloco **antes** da escala fp32 `(xd*d)*isum - (xd*dmin)*summs`; 8 rows
  por wave, 2 waves por WG de 64 threads; x = Q8_K (292 B/bloco); SwiGLU +
  clamp + route weight uma vez; `selected`/BDA e `tp_base/tp_count` iguais
  ao shader F32.
- `vulkan/shaders/vk_moe_sum6_q4k_q8k_m1.comp` — down: mesma malha de lanes,
  mid Q8_K por slot (292 B/bloco), acumulação dos slots em ordem (f32), com
  ownership e `addend` (shared expert).

Integração em `ds4_vulkan.c`:

- `ds4_vk_routed_moe_q4k_q8k_m1()`: quantiza x com o
  `vk_q8_k_quantize_exact` existente (bit-exato ao CPU), roda o par, quantiza
  o mid (um row por slot), roda o down. Scratch `g_moe_q8k_xq`/`_midq`
  (mesmos tensores do caminho T4, crescimento sob demanda).
- Roteamento no `ds4_vk_routed_moe_impl` para `n_tokens == 1` e
  `DS4_VK_MOE_Q4K_M1_Q8K=1`; sem o env, o F32 continua exatamente como era.
- Contador `ds4_gpu_moe_q4k_m1_count()` (novo em `ds4_gpu.h`) e log
  `MoE Q4_K M=1 Q8_K packed path active` (uma vez por rank).

Testes:

- `tests/test_vulkan_parity.c` `test_moe_q4k`: bloco M1 opt-in
  (`DS4_VK_MOE_Q4K_M1_Q8K`) contra o oráculo Q8_K do próprio harness, mais
  checagem de contador (prova que o caminho M1 rodou) e **TP-split M1**
  50/50 e 60/40 (soma das parciais dos ranks == full single-rank).
- `tests/test_vk_microbench.c`: M31 (`DS4_MB_M31_ONLY=1`) — F32 vs Q8_K no
  pipeline isolado do decode (6 experts), com oráculo local
  (`mb_q4_k_q8_k`), warm-up + loops intercalados e o probe M29 de leitura
  pura; saída em `artifacts/deepseek-q4k-m1-q8k-20261007/m31-output.txt`.
- `Makefile`: os dois shaders nas listas `VULKAN_REQUIRED_SHADER_SRCS`,
  `_HEADERS`, `_ARTIFACTS` e deps do `test_vk_microbench.o`.

## 2. Gates e resultados

- **Paridade MoE Q4_K-only: 62 checks / 0 falhas no líder (8700G) e no
  worker (8500G)**, com `mid` bit-exato vs o oráculo Q8_K e `out`
  2.77e-07; TP-split M1 OK. (Comando no §5.)
- **M31 (estado rápido, líder)**: par FP32 2.944/2.937 ms vs Q8_K M1
  0.749 ms (**3.93x**, 75.6 GB/s); sum6 FP32 1.612 ms vs 0.473 ms
  (**3.41x**, 59.8 GB/s, já incluindo o quantizador do mid); expert total
  4.549 → 1.223 ms (**3.72x**); leitura pura M29 95.9 GB/s. No estado lento
  da máquina os absolutos caem (sobe o ratio: par 9.4x, expert 7.9x).
- **E2E numérico (par, 3 runs/braço, logprobs)**: braço ON bit-determinístico
  3/3 (dlogit 0.000), OFF com a flake conhecida (0.469); cross-arm ON×OFF
  **16/16 tokens, top8 8/8, drift 0.254-0.349** (limite 1.5) — menor que a
  dispersão do próprio F32. 6/6 `verdict=OK`, zero ring resets.
  Detalhe em `artifacts/deepseek-q4k-m1-q8k-20261007/traj-compare.txt`.

## 3. E2E ABBA, promoção e smoke (2026-10-08)

Fila `queue-perf.queue` (6 runs ABBA sem dumps; 6/6 `verdict=OK`, exits 0,
zero ring resets, `M=1 Q8_K packed path active` 1/1 nos dois ranks em todos
os runs ON, `moe_q4k=774` igual nos dois braços):

| braço | prefill (mediana) | generation (mediana) | wall/avaliação |
|---|---:|---:|---:|
| F32 default | 26.38 t/s | 1.51 t/s | 706.4 ms |
| M1 Q8_K | 26.22 t/s\* | **6.29 t/s** | **169.6 ms** |

\* `m1p-on-b` (1º run pós-boot) teve prefill transitório 21.53; os outros
dois ON deram 26.40/26.22. Prefill neutro dentro do ruído.
**Ganho: 4.17x em generation / +316.6% de throughput**, colocado o par
50/50 heterogêneo dentro do envelope 180-230 ms do audit §8 para o par
homogêneo.  Resultados em
`artifacts/deepseek-q4k-m1-q8k-20261007/perf-abba.txt`.

**Promoção**: `ds4_vulkan.c` passa a ligar o M1 por default (kill switch
`DS4_VK_MOE_Q4K_M1_Q8K=0`); o gate do parity também roda por default (a
seção F32 do teste força `=0` para o contrato de referência).  Paridade
pós-promoção: **62/0 no líder e no worker** (M1) e **37/0 com `=0`**
(F32).  Smoke de aceite (`queue-def.queue`, 2/2 OK):
`m1d-def` sem env = 26.41 prefill / **6.27 generation** com M1 ativo;
`m1d-kill` com `=0` = 26.43 prefill / **1.50 generation** sem M1; zero
ring resets nos dois.

## 4. Hashes (líder = worker, sem commit)

| arquivo | SHA-256 (16) |
|---|---|
| `ds4` (promovido) | `f4e15a68a04d4ec4` |
| `ds4` opt-in (qualificação) | `a1b9f3b531545a05` (`ds4.optin-m1q8k` no worker) |
| `ds4` backup do default anterior | `f2198e9540fe39c5` (`ds4.pre-m1q8k`) |
| `vk_moe_pair_swiglu_q4k_q8k_m1.comp` | `bfa02c7731709ea3` |
| `vk_moe_sum6_q4k_q8k_m1.comp` | `049a1efdecb77072` |
| `vk_moe_pair_swiglu_q4k_q8k_m1.spv` | `147394209b9009b2` |
| `vk_moe_sum6_q4k_q8k_m1.spv` | `24bcc6fccd3362a2` |
| `ds4_vulkan.c` | `d0a2bc427a63823d` |
| `ds4_gpu.h` | `b6e3c3c9bf675209` |
| `tests/test_vulkan_parity.c` | `8cc8ae80a968f5ac` |
| `tests/test_vk_microbench.c` | `dcdc60b89294e096` |
| `Makefile` | `affb9346447bf26e` |

Backup do worker: `/root/ds4-cluster/ds4.pre-m1q8k` (`f2198e9540fe39c5`).
Backup do líder: `ds4.pre-m1q8k`.

## 5. Reprodução

```bash
# SPIR-V + build
make -j16 vulkan-shaders
make -j16 tests/test_vulkan_parity tests/test_vk_microbench
make -j16 vulkan-incremental          # ds4 de produção

# gate M1 no líder (e no worker com o test_vulkan_parity copiado)
DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_M1_Q8K=1 tests/test_vulkan_parity

# microbench
DS4_MB_M31_ONLY=1 tests/test_vk_microbench

# rodar o modelo com o caminho novo
DS4_VK_MOE_Q4K_M1_Q8K=1 scripts/tp-final-run.sh deepseek-q4k \
  docs/audits/artifacts/final-models-tp-ep-20261006/prompts/chat-long-1016.txt 16 2048
```

## 6. Estado da sessão / segurança

Nada rodando; líder e worker drenados, Xorg vivo nos dois, zero ring
resets em todos os runs (6 ABBA + 6 logprobs + 2 smoke + gates).  Nada
commitado.  O WIP anterior do repositório permanece (não limpar nem
atribuir a esta sessão).  Um `GPUVM fault` apareceu no primeiro M31 e era
bug do próprio harness de medição (span `rd` de 1024 words vs o probe
gravando até `5*1024+511` words), **corrigido no teste**; não voltou nas
repetições.  Os arquivos
`docs/audits/artifacts/deepseek-q4k-m1-q8k-20261007/` (queue-abba,
state-abba, runs, queue-perf, state-perf, runs-perf, queue-def,
state-def, runs-def, `m31-output.txt`, `traj-compare.txt`,
`perf-abba.txt`) são novos.
