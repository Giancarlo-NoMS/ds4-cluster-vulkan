# Implementação dos GGUFs finais (DeepSeek Q4_K e Qwen Q8_0) no par TP-EP

Data: 2026-10-06. Documento de implementação e qualificação do trabalho
pedido em [AUDIT-2026-10-06-modelos-finais-tp-ep.md](../audits/AUDIT-2026-10-06-modelos-finais-tp-ep.md).
Diretrizes respeitadas: cluster obrigatório, **split fixo 50/50**, **PLE Q8
ativo por padrão no Qwen** (streaming de linhas), **testes com Xorg ativo**,
ctx ≤ 2048 no desktop, fila destacada e guard nos dois nós.

Binário desta sessão: **`ds4` = `84f025408a692069`** (líder e worker
sincronizados).  Fontes: `ds4.c`=`28cd060fc8bf01f2`,
`ds4_vulkan.c`=`02d531bd92782dd3`, `ds4_gpu.h`=`dfb7d86cf6bd8683`,
`tests/test_vulkan_parity`=`348e2ac02d608ce9`,
`vk_moe_sum6_q4k.comp`=`0fdbdcfc8dcfec13`,
`vk_moe_pair_swiglu_q4k_q8k_t4.comp`=`885a9921316fb72a`,
`vk_moe_down_tile_q4k_q8k.comp`=`30dd4234191c536b`,
`vk_matvec_q8_0_f32_selected.comp`=`756ab80f30b65818`,
`scripts/tp-final-run.sh`=`d49888b705f8cc18`.  Nada commitado.

## 1. O que foi implementado

### DeepSeek (D01–D04)

- **D01 — MoE Q4_K alcançável no Vulkan.** O dispatcher genérico
  `ds4_vk_routed_moe_impl` agora aceita `gate/up/down = Q4_K` e despacha os
  shaders preservados `vk_moe_pair_swiglu_q4k` (par gate/up + SwiGLU + peso
  de rota) e `vk_moe_sum6_q4k` (down somado por slot), com os campos
  `tp_base/tp_count` de ownership EP.  Os shaders foram registrados no
  Makefile e incluídos no backend.
- **Grafo.** `glm_graph_layer_uses_generic_routed_moe` passa a rotear
  Q4_K/Q4_K/Q4_K para o mesmo entrypoint one/batch usado pelo par
  (rebase interno), em vez dos kernels GLM (stubs no Vulkan).
- **Contador de dispatch real** (`moe_q4k=`) no relatório
  `ds4: dispatch counters` e linha de configuração efetiva na primeira
  chamada (C12).
- **Contrato numérico (D02):** os shaders Q4_K existentes usam **F32**
  direto.  É a etapa de desenvolvimento documentada pelo audit (o canônico
  CPU é Q4_K×Q8_K); a paridade foi validada contra o oráculo F32
  (`dot_q4_k_row_ref`).  A troca para Q4_K×Q8_K fica como item aberto (§5).
- **Ownership EP (D03):** coberto pelo teste novo com 50/50 e 60/40,
  sentinelas remotos e slots inválidos; o suporte DSpark IQ2/Q2 continua no
  caminho antigo.

### Qwen (Q01–Q06)

- **Q01 — prewarm por dtype.** O prewarm obrigatório de `ssm_out` agora
  prepara somente os tensores elegíveis pelo mesmo predicado da execução
  (família Q6_K com shape esperado).  O target Q8_0 segue o kernel Q8
  existente, sem exigir cache Q6 nem abortar a sessão.
- **Q02 — experts Q8_0 selected em decode e prefill EP.**
  - Shader novo `vk_matvec_q8_0_f32_selected.comp` (wave32, 4 linhas/WG,
    stride ou tabela de bases por expert, contrato Q8_0×F32 do oráculo CPU
    `qwen_row_dot`).
  - Wrapper `ds4_gpu_matmul_q8_0_f32_selected_bases_tensor` (mesma ABI do
    IQ4_NL F32, com flag `x_per_slot` para gate/up por token e down por
    slot).
  - `qwen_vulkan_moe_experts` (decode) e `qwen_vulkan_moe_batch_tp`
    (prefill EP) executam a cadeia Q8_0: gate/up selected F32 → SwiGLU →
    down selected F32 → redução ponderada, com sentinelas remotos zerados.
  - Oráculo CPU `qwen_moe_routed_cpu_reference` estendido para Q8_0×F32.
- **Q03 — PLE Q8_0 com leitura limitada.** Decoder `qwen_ple_dequant_q8_0_row`
  (170 B/linha, base não alinhada) + dispatch por dtype em todos os leitores
  (pool persistente, reader temporário, mmap/fast, batch, resident);
  `qwen_vulkan_ple_prepare`/`_batch` aceitam Q8_0 e forçam staging host (o
  gather GPU continua IQ4-only e não é usado para Q8); preload resident
  valida o dtype e continua recusado por budget; sidecar é dtype-agnóstico.
  `DS4_QWEN_PLE_RESIDENT=0` na referência, PLE ativo por padrão.
- **Q04/Q05 — contratos densos.** Q8_0 passou a ser dtype de produção em
  `qwen_vulkan_matvec_type_supported` (não depende mais de
  `DS4_QWEN_VULKAN_MATVEC_DENSE`); token embedding Q8_0 no
  `ds4_gpu_embed_tokens_quant_tensor`/`_token_quant_tensor` (get_rows Q8_0);
  HC **inject** Q8_0 nos três mixers (device, batch e token) via
  `qwen_vulkan_hc_inject_matmul`; shared Q8 usa a ativação F32 direta na
  cadeia de device (sem input host).
- **Q06 — defaults.** EP, PLE ativo, vocab-split/shared-split ON; splits
  densos QSA/GDN continuam OFF (os caminhos Q5/Q6 não foram reabilitados).

### Comum (C01–C12)

- **C02 — plano e admissão por rank.** O plano impresso
  (`ds4: memory: ... target model ... + graph buffers ... = planned`) agora
  é chunk-aware (o DeepSeek Q4_K em ctx 2048 com `--prefill-chunk 512` planeja
  **81,42 GiB** em vez de 83,02).  A admissão ganhou piso **medido**: com
  chunk físico explícito e Xorg vivo, o piso de margem cai de 8 GiB para
  **5 GiB** (medido: GTT pico 80,4 GiB e MemAvailable mínimo 6,6 GiB no
  run 50/50 ctx 2048); `DS4_MEMORY_MARGIN_GIB` só pode subir o piso.  O
  guard externo (82 GiB/5000 MiB) continua sendo o limite de segurança.
- **C03 — recusa antecipada de dtype.** `ds4_vk_model_dtypes_covered`
  rejeita, antes da cópia da arena, experts DeepSeek fora de
  IQ2_XXS×Q2_K ou Q4_K×Q4_K, experts Qwen fora de IQ2_XS/IQ3_XXS×IQ4_NL ou
  Q8_0×Q8_0, e tabela PLE fora de IQ4_NL/Q8_0.
- **C09 — harness final.** `scripts/tp-final-run.sh`: paths finais
  (DeepSeek 1 parte, Qwen 6 partes), split 50/50 default, detecção
  automática do RDMA ativo por rank (`rocep11s0f0` no líder,
  `rocep1s0f0` no worker; GID 4), ctx ≤ 2048, PLE resident off, chunk físico
  512 no DeepSeek, stdout separado (`stdout.txt`), dump opcional de logits,
  telemetria (GTT/mem/ring/exit/hashes/counters) nos dois ranks.

## 2. Gates de operadores (isolados)

| Gate | Resultado |
|---|---|
| `DS4_VK_MOE_ONLY=1 tests/test_vulkan_parity` (IQ2 + Q4_K one/batch/TP 50 e 60) | **126 checks, 0 falhas** |
| `DS4_VK_QWEN_MOE_BATCH_ONLY=1` (IQ2_XS/IQ3_XXS + Q8_0 selected, bases e stride, sentinela EP) | **15501 checks, 0 falhas** |
| `DS4_VK_QWEN_Q8_SELECTED_ONLY=1` (Q8_0 real geometry 2560→640→2560) | **23 checks, 0 falhas** |
| `DS4_VK_HC_NM_ONLY=1` | 8 checks, 0 falhas |

A suíte completa `DS4_VK_ALLOW_FULL_PARITY=1` reproduz um **GPUVM fault
pré-existente** no meio da sequência (mesmo endereço e mesmo ponto nos dois
runs, `test_hc_norm_mix` isolado passa 8/0); o defeito é anterior a esta
sessão e está registrado como pendência de infraestrutura, não do suporte
Q4/Q8.

## 3. Smokes E2E no par (50/50, Xorg ativo, admissão real)

Artefatos: `docs/audits/artifacts/final-models-tp-ep-20261006/runs/` e
`state-*/`.

| Run | ctx | tokens | veredito | GTT pico | MemAvail mín | kernel | t/s (prefill/gen) |
|---|---|---|---|---|---|---|---|
| `ds4k-smoke-f512` | 512 | 16 | OK | 80,4 GiB* | 6,2 GiB* | `moe_q4k=1376` L+W | 1,76 / 1,65 |
| `ds4k-smoke-f2048` | 2048 | 32 | OK | 80,4 GiB | 6,6 GiB | `moe_q4k=1376` L+W | 1,77 / 1,62 |
| `ds4k-admit-f2048` (sem SKIP) | 2048 | 8 | OK | — | — | `moe_q4k=344` L+W | 1,76 / 1,73 |
| `ds4k-gen1/gen2` (repetição) | 2048 | 16 | OK 2/2 | — | — | `moe_q4k` L+W | 1,77 / 1,63 |
| `qwen-q8-smoke-f512` | 512 | 16 | OK | — | — | `Q8_0 selected` L+W | 8,40 / 8,46 |
| `qwen-q8-smoke-f2048` | 2048 | 16 | OK | 68,2 GiB | 25,3 GiB | `Q8_0 selected` L+W | 8,39 / 6,50 |
| `qwen-q8-admit-f2048` (sem SKIP) | 2048 | 8 | OK | — | — | `Q8_0 selected` L+W | 7,96 / 6,83 |
| `qwen-q8-gen1/gen2` (repetição) | 2048 | 16 | OK 2/2 | — | — | `Q8_0 selected` L+W | 8,39 / 6,50 |
| `iq2-long` (controle IQ2, ~800 tok) | 2048 | 8 | OK | — | — | IQ2 (controle) | 22,42 / 6,31 |
| `qwen-long` (~800 tok) | 2048 | 8 | OK | — | — | `Q8_0 selected` L+W | 12,86 / 6,87 |

\* o pico do `ds4k-smoke-f512` foi registrado no guard (`gtt_peak`).

Saídas coerentes (exemplos): DeepSeek " Paris. The capital of Italy is Rome.
The capital of Spain is Madrid."; Qwen "The capital of Germany is Berlin.
The capital of Italy is Rome."  Todos os runs: `leader_exit=0`,
`worker_exit=0`, **zero ring resets** nos dois ranks, sem GPUVM/device lost.

**Determinismo (repetição):** dois runs de cada modelo com o mesmo seed e
16 tokens produziram **stdout byte-idêntico** (`stdout_md5`):
DeepSeek Q4_K `cd343197d93e5fc407d1d878885363c9` (2/2) —
" Paris. The capital of Italy is Rome. The capital of Spain is Madrid.";
Qwen Q8_0 `d9db4f40cf467ea5b8c11c2f68b68212` (2/2) —
" Paris. The capital of Germany is Berlin. The capital of Italy is Rome.".
O dump de logits (`DUMP_LOGITS=1`, forward único) também é bit-idêntico:
DeepSeek `6af320c961e4995a95533bf578ab839a` (2/2), Qwen
`12e37d03d1010c00722993787c573e26` (2/2).

**Prompt longo (Promessi, ~800 tokens, ctx 2048):** `qwen-long` **OK**
(12,86 t/s prefill, multi-chunk com o auto-cap de 64 linhas) e o controle
`iq2-long` **OK** (22,42 t/s, 2 chunks de 512).  O `ds4k-long` (Q4_K) com
chunk 512/256 **falha por ring timeout do worker**, não por erro de
resultado: o 740M temporário leva ~8 ms/token/camada no MoE Q4_K simples
(medido: bench de 256 tokens = 2,0 s no 740M e 1,09 s no 780M), então um
chunk de 256 tokens × 43 camadas passa dos ~60 s do watchdog `gfx_0.0.0`.
Evidência: `dmesg` do worker `ring gfx_0.0.0 timeout, signaled seq=…` +
`device wedged`; o teste isolado `DS4_VK_MOE_Q4K_ONLY` passa **37/0** no
worker (boot limpo) e o `MOE_ONLY` completo passa **131/0** no líder.  É a
limitação prevista no audit (kernels simples de primeira implementação) e
a razão da otimização de §9; no 8700G/780M ou com os kernels agrupados o
chunk de 256/512 deve voltar a caber.  Reboots do worker nesta sessão
(2×) foram só para limpar o estado `wedged` do amdgpu.

**Nota de hardware:** o worker está temporariamente com um **8500G** (4 CU);
os smokes qualificam *suporte/correção*, não desempenho.  O Q4_K usa os
kernels simples de primeira implementação (F32, sem tile), por isso a
geração DeepSeek fica ~1,6–1,7 t/s; a bateria DSpark continua arquivada até
o 8700G voltar.

## 4. Memória medida (C02)

- DeepSeek Q4_K, 50/50, ctx 2048, `--prefill-chunk 512`: arena
  **80,76 GiB/rank**, planejado **81,42 GiB**, GTT pico **80,4 GiB**,
  MemAvailable mínimo **6,6 GiB** (Xorg vivo, guard 82 GiB não disparou).
- Qwen Q8_0, 50/50, ctx 2048: arena **64,54 GiB/rank**, planejado
  **74,67 GiB** (arena + 8 headroom + contexto + caches), GTT pico
  **68,2 GiB**, MemAvailable mínimo **25,3 GiB**.
- A admissão real (sem `DS4_VK_SKIP_MEM_GATE`) passou nos dois modelos com
  o piso medido de 5 GiB para o DeepSeek (chunk limitado) e 4 GiB do Qwen.

## 5. Itens abertos (explicitamente fora deste aceite)

1. **D02 Q4_K×Q8_K / §9 — WIP opt-in (2026-10-06 tarde)**: o caminho
   agrupado `vk_moe_pair_swiglu_q4k_q8k_t4.comp` +
   `vk_moe_down_tile_q4k_q8k.comp` (tiles expert-major do rowlist, ativação
   Q8_K exata, dotPacked4x8, combine slot-order) está implementado mas
   **desligado por padrão**: a paridade NT≥2 contra o oráculo CPU
   `ds4_vec_dot_q4_K_q8_K` falha (mid rel 3,4e3; out 2,0) e a investigação
   mostrou leituras erradas de bytes em offsets >0 do mesmo buffer no RADV
   (o oráculo e a emulação CPU do kernel batem entre si; o kernel lê 0 no
   `qs` e no `q8` enquanto lê certo `d/dmin/scales` e `xd`).  Reproduzir com
   `DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1` (43 checks, 2 falhas).
   O bench do caminho agrupado mede ~73 ms/256 tokens contra 1092 ms do
   simples (15×), mas o número é suspeito enquanto a leitura estiver
   errada.  O default de produção segue o **F32 simples validado** (smoke
   final `ds4k-final-smoke` OK, saída coerente).
2. **Desempenho Q4_K**: o prefill simples (F32) é correto mas lento
   (~4,3 ms/token/camada no 780M; o worker 8500G estoura o watchdog de
   60 s em chunks ≥ 256).  Destravar depende do item 1.
3. **DSpark** no target Q4: placement/orçamento de target+support
   (86,3 GiB de pesos em 50/50 no líder) — não ativado por padrão.
4. **Qwen MTP** (`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`): requer
   verificação/requalificação própria; o target roda sem MTP.
5. **PLE Q8 residente/distribuída**: streaming de linhas é o suporte; a
   residência integral continua projeto separado.
6. **Suíte full parity**: GPUVM fault pré-existente fora dos gates
   isolados (reproduzível 2/2).
7. **Corpus/benchmark formais** de §4/§5 do audit (chat, teacher forcing
   por camada): os smokes desta sessão cobrem curto/longo, determinismo e
   kernels, mas não a bateria completa.
8. **Worker 10.10.10.2**: congelou duas vezes sob carga sustentada de
   GPU durante esta sessão (power cycle manual); o binário novo
   (`84f025408a692069`) já está sincronizado e o smoke final passou.
