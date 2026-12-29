# Estudo — Offload do DSpark para núcleos Zen4/AVX-512 (vs iGPU)

**Data:** 2026-08-13 · **Status:** discussão registrada, **decisão adiada** até os
resultados da Fase 5 (RDNA3 tuning). Este documento consolida a discussão sobre
executar o DSpark na CPU (Zen4/AVX-512) em vez da iGPU, com os fatos verificados
no código/GGUF, as medições feitas, as variantes de implementação e os critérios
que vão decidir a direção quando tivermos os números finais da Fase 5.

Referências: paper `2607.05147v1.pdf` (DSpark: Confidence-Scheduled Speculative
Decoding, DeepSeek-AI), `plan.md` §4-§7.5f, `AUDIT-2026-08-13-vulkan-fase3-4.md`.

---

## 1. A ideia

Executar o draft do DSpark nos 8 núcleos Zen4 (AVX-512) do 8700G em vez da
iGPU 780M/760M, com o objetivo de:
1. aumentar a utilização total da APU (GPU + CPU ao mesmo tempo);
2. tirar a carga do draft do caminho da GPU;
3. "mascarar" a latência do draft sob a verificação da GPU.

Hipótese de viabilidade: o DSpark é um "modelo leve" e a CPU daria conta,
escondendo o T_draft sob o T_verify.

## 2. O que o DSpark é, de fato, nesta instanciação (verificado)

- **Arquitetura (paper §3):** backbone paralelo (estilo DFlash) que gera γ
  tokens em um forward só, + módulo sequencial leve (cabeça Markov, rank
  r=256: `W1 ∈ R^{V×r}`, `W2 ∈ R^{r×V}`) que injeta dependência intra-bloco,
  + cabeça de confiança (`c_k = σ(w⊤[h_k; W1[x_{k-1}]])`) que alimenta o
  scheduler de verificação. Fórmula do ganho: `L = (T_draft + T_verify)/τ`.
- **Produção (paper §5.4):** DSpark-5, γ=5 máximo, com truncamento dinâmico
  por confiança. Ganho medido deles (serving V4-Flash): 60-85% por usuário
  vs baseline MTP-1.
- **Instanciação no DS4F (verificado no código e no GGUF):**
  - O backbone é **UMA camada completa do DeepSeek-V4** — não é um modelo
    pequeno. Tensores do support GGUF local
    (`DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf`, 3.8 GB):
    - `mtp.0.ffn_gate_exps.weight` = 4096×2048×256 (MoE completo, 256 experts)
    - `mtp.0.attn_q_b.weight` = 1024×32768
    - `mtp.0.hc_attn_fn.weight` = 16384×24
    - routed experts em **Q4_K** (gtype 12), densas em Q8_0, normas F32.
  - O GGUF DSpark completo (`download_model.sh ds4f-dspark`, ~6 GB) adiciona
    `main_proj`, `markov_w1/w2`, `confidence_proj` e os blocos por estágio.
    O local é MTP-1 (sem tensores dspark).
  - Por ciclo de draft (γ=5 → batch de 6 linhas no backbone): **~1.9-2 GiB
    de pesos lidos** (a batelada compartilha as leituras de peso).

## 3. Fatos medidos/verificados que sustentam a análise

| Fato | Valor | Fonte |
|---|---|---|
| Decode GPU (Vulkan, modelo real) | 7.91 t/s ≈ 126 ms/token | medição 2026-08-13 |
| Decode CPU escalar (reference, sem SIMD) | **2.41 t/s** ≈ 415 ms/token → ~9.6 ms/camada/token | medição 2026-08-13 (`--cpu -n 2`) |
| SIMD no CPU reference | **zero** intrinsics AVX/SSE no `ds4.c` | grep |
| Largura de banda efetiva da iGPU | ~36-43 GB/s (decode hoje) | auditorias #2/#3 |
| Potencial de streaming CPU (Zen4 AVX-512, 8 núcleos) | ~70-90 GB/s (estimativa de roofline; a medir) | — |
| Teto prático da DRAM da plataforma (DDR5-8000 dual) | ~100-110 GB/s | Phase 0 do plano |
| T_verify batelada ≤6 tokens | ≈ 126 ms (bandwidth-bound, ~flat nesse tamanho) | medição + auditoria #2 |
| T_draft backbone (1 camada, 6 linhas, ~2 GiB) | GPU ~50 ms · CPU escalar ~55-60 ms · CPU AVX-512 ~25-35 ms (floor de memória) | estimativas deste estudo |
| Cabeça Markov (γ=5 passos × W2 256×129280 Q8_0 ≈ 33 MB) | CPU escalar ~10-15 ms · AVX-512 ~3-5 ms · GPU kernel fundido ~8-15 ms | estimativa |

## 4. Bloqueios atuais do DSpark no backend Vulkan (relevantes para a decisão)

1. `ds4_gpu_register_support_map` é **stub** no Vulkan (`vulkan/ds4_vk_stubs.c`)
   — o registro do support model falha no caminho multi-tier; o caminho
   single-GPU do registro nunca foi exercitado com dspark.
2. O MoE roteado do support model é **Q4_K**, e `ds4_vk_routed_moe_impl`
   recusa qualquer coisa que não seja IQ2_XXS gate + Q2_K down
   ("routed MoE v1 supports IQ2_XXS gate + Q2_K down (got 12/12)").
3. `ds4_gpu_dspark_markov_argmax_tensor` é stub → o build Vulkan já cai no
   fallback CPU da cabeça Markov (que funciona).

**Consequência:** o caminho "DSpark na GPU" exige kernels Q4_K de MoE
(block_q4_K, 144 B) + registro do support map + (opcional) o argmax fundido.
O caminho CPU não exige nada disso — o CPU reference cobre Q4_K.

## 5. A questão central: onde o overlap (masking) existe e onde não existe

A dependência do algoritmo (Fig. 1 do paper) é estrita: o anchor do ciclo
N+1 é o último token aceito da verificação do ciclo N. Portanto:

- **Single-stream (interativo local):** o draft do ciclo N+1 só pode começar
  depois da verificação do ciclo N → `T_draft` entra no caminho crítico
  (L = (T_draft + T_verify)/τ). **Não há masking** — o ganho da CPU vem só
  de T_draft(CPU) < T_draft(GPU).
- **Servidor multi-sessão (ds4-server):** o draft da sessão A pode rodar na
  CPU enquanto a GPU verifica a batelada da sessão B → **T_draft some do
  caminho crítico por sessão**. É exatamente o regime do paper. Aqui a ideia
  da CPU brilha de verdade.
- **Speculative chaining (opcional, complexo):** começar o draft do ciclo
  N+1 usando o candidato da posição 1 antes da aceitação; descartar o draft
  se a posição 1 for rejeitada (aceitação de posição 1 é tipicamente alta).
  É o único jeito de criar overlap no single-stream; adiciona desperdício de
  DRAM e complexidade de sincronização.

## 6. Variantes de implementação (para estudo futuro)

| Variante | Trabalho novo | T_draft estimado | t/s estimado (τ≈2.0-2.6) |
|---|---|---|---|
| **Hoje** — dspark não roda no Vulkan | — | — | 7.9 |
| **B — CPU escalar** (usa o CPU reference atual) | wiring no engine (rodar o forward dspark pelo caminho CPU quando o backend é Vulkan) | ~65-75 ms | ~10-11 |
| **A — GPU** | Q4_K no `vk_moe_pair_swiglu`/`vk_moe_sum6` + `register_support_map` + argmax fundido (opcional) | ~60-70 ms | ~10-11 |
| **C — CPU AVX-512** | kernels Q4_K/Q8_0/F32 (`vpdpbusd`), atenção, normas, rope, hc, router; cabeça Markov AVX-512 | ~30 ms | ~12.5-13.5 |
| **D — C + overlap multi-sessão** | thread CPU de draft por sessão + handshake no engine + orçamento de DRAM | ~0 (escondido) | ~14-16+ |

Leituras:
1. O escalar CPU (variante B, quase sem trabalho novo) **empata** com o
   caminho GPU hipotético (A) — porque a iGPU desta APU está em ~40 GB/s
   efetivos e a CPU tem a mesma DRAM com AVX-512.
2. O AVX-512 dá +20-25% sobre o escalar — modesto; o salto grande é o
   overlap multi-sessão (D).
3. Bônus estratégico da variante C: os mesmos kernels aceleram o `--cpu`
   do modelo inteiro (2.41 t/s → plausível 8-15 t/s, limitado pela DRAM) —
   a CPU pode virar o melhor motor de decode desta APU.

## 7. Riscos e ressalvas

1. **Contenção de DRAM (o risco principal):** CPU draft (~65 GB/s) + GPU
   verify (~40 GB/s) ≈ 105 GB/s simultâneos — no teto prático da plataforma.
   E é acoplado à Fase 5: se o tuning da GPU subir para 60-70 GB/s
   efetivos, CPU+GPU simultâneos se atrapalham. Precisamos de uma medição
   de largura de banda CPU+GPU concorrentes antes de decidir.
2. **τ real nesta box é desconhecido** — toda a tabela da §6 depende dele.
   O τ do paper é em regime de serving; single-stream com γ=5 em chat pode
   ser diferente (esperado 1.8-2.4, a medir).
3. **AVX-512 é um mini-projeto** (2-4 semanas): dequant Q4_K (nibbles →
   `vpdpbusd`), Q8_0 (`vpdpbusd`), F32, atenção, normas. Não há formatos
   2-bit no bloco dspark (sorte) — Q4_K/Q8_0/F32 são o repertório clássico
   ggml, com referência pronta para adaptar.
4. **CPU escalar compete pelo tempo de encode**: o loop do engine grava
   ~715 dispatches/token na CPU; o draft escalar de ~65 ms pode esticar o
   ciclo além do estimado se o encode loop estiver próximo do limite de
   tempo real (a medir: tempo de CPU por token hoje).
5. **Energia/termal**: CPU+GPU simultâneos sobem o consumo do APU
   (aceitável em desktop, relevante se o uso for prolongado).
6. **O engine é single-threaded**: as variantes B/C síncronas não mudam a
   arquitetura; a D (async) exige decisões de threading/locking novas.

## 8. Critérios de decisão (a revisitar pós-Fase 5)

Decidir entre A/B/C/D depois de medir, com a Fase 5 concluída:

1. **Largura de banda efetiva da GPU pós-Fase 5** (uvec4 windows, barreiras
   por dependência): se a GPU chegar a 60-70 GB/s, o custo de oportunidade
   do draft na CPU sobe (contenção); se ficar em ~45-55, a CPU tem folga
   clara.
2. **τ e T_draft reais** medidos com `--dspark` em `--cpu` (passo 0 abaixo).
3. **Banda CPU+GPU concorrentes** (microbench: stream AVX-512 na CPU
   enquanto a GPU roda um matvec grande — medir GB/s combinados e a
   degradação mútua).
4. **Tempo de CPU do encode loop por token** (quanto do 126 ms/token é CPU)
   — define quanto T_draft cabe sem esticar o ciclo no single-stream.
5. **Alvo de uso**: interativo local (single-stream) → decidir por
   T_draft mínimo; servidor → priorizar D (overlap), onde a CPU é a escolha
   natural.

## 9. Passo 0 — plano de medição (barato, sem mudar nada do plano)

1. Baixar `./download_model.sh ds4f-dspark` (~6 GB).
2. Medir τ e o T_draft escalar com `./ds4 --cpu --dspark -m ds4flash.gguf
   --mtp <dspark.gguf> --temp 0` (o caminho CPU puro deve funcionar hoje;
   se não, é um pré-requisito pequeno do próprio passo 0).
3. Medir a mesma coisa com o backend Vulkan assim que o registro do
   support model existir (variante B) — comparação direta escalar vs GPU.
4. Microbench de banda CPU+GPU concorrentes (regras §P11 do audit #2).

## 10. Registro da decisão

**Decisão (2026-08-13):** manter o plano atual. Fase 5 (tuning GPU) primeiro;
o estudo do DSpark em CPU fica documentado aqui e será retomado com os
números da Fase 5 + o passo 0 de medição. Nenhum trabalho de implementação
do DSpark começa antes disso.

Ordem provável se as medições confirmarem as estimativas: B (rápido,
empata com A) → C (AVX-512, payoff duplo com `--cpu`) → D (overlap no
servidor). A variante A (GPU Q4_K) só vale se a Fase 5 liberar banda
suficiente e o uso for single-stream puro.
