# Análise — Oportunidades de redução de acesso à RAM no DECODE (Vulkan/RDNA3)

> Pergunta de origem: *"já foi feito um trabalho de otimização documentado; existem mais
> oportunidades visando minimizar os acessos a RAM?"*
>
> **Resposta curta: SIM — duas oportunidades reais (F1 e F2 abaixo), ambas concentradas
> no caminho do sparse-indexer e nos caches comprimidos em contexto longo. Em contexto
> curto (≤ ~2–4k tokens) o decode já está essencialmente no mínimo de bytes por token;
> não há leitura redundante de pesos restante.**
>
> Método: decomposição bottom-up dos bytes/token somando os tamanhos REAIS dos tensors
> direto do GGUF chat-v2 (parser próprio, total confere: 80.75 GiB = arena) + análise do
> grafo de decode em `ds4.c` + estado da arte em `plan.md §7`, `MEASUREMENTS §9` e
> `HANDOFF-2026-08-20`. Nenhum run pesado novo foi necessário.

---

## 1. Orçamento de banda por token (medido a partir do GGUF)

Baseline de referência: **8.78–9.2 t/s (~109–114 ms/token)** na 760M, efetivo
~76–86 GB/s contra roofline READ de 96.7 GB/s ⇒ **não há kernel ineficiente sobrando;
todo byte removido converte ~linearmente em t/s**.

| Componente | Bytes no GGUF | Lido por token? | Tráfego/token |
|---|---|---|---|
| Expertos roteados (IQ2_XXS/Q2_K) | 72.562 GiB | fração k/N = 6/256 | **1.700 GiB** |
| Projeções de atenção (Q8: q_a, q_b, kv, out_a/b) | 4.552 GiB | integral | **4.552 GiB** |
| Shared expert + router (Q8 + F16) | 1.155 GiB | integral | **1.155 GiB** |
| Output head (Q8, vocab 129280) | 0.524 GiB | integral (logits todo token) | **0.524 GiB** |
| Compressores de atenção (F16, emit-gated /ratio) | 0.487 GiB | amortizado | ~0.045 GiB |
| mHC (F16/F32) | 0.063 GiB | integral | 0.063 GiB |
| token_embd (F16) | 0.986 GiB | row-gather (~8 KB) | ~0 |
| **Total contexto curto (indexer inativo)** | | | **≈ 8.05 GiB/token** |

**Achado estrutural importante:** o trabalho de otimização anterior (ROWLIST v2,
pair_swiglu OT-3, Q8 grouped, SMALLN, dequant-once, fusões hc/compressor) eliminou as
re-leituras de pesos. O que sobra é, em ~83%, leitura integral de pesos densos fixos
pelo formato do modelo — só endereçável mudando o GGUF ou com especulação (fora de
escopo; ver §4).

## 2. O que muda em contexto longo: o indexer acorda

O bloco indexer (`ds4.c` decode ~23012) só executa quando

```
g->layer_n_comp[il] > threshold (default 1024)  &&  g->layer_n_index_comp[il] > TOP_K (512)
```

ou seja, **a partir de ~4k tokens de contexto** (ratio-4 comprima a cada 4 tokens).
Dessaí em diante, EM TODO token:

| Leitura nova | Tamanho real (GGUF) | Por token (@ctx>4k) |
|---|---|---|
| `blk.*.indexer.attn_q_b.weight` (**F16**, 21 layers × 1536×8192×2 B) | 528 MB | **528 MB** |
| `blk.*.indexer.proj.weight` (F16) | 11 MB | 11 MB |
| Cache comprimida do indexer (f32, lida inteira p/ scores) | cresce c/ ctx | 11 MB @8k · 42 MB @16k · 84 MB @32k |
| Cache comprimida de atenção (f32, linhas selecionadas/inteiras) | cresce c/ ctx | ~45 MB @8k |
| Anel SWA bruto (f32, 128×512×4 B × 43 layers) | fixo | 11.3 MB |
| **Adição total @ctx 8k** | | **≈ +0.61 GiB/token (+7.6%)** |
| **Adição total @ctx 32k** | | **≈ +0.75 GiB/token (+9%)** |

É aqui que moram as oportunidades.

---

## 3. Achados (ordenados por impacto)

### F1 — Requantizar `indexer.attn_q_b` de F16 → Q8_0  ⭐ maior alavanca

- **Custo hoje:** 528 MB/token em todas as layers ratio-4 com contexto > ~4k.
  É o MAIOR componente individual depois das projeções Q8 — e o único grande
  bloco ainda em F16.
- **Ganho:** −264 MB/token ⇒ ~−3.0 ms/token ⇒ **≈ +2.6% decode t/s @ctx>4k**
  (zero efeito em contexto curto, onde o indexer nem roda).
- **Como:** o projeto JÁ tem a infraestrutura — `gguf-tools/deepseek4-quantize.c`
  mapeia `attn.indexer.wq_b.weight` ↔ `indexer.attn_q_b.weight` e suporta repack
  com imatrix. Q8_0 é o formato usado pelas outras projeções de atenção deste
  mesmo GGUF (`AProjQ8`).
- **Risco:** médio-baixo. A matriz alimenta apenas a SELEÇÃO top-k das linhas
  comprimidas (não o valor de atenção); erro de quantização perturba ranking com
  folga (scores separados por margem). Gates obrigatórios: paridade local-golden
  (§7.8 do plan.md), continuação oficial de tokens, e A/B de t/s.
- **Custo não-computacional:** exige regenerar/redistribuir o GGUF (artigo fixo —
  decisão do dono do projeto). Alternativa zero-rebuild: dequantizar F16→Q8_0 em
  RAM no load (+1–2 s de load, mesma economia de banda) — o backend já tem o
  padrão `cache_q8_f16_range` para o sentido inverso.

### F2 — Ativar `DS4_GPU_ATTN_COMP_CACHE_F16` no build Linux/Vulkan ⏸️ EXECUTADO e REVERTIDO (2026-08-23; re-flip após AUDIT-2026-08-23)

> **Resultado do A/B real (760M, ds4-bench frontier 1024, gen 32 tokens,
> mesmas condições, seed padrão):**
>
> | Config | Prefill t/s | Decode steady t/s |
> |---|---|---|
> | baseline f32 cache | 12.68 | 7.15 |
> | **F16 cache (run 1)** | **13.06** | **7.30** |
> | **F16 cache (run 2)** | **13.09** | **7.38** |
>
> **Status final: REVERTIDO.** Durante a validação de qualidade foi descoberto
> um bug PRÉ-EXISTENTE de degeneração em contexto longo (>~300–780 tokens)
> no backend Vulkan, independente do cache f32/f16 (controles no
> `docs/audits/AUDIT-2026-08-23-vulkan-long-context-degeneration.md`). O flip
> foi absolvido (assinatura de falha idêntica nos dois layouts) mas revertido
> para minimizar variáveis da investigação. Re-flipar após o fix refazendo só
> o A/B.
>
> **Resultados do A/B (para o re-flip): decode +2.2–3.2%, prefill +3.0–3.2%.** Paridade **2172/2172
> com o flip ativo**. RAM da cache comprimida de atenção cai pela metade.
> Implementação: define agora `#if defined(__APPLE__) ||
> defined(DS4_VULKAN_BUILD)` (`ds4.c:~15004`); builds CUDA/ROCm Linux
> permanecem f32. Os stubs opcionais que passam a aparecer no log
> (`attention_output_q8_batch_f16_tensor`, `matmul_q8_0_f16_out_tensor`,
> `matmul_f16_pair_compressor_store`) são fusões opt-in que retornam 0 →
> caminho portátil, benignos. A fusão Apple-only `comp_row_finalize`
> permanece OFF no Vulkan (`kv_rope_fp8_fuse_available()==0`).


- **Hoje:** `#if defined(__APPLE__) 1 #else 0` (`ds4.c:14991`). O Linux guarda a
  cache comprimida de atenção em **F32** enquanto o blueprint Metal usa F16 — e o
  comentário do próprio código diz: *"all Metal attention consumers already run the
  compressed K/V rows through F16 FlashAttention/indexed-attention paths"* (
  *storage optimization rather than semantic approximation*).
- **Viabilidade:** ALTA e barata. Todos os call-sites já passam
  `metal_graph_attn_comp_cache_is_f16()` aos kernels, e o
  `vk_flash_attn_split.comp` já consome linhas f16 **e** f32 (flag existente).
  O trabalho é flipar o define para o build Vulkan + rodar a suíte.
- **Ganho:** metade dos bytes da cache comprimida por token:
  - caminho indexado (ctx>4k): 512 linhas ×512 dim ×2 B economizados × 21 layers
    ≈ **10.7 MB/token** (fixo);
  - caminho estático-misto (ctx<4k até o limiar): proporcional a n_comp
    (≈ **45 MB/token @8k** antes do indexed assumir);
  - **bônus extra-bandwidth:** reduz pela METADE a RAM residente da cache
    comprimida (mais headroom de contexto na mesma máquina).
- **Estimativa:** +0.1–0.5% decode conforme ctx; ganho de memória tão relevante
  quanto o de tempo.
- **Risco:** baixo (Metal-consistent); gate local-golden.

### F2b (variante) — `layer_index_comp_cache` F32→F16

- A cache do indexer é f32 **inclusive no Metal** (`sizeof(float)` incondicional,
  `ds4.c:17219`) — logo NÃO é blue-print-consistent e mexe nos scores de seleção
  top-k. Ganho: n_comp×128×2 B×21 ≈ 11 MB @8k, **84 MB @32k** (+0.1–0.9%).
- Só fazer DEPOIS de F2, atrás de env, com auditoria de drift nos scores
  (empates no top-k mudam a seleção ⇒ drift de logit permanente).

### F3 — Anel SWA bruto F32→F16

- 11.3 MB/token → economiza 5.6 MB (+0.06%). Metal também aqui usa staging F16.
- Marginal sozinho; fazer somente junto de um trabalho F2 (mesma região do código,
  mesmos gates).

### Não-achados (verificado e já ótimo — registrar para não re-trabalhar)

| Item | Estado |
|---|---|
| Expertos roteados lidos 1× (ROWLIST v2 gather) | ✓ ótimo |
| Re-leitura de K/V no verifier (dequant-once) | ✓ removida (ganho E2E ~0 dentro da resolução, mas byte correto) |
| Verifier SMALLN grouped (N=2..8) | ✓ −41 a −69% no microbench |
| Fusões q/kv/norm/rope/store, hc, compressor pool | ✓ feitas |
| Output head (524 MB/token) | irredutível por token — só especulação amortiza (ver §4) |
| Reduções de dispatch/barreira | não cortam byte de DRAM (lição OT-0.3/§7.11) |
| Decode-graph replay | CPU-side, default OFF por evidência (§7.11) |

## 4. Fora de escopo desta análise (mas registrados)

- **Especulação (DSpark/MTP):** o caminho certo para diluir o output head e as
  projeções fixas por token ACEITO. Estado: estruturalmente deficitário no par
  atual (custo 1.97× do poupado, HANDOFF-08-20 §checkpoint) — a telemetria por
  ciclo e o verifier SMALLN dedicado são os próximos passos lá, não aqui.
- **Coopmat/MFMA:** sem tráfego a monetizar (fechado no OT-5/P6.6).
- **TP-EP 2 nodes:** divide E e parte de S por rank — é multiplicador de banda
  por nó, não um "achado" de software; fase 6 em curso no plano principal.

## 5. Recomendação executiva

1. **F2 primeiro** (engine-only, horas, risco baixo): flipar
   `DS4_GPU_ATTN_COMP_CACHE_F16` no build Vulkan + suíte + local-golden.
   Ganho duplo: banda (+0.1–0.5%) e RAM de cache (−50%).
2. **F1 em seguida se houver mandato para tocar o GGUF**: +~2.6% @ctx>4k é o
   maior ganho single-shot restante em decode. Caminho alternativo sem rebuild:
   quantização em RAM no carregamento.
3. F2b/F3 só como pacote posterior, atrás de env e com auditoria de drift.
4. Contexto curto: nada a fazer — o orçamento de 8.05 GiB/token é ~96%
   peso-denso fixo do formato do modelo.

---
*Ancoras: tamanhos de tensors medidos por parse direto do GGUF (sum=80.75 GiB,
bate com a arena de 80.76); grafo de decode `ds4.c` ~22200–23400; caches
`ds4.c:17158–17235`; define F16 `ds4.c:14985–14996`; baseline e lições em
`MEASUREMENTS-2026-08-13-phase5.md`, `HANDOFF-2026-08-20` e `plan_ot.md §10`.*
