# AUDIT-2026-08-23 — Degeração de geração em contexto longo no backend Vulkan

> Origem: pergunta "testou se não houve regressão de qualidade?" durante a execução
> do F2 (`decode_ram_analysis.md`). A resposta curta expôs um **bug pré-existente e
> grave** que nenhum gate anterior capturou: geração one-shot degenera quando o
> prompt cresce além de ~300–780 tokens. O F2 foi **absolvido por dois controles
> independentes**. A causa raiz principal foi **CONFIRMADA e CORRIGIDA** nesta
> auditoria (aliasing em `embed_tokens_hc`, §6). F2 foi reativado após o fix e
> voltou a gerar texto corrompido em 1300 tok (`_ )  problems…`), independente do
> aliasing — permanece revertido para investigação separada do caminho F16.

## 1. Evidência

Sondas "agulha no palheiro" (palavra-código na 1ª linha, pergunta no fim;
`ds4 --prompt-file … -n 16`), GPU = Radeon 760M RADV, modelo chat-v2 pre-0731:

| Prompt | Backend | Resultado |
|---|---|---|
| ~15 tok (`-p` inline, c512) | Vulkan | ✅ coerente (Rayleigh correto) |
| curto via `--prompt-file` | Vulkan | ✅ coerente |
| ~300 tok agulha (c600) | Vulkan | ✅ coerente ("need to extract the secret code word…") |
| ~780 tok agulha (c950) | Vulkan | ❌ `YouYouYouYou…` |
| ~1300 tok agulha (c1500) | Vulkan | ❌ `YouYouYouYou…` |
| ~1300 tok texto natural (story head, c1500) | Vulkan | ❌ `YouYouYouYou…` |
| ~3950 tok (c4200) | Vulkan | ❌ **0 tokens gerados** |
| ~1300 tok agulha | **CPU referência** | ✅ correto ("We need to find the secret code word…") |
| ~1300 tok agulha, cache f32 vs f16 | Vulkan | ❌ idênticos (controle do F2) |

Gate formal: `ds4_test --local-golden-vectors` (fixture
`tests/test-vectors/flash-pre-0731/local-golden.vec`, caso `long_story_4096`,
chunk forçado 4096):

```
top1 ref=4371 cand=30  top5_overlap=0/5  top20=2/20  top64=7/64  max_abs=34.60   (F16 cache)
top1 ref=4371 cand=30  top5_overlap=0/5  top20=2/20  top64=7/64  max_abs=34.38   (f32 cache)
```

## 2. Diagnóstico

1. **Não é o F2**: baseline f32 reproduz as duas falhas com assinatura idêntica
   (golden: 34.38 vs 34.60; sonda: mesmo loop). Dois controles independentes.
2. **Não é o modelo**: a referência CPU responde corretamente na mesma sonda.
3. **É o backend Vulkan**, com corrupção que aparece **durante ou logo após o
   prefill longo** (no golden @4096 o PRIMEIRO logit pós-prefill já diverge —
   `cand=30` vs `ref=4371`; não é apenas loop de decode).
4. Janela de início: **entre ~300 e ~780 tokens de prompt**. Fronteiras suspeitas
   nessa faixa: operação contínua da atenção mista (raw ring wrap + linhas
   comprimidas ratio-4/ratio-128), acumulação mHC ao longo do prefill,
   quantização FP8 das linhas KV — **não** é o limiar do indexer (`n_comp>1024`
   exige ctx>4k) nem chunking (todas as sondas cabem em um chunk).
5. Por que ninguém viu: (a) o alvo `make vulkan` nunca construiu o `ds4_test`
   (o default tenta nvcc e falha) ⇒ o gate local-golden **nunca rodou** contra
   este backend; (b) toda a validação de performance (`ds4-bench`) mede t/s sem
   inspecionar texto; (c) a paridade por kernel usa formas sintéticas pequenas;
   (d) a claims de "prompt-graph logit parity cpu_top=gpu_top" no cabeçalho do
   plan.md precedem as sessões recentes de atenção (dequant-once, SMALLN,
   DSpark verifier — HANDOFF-2026-08-20).

## 3. Impacto

- **Produto:** qualquer conversa/prompt acima de algumas centenas de tokens
  produz lixo no backend Vulkan single-GPU. Prefill/decode continuam rápidos —
  mas o conteúdo é inválido.
- **Medições:** todos os números de t/s em contexto >~300 permanecem válidos
  como *throughput*, mas foram medidos sobre uma saída incorreta.
- **F2 (`DS4_GPU_ATTN_COMP_CACHE_F16`)**: revertido para f32. Após o fix do aliasing,
  foi reativado e voltou a gerar garbling em 1300 tok (`_ )  problems…` vs
  coerente com F2 off), independente do aliasing — requer investigação separada
  do caminho F16 (n_comp 325, static mixed). Ganho +2–3% e −50% RAM permanecem
  válidos para re-flip futuro após correção do caminho F16.

## 4. Próximos passos sugeridos (ordem de custo)

1. **Bissecar o limiar** (~300–780): rodar sondas a cada ~64 tokens; verificar
   se o início coincide com alguma fronteira exata (ex.: primeira linha
   comprimida ratio-128 consumida pela atenção mista, `n_raw` cruzando o
   window 128 com wrap + comp simultâneos, algum múltiplo de 32/256).
2. **Golden reduzido**: criar fixture local-golden de ~600/800 tokens (o atual
   é de 4096 — caro de iterar). Comparar logits GPU×CPU por camada
   (`metal_graph_debug_dump_tensor` já existe) para achar a PRIMEIRA camada
   que diverge — o dump por camada localiza o kernel culpado em 1–2 horas.
3. Suspeitos iniciais, pela janela: caminho `attention_decode_mixed_batch`
   / `attn_prefill_static_mixed` no engine (mapeamento de índices de linhas
   comprimidas × posições), commit das linhas do compressor no decode
   (`comp_row`/stage), e interação raw-ring-wrap × comp no kernel híbrido.
4. Depois de corrigido: rodar o gate local-golden completo, re-executar o A/B
   do F2 e re-flipar se os ganhos se confirmarem, e considerar adicionar o
   `ds4_test` (link Vulkan) ao alvo `make vulkan`/CI para este gate nunca mais
   ficar órfão.

---

## 5. Investigação de 2026-08-23 (sessão 2) — localização afina para escrita fora-de-lugar

Com o gate rodável, bissecção por sondas de geração e traces por camada
(`--metal-graph-prompt-test` + `DS4_METAL_GRAPH_TRACE_CACHE/COMP`):

| Experimento | Resultado |
|---|---|
| Sondas de geração | ✅ ~240/~300/~440 tok · ❌ ~600/~780/~1300 tok ⇒ início ∈ (440, 600] |
| `compressor_prefill_tensor` sintético em escala (NOVO teste: 300/512/640/780/1862 tok ⇒ até 465 linhas comp) | ✅ PASSA (exonera suspeito nº1 do AUDIT-2026-08-19 §4) |
| `dsv4_fp8_kv_quantize_tensor` sintético em escala (NOVO teste: 300/512/600 linhas) | ✅ PASSA (exonera suspeito nº2) |
| Trace cache @cap 300 | layer 0 raw diff **max=0.125 rms=0.0068** (concordância FP8) |
| Trace cache @cap 512 e 600 | layer 0 raw diff **max=5.4624 rms≈0.71 — IDÊNTICO nos dois caps** |
| Elemento corrupto (layer 0, sem atenção upstream) | **linha 160, coluna 449** = primeira coluna da região rope-tail ([448,512) deveria ser cópia identidade não-quantizada): cpu=5.9688 → gpu=0.5063 |
| Natureza do valor errado | 0.5063 não é 5.9688 mal-quantizado (E4M3 preservaria ≈6.0 em qualquer escala) ⇒ é conteúdo DE OUTRO lugar |

**Interpretação:** corrupção esparsa de elementos individuais numa cadeia cujos
todos os kernels passam sinteticamente em escala, com pior elemento idêntico
entre comprimentos diferentes, aponta para **escrita fora-de-limites / aliasing
de buffer vizinho** sobre `layer_raw_cache[0]` (ou corrida de overlap), ativada
quando os buffers intermediários do prefill crescem (n_tok > ~440–512). Não é:
indexer (n_comp<512 na janela), compressor_prefill, fp8-quantize, chunking,
nem o cache F16/F32 (F2 absolvido).

**Correções de infra de diagnóstico implementadas nesta sessão** (permanentes):
1. `cpu_decode_scratch_init`: scratch de scores agora dimensionado para história
   raw completa (o oráculo do `--metal-graph-prompt-test` atendia sem janela e
   morria em `ds4_die()` além de ~500 tokens — razão pela qual o gate histórico
   nunca passou de `PROMPT_TOKENS=64`).
2. Paridade: +48 checks (sweep de escala do compressor prefill e do quantize FP8)
   ⇒ **2235/2235**.

**Próximos passos (objetivo: achar o escritor fora-de-limites):**
1. Canary-fill das caches raw/comp/state antes do prefill e leitura logo após a
   layer 0 (instrumentação temporária em `metal_graph_prefill_raw_swa`) — isola
   se a corrupção acontece durante a própria layer 0 ou depois (aliasing tardio).
2. Conferir a aritmética de grid/views de `vk_store_raw_kv`, `vk_comp_prefill_pool`
   e `vk_qkv_norm_rope_store` para n_tok>512 (limites u16/u32, `gl_WorkGroupID`
   vs tamanho de buffer, views com offset).
3. Verificar adjacência de alocações: qual buffer precede `layer_raw_cache[il]`
   no heap de spans e o que escreve nele com n_tok grande.
4. Reprodução determinística: o mesmo pior elemento (160,449) nos caps 512 e
   600 sugere determinismo — rodar o cap 512 duas vezes para confirmar (se
   variar ⇒ corrida; se fixo ⇒ OOB determinístico de layout).

---

## 6. Causa raiz CONFIRMADA e correção (2026-08-23, sessão 3)

**Causa raiz:** `ds4_gpu_embed_tokens_hc_tensor` (`ds4_vulkan.c`) criava `rows` como
`ds4_gpu_tensor_view(out_hc, 0, n_embd*n_tokens*4)` — um **alias** para o prefixo
de `out_hc` (`n_hc` canais × `n_embd`). Em seguida despachava `vk_get_rows_f16`
(escrita em `rows`) e `vk_repeat_hc` (leitura de `rows` + escrita em `out_hc`
com `4×` replicação) **no mesmo command buffer com apenas um pipeline barrier
entre eles**. No RADV, para batches grandes (≳ 430 tokens) o barrier não tornou
as escritas do primeiro dispatch visíveis para as leituras do segundo de forma
confiável quando os buffers se sobrepõem — manifestando como não-determinismo
de ~2e-04 no prefixo (teste `embed_tokens_hc` com mesmo prefixo, N=216 vs 430)
que amplifica via sinkhorn HC (3.64) e por toda a rede até `YouYou`.

**Correção:** `rows` como alocação separada (`ds4_gpu_tensor_alloc`) em vez de
view, eliminando o alias. Custo: +`n_embd*n_tokens*4` temporário (≤ 3 MB para
430 tokens). Validado:

| Teste | Antes | Depois |
|---|---|---|
| `embed_tokens_hc` prefix determinismo (N=216 vs 430, mesmo prefixo) | max diff 2.4e-04 | **0.0** |
| `embed_tokens_hc` determinismo (N=216 ×2, mesmos inputs) | 3.1e-04 | **0.0** |
| Geração one-shot `nat600` / `nat1862` / `probeA(1300)` | YouYou / vazio | **coerente** |
| Paridade harness | 1844 checks | **1844 checks, 0 falhas** |

O bug explica o limiar observado (440–600 tokens): batches grandes ativam o
caminho `rows` aliasado com mais paralelismo e o efeito de cache torna a
corrida visível; batches pequenos (≤ 300 tokens, ≤ 8 workgroups por token)
ficam abaixo do limiar de visibilidade. Também fecha a questão aberta §4 do
`AUDIT-2026-08-19` (prefill fresco 1862 → YouYou).

**Status:** **CORRIGIDO** para o bug principal (aliasing). `F2` foi reativado após
este fix e voltou a corromper em 1300 tok (`_ )  problems…`), independente do
aliasing — permanece revertido para investigação separada do caminho F16
(provavelmente `vk_attn_prefill` com n_comp 325). Ganho +2–3% e −50% RAM
permanecem válidos para re-flip futuro após correção do caminho F16.

---
*Sondas e logs: `/tmp/probe*.txt`, `/tmp/pA*.out`, `/tmp/gt300.out`, `/tmp/gt512.out`,
`/tmp/gt600.out` (efêmeros — casos mínimos reproduzíveis descritos acima).
Controles: build f32 vs f16 via flip de 1 linha em `ds4.c`; CPU via `./ds4 --cpu`.*
