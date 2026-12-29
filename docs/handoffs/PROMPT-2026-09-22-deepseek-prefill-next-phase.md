# PROMPT — DeepSeek V4 prefill: próxima fase single-node (2026-09-22)

Prompt self-contained para uma sessão nova. Leia de cima a baixo antes de
tocar em código. Base: `docs/audits/AUDIT-deepseek-v4-prefill-vulkan.md`
(2026-09-20) + os handoffs das campanhas 1–5. **Escopo desta fase:
single-node apenas.** O par TP-EP está fora (o worker será reinstalado; o
hang do chunk 4096 foi investigado e encerrado como específico da máquina
worker — ver `HANDOFF-2026-09-21-deepseek-tp-q8k-qualification.md` §8).
Não rode nada no worker, não mude o caminho TP.

## 1. Estado a confiar (reconfirmar por hash antes de começar)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `2e8fc3dee68a4786` (inclui os fixes S3/S4 do audit + `DS4_VK_DISPATCH_TRACE`/`DS4_VK_GATE_SERIALIZE` env-gated) |
| `ds4.c` | `7084bac9d767c8f0` |
| `ds4_vulkan.c` | `1fd86d5705681431` |
| `vulkan/vk_setup.c` | `6109f26cbfb80b14` |
| `vulkan/vk_pipeline.c` | `be55982290b75e6c` |
| `tests/test_vulkan_parity` | `5e1cf405a56db019` (fonte `c9ee36c9423c550a`) |
| `tests/test_vk_microbench` | `c4a6508bef82a8aa` |
| `ds4-bench` | `3627b0850397dde9` |

Reconstrua com `make -j16 vulkan-incremental` (o namespace de objetos é
`build/vulkan/obj`; `make ds4` puro usa flags erradas e não compila).

### Campanhas já promovidas (NÃO refazer)

1. **Poda exata da atenção** (2026-09-20, bit-exata): bounds causais/janela
   por query + bound comprimido `c < (qpos+1)/ratio`, máscara pré-checada.
   F1024 17.4→24.3 t/s (1.39×), F2048 1.79×, F4096 2.46×; kernel 3.29×.
   Ver `HANDOFF-2026-09-20-deepseek-prefill-attn-prune.md`.
2. **MoE tile TILE_M=2** (expert-major, bit-exato): F1024 24.26→26.80
   (+10.5%), F4096 20.43→22.20 (+8.7%). Kill: `DS4_VK_MOE_TILE=0`.
3. **Q8 dense geometry** (3x16 etc.): F1024 +4.4%, F4096 +1.8%.
4. **Atenção indexada: travessia direta dos IDs ascendentes** (`USE_TOPK`,
   bit-exata vs máscara): kernel 1.12×@C=1024 / 1.32×@C=2048; modelo F4096
   +1.0%. Kill: `DS4_VK_ATTN_TOPK_MASK=1`.
5. **Q8_K experts single-node** (promovida): quantizador exato fp64, pair
   TILE_M=4 com `dotPacked4x8EXT`, sum6 Q8K. F1024 27.81→31.53 (+13.4%),
   F4096 22.47→24.86 (+10.6%), F8192 22.02→24.23 (+10.0%). Kill:
   `DS4_VK_MOE_Q8K=0`. Ver `HANDOFF-2026-09-21-deepseek-q8k-experts.md`.

O perfil por estágio do AGENT.md é **anterior** à campanha 5 — **re-perfile
o build atual** antes de escolher (ver §3).

## 2. O que falta do audit (backlog restante)

O top-5 do audit, com o estado real de hoje:

| # | Campanha | Estado |
|---|---|---|
| 1 | Poda exata + consumo direto dos IDs | **FEITA** (campanhas 1 e 4) |
| 2 | MoE grouped reuse (tiles multi-token, decode-once) | **PARCIAL** (TILE_M=2/4; falta o scheduler compacto + reuse real) |
| 3 | **Compressor batching + submission** | **ABERTA** ← prioridade |
| 4 | Dense/HC geometry (HC FP16×FP16 sem tile) | **PARCIAL** (Q8 dense feito; HC aberto) |
| 5 | Shared expert fusion + liveness | **ABERTA** |

Ordem sugerida desta fase: **3 → 5 → 4 → 2** (impacto/risco do audit;
rank 3 é baixo custo e alta confiança).

## 3. Metodologia obrigatória

1. **Medir primeiro.** Baseline sem instrumentação e perfil de baixa
   perturbação do build atual, F1024 e F4096, prefill fresco 1 chunk:
   ```bash
   # baseline (sempre sob o guard)
   GTT_LIMIT_GIB=95 MEM_FLOOR_MIB=1200 scripts/vk-test-guard.sh /tmp/pf-base.txt "base F1024" -- \
     env DS4_VK_SKIP_MEM_GATE=1 ./ds4-bench -m ds4flash.gguf \
     --prompt-file speed-bench/promessi_sposi.txt \
     --ctx-start 1024 --ctx-max 1024 --step-incr 1 --gen-tokens 0
   # idem com --ctx-max 4096
   # perfil por kernel (soma TS deve fechar com o wall)
   GTT_LIMIT_GIB=95 MEM_FLOOR_MIB=1200 scripts/vk-test-guard.sh /tmp/pf-ts.txt "ts F1024" -- \
     env DS4_VK_SKIP_MEM_GATE=1 DS4_VK_TS=1 ./ds4-bench -m ds4flash.gguf \
     --prompt-file speed-bench/promessi_sposi.txt \
     --ctx-start 1024 --ctx-max 1024 --step-incr 1 --gen-tokens 0
   ```
   Guarde os artefatos em `docs/handoffs/artifacts/deepseek-prefill-<fase>/`
   (CSV, log, `.txt.postrun`) e confirme a proveniência (hash do `ds4`).
2. **Uma mudança por vez**, com A/B real F1024/F4096 (2–3 runs por braço;
   reporte a variância). Microbench só como gate do kernel, nunca como
   autoridade de ganho.
3. **Gates de correção** (dependendo do contrato da mudança):
   ```bash
   DS4_VK_MOE_ONLY=1 ./tests/test_vulkan_parity          # recorte DeepSeek
   DS4_VK_ALLOW_FULL_PARITY=1 ./tests/test_vulkan_parity # parity completa
   DS4_MB_M14_ONLY=1 DS4_MB_NT=1024 ./tests/test_vk_microbench
   ```
   Para mudanças declaradas bit-exatas: logits de fronteira byte-idênticos
   (`--dump-frontier-logits-dir` / `--dump-logits`) + trajetória greedy
   determinística. Para mudanças de contrato numérico: documente o contrato
   de referência e o erro medido (como a campanha 5 fez).
4. **Disciplina de código**: sem variantes semânticas permanentes; switches
   só para diagnóstico/validação. Kill switch para toda promoção. Comente
   o porquê (ordem, layout, cache, precisão).
5. **Segurança**: um run de modelo por vez; nunca iniciar com memória da
   run anterior drenando; o gate de admissão do tree recusa DeepSeek
   residente nesta máquina (96 GB) — use `DS4_VK_SKIP_MEM_GATE=1` **apenas**
   dentro do `vk-test-guard.sh`. Capture um snapshot com
   `scripts/vk-session-snapshot.sh` quando o run for longo.

## 4. Campanha A (rank 3) — Compressor batching + submission

**Problema (audit §4).** A finalização do compressor emite RoPE **uma vez
por linha comprimida**: no B=1024 fresco são ~10 400 dispatches de RoPE por
chunk (20 layers ratio-4 × (1024/4) × 2 + 20 × (1024/128)); a B=4096,
~41 600. Além disso `ds4_gpu_tensor_fill_f32` submete o CB corrente com
`wait=false` antes de gravar o fill (2 fills por compressor fresco), então o
grafo "por camada" pode ter ~120 fronteiras de submissão por chunk.

**Alvo.** (a) RoPE batizada com posições strided (uma dispatch por
compressor/chunk em vez de C_new) → ~60 dispatches/chunk neste regime;
(b) gravar os fills de estado **dentro do CB corrente** (sem submit), se a
ordem/lifetime permitir; (c) preservar ratio-4 overlap, ratio-128, chunks
desalinhados, replay/prefix capture e a ordem de redução.

**Âncoras (árvore atual).** `ds4_vulkan.c:12366`
(`ds4_vk_comp_prefill_finish`), região dos fills/finalização em
`ds4_vulkan.c:12440–12560`, `ds4_gpu_tensor_fill_f32` em
`ds4_vulkan.c:2407`, o loop em `ds4.c:31836–32450`, e os shaders de RoPE do
compressor (`vulkan/shaders/vk_rope_tail.comp` e variantes — verifique qual
variante o finalizador usa).

**Gates.** Parity completa; logits byte-idênticos (o batch de RoPE deve ser
bit-exato se preservar a ordem/rounding por linha); A/B F1024/F4096.
Meça também a contagem de dispatches antes/depois (um contador no
`DS4_VK_DISPATCH_TRACE` ou o TS) — o ganho esperado é de CPU/submissão, então
o perfil por estágio deve mostrar a queda no host/overlap.

## 5. Campanha B (rank 5) — Shared expert fusion + liveness

**Problema (audit §§8,10).** O shared expert emite 4 dispatches (gate, up,
SwiGLU, down) com gate/up lendo a mesma linha normalizada e materializando
duas saídas FP32. O pair roteado grava `gate`/`up` de diagnóstico
incondicionalmente (96 KiB/token/layer; 96 MiB a B=1024) que o sum6 fundido
não consome. O scratch `routed_down [B,6,4096]` não é usado pelo sum6 fundido
mas continua alocado/validado.

**Alvo.** (a) fundir gate/up/SwiGLU do shared com preparação única de X
(preservando clamp/rounding); (b) remover os stores de diagnóstico gate/up
do par roteado quando o consumidor é o sum6 (cuidado: os dumps de debug e a
parity podem depender deles — condicione); (c) enxugar o scratch morto com
lifetime verificado.

**Gates.** Parity completa + logits byte-idênticos (fusão de epílogo com o
mesmo contrato aritmético); microbench M14 do pair/sum6 para confirmar que
nada regrediu; A/B F1024/F4096.

## 6. Campanha C (rank 4) — HC FP16×FP16 tiling + dense retune

**Problema (audit §2).** A projeção HC dobrada usa `vk_rms_norm_f16` +
`vk_matvec_f16x16` **sem tile de token** (grid `(24,B)`, 32 threads), 86
vezes por chunk. O resto do dense Q8 já tem tile (campanha 3).

**Alvo.** Tilar o matvec FP16×FP16 do HC (RR rows × TR tokens) preservando
**o arredondamento half** do contrato atual (não é substituível por
FP16×FP32 genérico); depois retunar os shapes reais de Q8/grouped/FP16 com
medição.

**Gates.** `tests/test_vk_microbench` para o kernel; parity + logits; A/B
F1024/F4096. Cuidado com VGPR/spills: o audit marca LDS/WG maiores como
UNCERTAIN sem ISA — inspecione o ISA gerado se for mexer em geometria.

## 7. Campanha D (rank 2) — MoE grouped reuse (só se as medições justificarem)

**Problema (audit §§8–9).** Mesmo com o tile TILE_M=2/4, o kernel ainda
processa poucas linhas por expert por workgroup; o audit pede um scheduler
com histograma real de `m_e`, tiles compactos por `m_e` (com fallback
tiny-row para B pequeno) e amortização do decode IQ2/Q2 entre as linhas já
presentes no chunk. Os kernels Q8_K atuais (TILE_M=4, integer dot) já são um
passo — o que falta é o **reuse real** e o scheduler.

**Primeiro passo obrigatório: medir.** Capture o histograma de rotas real
(contagens por expert e por linhas roteadas, bins 0/1/2–3/4–7/8–15/16–31/
32–63/64+, por camada/chunk) antes de projetar tiles. O modelo uniforme do
audit é só um null model.

**Cuidados.** Contrato IQ2_XXS/Q2_K (decode, correção afim, redução);
tails/padding; ownership TP intocado; não usar readback de GPU para
descobrir tamanho de trabalho.

## 8. Não fazer nesta fase

- Não tocar no caminho TP/two-node, não rodar no worker, não reabrir o hang
  do chunk 4096 (documentado; worker em reinstalação).
- Não reabrir a poda da atenção nem a travessia direta dos IDs (feitas).
- Não usar 6400 MT/s / kernel LTS / IOMMU (decisão do usuário).
- Não introduzir variantes semânticas permanentes nem "raise B" como ganho
  isolado (audit §6/§11).

## 9. Entrega esperada

1. Baseline + perfil do build atual (artefatos + números).
2. Campanha A implementada e medida (parity/logits + A/B), com kill switch.
3. Se o tempo permitir: campanha B (e C), cada uma com seu A/B e gates.
4. Handoff `docs/handoffs/HANDOFF-2026-09-22-deepseek-prefill-<campanha>.md`
   com estado a confiar (hashes), números, gates e o que ficou aberto.
   Atualizar `docs/AGENT.md`.
5. Não commitar sem o usuário pedir (a árvore tem WIP acumulado).
