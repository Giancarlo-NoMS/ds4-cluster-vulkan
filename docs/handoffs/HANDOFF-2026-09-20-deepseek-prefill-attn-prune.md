# HANDOFF — DeepSeek V4 prefill: poda exata da atenção (2026-09-20)

Primeira campanha do `AUDIT-deepseek-v4-prefill-vulkan.md` (§6, rank 1):
eliminar o trabalho de QK comprovadamente impossível na atenção de prefill.
Escopo restrito ao shader de atenção DeepSeek; nenhum caminho Qwen foi tocado
(o backend Qwen usa seus próprios shaders de atenção).

## 1. Estado a confiar (fim desta sessão)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4.c` | `7084bac9d767c8f0` (inalterado) |
| `ds4_vulkan.c` | `27e2c427dc3932e6` (inalterado) |
| `vulkan/vk_pipeline.c` | `ccc691f9cde3a5de` (inalterado) |
| `vulkan/shaders/vk_attn_prefill.comp` | `84c3bd658af94f96` (mudou) |
| `vulkan/shaders/spv/vk_attn_prefill.spv` | `4c30e2a3bc59499e` (mudou) |
| `tests/test_vulkan_parity.c` | `9f1b7d4e6abe2cac` (mudou: gate `DS4_VK_ATTN_ONLY`) |
| `ds4-bench` (podado) | `4395bf197cb7d29d` |
| `tests/test_vulkan_parity` | `9f1b7d4e6abe2cac` |

Binário de controle (shader denso do HEAD, mesma árvore): `ds4-bench-dense`
= `7581b41690b8aad0`. Artefatos e logs em
`docs/handoffs/artifacts/deepseek-prefill-attn-20260920/`.

## 2. O que mudou

`vk_attn_prefill.comp` (kernel default, 1 wave32 por (query, head)) deixou de
varrer `n_kv + n_comp` chaves e mascarar depois do dot. Agora:

1. **Raw**: o intervalo válido é calculado exatamente por query —
   `first_kpos + k <= qpos` (causal) e `qpos - kpos < window` (janela).
   O loop raw percorre só `[raw_lo, raw_hi]`.
2. **Comprimidas**: sem máscara explícita, `c < (qpos+1)/ratio` limita o loop
   a `comp_hi = min(n_comp, (qpos+1)/ratio)`.
3. **Máscara explícita** (atenção indexada): a máscara é lida *antes* de
   carregar K/arredondar/dotar; `cm <= -1e30` faz `continue`. O caminho
   indexado já ordena os IDs ascendentes, então a ordem das chaves válidas
   não muda.

Ordem das chaves válidas é preservada (raw ascendente, depois comp
ascendente), então o online-softmax acumula na mesma ordem. Um estado
totalmente mascarado difere apenas em `S` (o denso soma `exp(0)=1` por chave
mascarada quando `M` é `-1e30`/`-inf`), mas `O` permanece 0 nesse estado e o
primeiro key válido zera `S` (`ms=0`) ou o sink final domina; a saída `O/S` é
bit-idêntica. Essa transição está comentada no shader.

O shader tiled opt-in (`DS4_VK_ATTN_PREFILL_TILED=1`) **não** foi podado
(duas queries por warp exigem união de intervalos por warp); permanece o
caminho denso de controle. O kernel `skip` aproximado também não mudou.

## 3. Validação (tudo verde)

| Gate | Resultado |
|---|---|
| `DS4_VK_ATTN_ONLY=1` (novo gate DeepSeek-only, sem Qwen) | 186/0 |
| `DS4_VK_ALLOW_FULL_PARITY=1` (parity completa) | **1956/0** |
| `test_attn_skip` tau=0 (baseline podado vs kernel skip denso, `md0 == 0.0`) | bit-exato |
| A/B CPU-oracle, 22 casos de prefill/ubatch (raw, range, window, mixed f16/f32, máscara, ring, first_kpos) | erros idênticos até o último dígito |
| Logits reais do modelo (F512, `--dump-frontier-logits-dir`) | **byte-idênticos** (`de3c446ee4ea1182e3009201f03dc54f`) |

O gate `DS4_VK_ATTN_ONLY` foi adicionado ao `test_vulkan_parity.c` como
recorte DeepSeek-only (flash, verify-n1, skip, prefill baseline+tiled,
output Q8). É aditivo; nenhum teste Qwen mudou.

## 4. Medições (modelo real, prefill fresco, 1 chunk, `--gen-tokens 0`)

`ds4flash.gguf` (80.76 GiB, IQ2_XXS×Q2_K), GFX1103 (780M), mesma máquina,
`DS4_VK_SKIP_MEM_GATE=1` (ver §5), guarda `vk-test-guard.sh`
(GTT limit 95 GiB, piso 1.2 GiB).

| Frontier | Denso (t/s) | Podado (t/s) | Ganho |
|---:|---:|---:|---:|
| 1024 (r1/r2/r3) | 17.42 / 17.44 / 17.48 | 24.28 / 24.24 / 24.32 | **1.39×** |
| 2048 | 12.76 | 22.87 | **1.79×** |
| 4096 (indexado ativo) | 8.29 | 20.43 | **2.46×** |

Atribuição por kernel (`DS4_VK_TS=1`, 43 camadas, F1024):

| kernel | denso | podado | speedup |
|---|---:|---:|---:|
| `vk_attn_prefill_spv` | 43 × 550.3 ms = **23.66 s** | 43 × 167.2 ms = **7.19 s** | **3.29×** |

O delta de wall-time (58.8 s → 42.2 s no F1024) fecha com o delta do kernel
(16.47 s), ou seja, o ganho medido é atribuível ao shader. O `DS4_VK_TS`
não perturbou de forma mensurável (24.32 vs 24.28 t/s).

O ganho cresce com B exatamente como previsto na auditoria: o denso visita
`B²` chaves raw por query/head contra `128·B − 128·127/2` válidas (8.5× em
B=1024, 32.5× em B=4096), e `B·C` comprimidas contra `≈B²/8`.

## 5. Achados de ambiente (não é regressão desta campanha)

- **Ghost de memória GPU-LRU**: após runs anteriores, ~30 GiB de páginas do
  modelo ficaram no LRU da GPU (`nr_gpu_reclaim` ≈ 8.0M páginas) fora de
  `Cached`/`MemAvailable`. `posix_fadvise(DONTNEED)` não as remove; um
  balloon anônimo controlado (44 GiB, 1 GiB por passo) drenou para 0 e subiu
  `MemAvailable` de 57.5 para ~91 GiB. Script ad hoc em
  `/tmp/ds4-attn-campaign/gpu-reclaim-balloon.c`.
- **Gate de startup novo (working tree) bloqueia DeepSeek residente nesta
  máquina**: `planned 84.82 GiB (target 80.76 + KV 0.07 + graph 3.99) +
  margin 8.00 = 92.82 GiB > MemTotal 91.94 GiB` — impossível satisfazer,
  independente de cache livre. No HEAD o gate não existia (só um aviso de
  `MemAvailable >= 86 GiB`). Medições usaram `DS4_VK_SKIP_MEM_GATE=1`, com
  `oom_score_adj=1000` no engine (OOM mira o processo do engine, não o
  desktop); GTT pico 81 GiB, `MemAvailable` mínimo ~3–6 GiB. **Não** foi
  alterado porque a admissão é compartilhada com Qwen/GLM e o usuário
  congelou Qwen; fica como decisão pendente.

## 6. Próximos passos (ordem do audit)

1. **IDs selecionados diretos no indexado** (rank 1, 2ª metade): hoje o
   pre-check evita o dot, mas ainda itera `C` lendo máscara e materializa
   `[B,C]` f32. Com os IDs já ordenados, iterar só as ≤512 linhas
   selecionadas elimina a máscara e o loop sobre C (ganho extra em ctx
   longo, onde `C` chega a 8192).
2. **Compressor: finalização em lote + fills no CB** (rank 3) — alto
   benefício de host/dispatch, risco baixo.
3. **HC FP16×FP16 token-tiled** e retune Q8/grouped (rank 4).
4. **MoE agrupado** (rank 2) e **shared gate/up** (rank 5).

## 7. Reprodução

```sh
# build
vulkan/shaders/gen_spv.sh && make vulkan tests/test_vulkan_parity

# gates
DS4_VK_ATTN_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_ALLOW_FULL_PARITY=1 ./tests/test_vulkan_parity

# medição (prefill fresco, 1 chunk)
DS4_VK_SKIP_MEM_GATE=1 ./ds4-bench -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 1024 --ctx-max 1024 --step-incr 1 --gen-tokens 0
```

Controle denso: `git checkout HEAD -- vulkan/shaders/vk_attn_prefill.comp`,
`gen_spv.sh`, `make vulkan`, salvar o binário, restaurar o shader podado.

---

## 8. Addendum — campanha 2 (MoE): tile expert-major multi-token (PROMOVIDO)

### 8.1 Perfil fresco (pós-poda da atenção)

`DS4_VK_TS` de um prefill F1024 fresco (43 camadas, GPU):

| kernel | dispatches | total | share |
|---|---:|---:|---:|
| `vk_moe_pair_swiglu_ot3` | 43 | 14191 ms | 33% |
| `vk_moe_sum6` | 43 | 7518 ms | 18% |
| `vk_attn_prefill` | 43 | 7191 ms | 17% |
| `vk_matvec_q8_0_groups_tiled` (output_a) | 43 | 4040 ms | 9% |
| `qwen_q8_0_toktile` (215+86 disp) | 301 | 6810 ms | 16% |
| `vk_matvec_f16_tiled` | 209 | 1552 ms | 4% |
| `vk_rope_tail` (compressor) | 11062 | 124 ms | 0.3% |

O MoE roteado virou o dominante (51%). O pair roda a ~84% do roofline
de DRAM nos 26.6 GB de pesos IQ2_XXS por camada, com o decode IQ2
disputando o mesmo orçamento; o mecanismo certo é reusar o decode entre
as `m_e` linhas que já existem na camada.

### 8.2 Variantes testadas no microbench (`tests/test_vk_microbench`)

`n_tok=64`, 6 slots, geometria real de prefill; bit-exatidão checada
contra o OT-3 denso (`diff=0`):

| variante | VGPRs | subgr/SIMD | 64 tok | vs OT-3 |
|---|---:|---:|---:|---:|
| OT-3 denso (baseline) | 144 | 7 | 20.06 ms | — |
| tile T=4/NR0=4 (com guards) | 256 | 4 | 61.8 ms | +209% |
| tile T=2/NR0=16 (com guards) | ~160 | 7 | 18.5 ms | −7% |
| **tile T=2/NR0=8, sem guards, máscara por token** | 128 | 8 | **14.99 ms** | **−25.3% (1.34×)** |
| LDS T=4/NR0=8 (pesos decodificados em LDS int8) | ~120 | ~10 | 24.9 ms | +24% |

Conclusões:
- O gargalo do tile é o **branch de tail no laço quente**, não o decode.
  Trocar os guards `if (t < m)` por um select por token no load de `yl`
  (tokens inválidos viram 0, epílogo pula) deu 17.4 → 15.0 ms e mantém
  tiles parciais corretos (teste dedicado m=1: `diff=0`).
- A variante LDS (campanha 2a) é bit-exata mas **mais lenta**: o
  round-trip LDS por elemento/token custa mais que o decode economizado.
  Rejeitada; o teto do decode compartilhado é ~1.5–1.75× (o FMA por
  elemento/token permanece).
- T=4 estoura 256 VGPRs; T=2/NR0=8 é o ponto ótimo.

### 8.3 Integração (promovida a default)

Caminho novo no `ds4_vk_routed_moe_impl` (só tipos 16/10, i.e. DeepSeek):
`gather rowlist` (já existia) → `vk_moe_tile_build.comp` (descritores
expert-major) → `vk_moe_pair_swiglu_ot3_tile.comp` (T=2, NR0=8) → **sum6
denso inalterado**. Tudo bit-exato. O gather é obrigatório para agrupar as
entradas; o custo medido é 0.92 ms (gather) + 3.43 ms (tile build) por
chunk F1024.

- Default ON para `n_tokens >= 2` e `n_owned <= 256`.
- `DS4_VK_MOE_TILE=0` restaura o pair denso (kill switch).
- `DS4_VK_MOE_ROWLISTS=1` mantém o modo rowlist legado (com o sum6
  parcial não bit-exato) e desliga o tile, preservando o comportamento
  anterior.

**Correção de capacidade (AUDIT §9):** `counts`/`offsets`/`entry_of` do
rowlist eram alocados uma única vez; com o tile default, o primeiro uso
(`test_moe`, 4 experts) alocava pequeno e o teste seguinte (256 experts)
estourava o buffer. Agora as três capacidades são rastreadas e crescem
sob demanda, como `entries`.

### 8.4 Resultados no modelo real (IQ2_XXS, prefill fresco 1 chunk)

| Frontier | Baseline (atenção podada) | +Tile | Ganho |
|---:|---:|---:|---:|
| 1024 (2 runs) | 24.28 / 24.24 | 26.80 / 26.81 | **+10.5%** |
| 4096 | 20.43 | 22.20 | **+8.7%** |

Kernel `vk_moe_pair_swiglu_ot3_tile` @F1024: 43 × 242.0 ms = **10.40 s**
vs 14.19 s do OT-3 → **1.364×** no pair. `sum6` e atenção inalterados.

Validação: parity completa **1968/0** (inclui tile full/partial, TP 60/40
com tile, rowlist legado e baseline denso explícito), logits reais F512
**byte-idênticos** (`de3c446ee4ea1182e3009201f03dc54f`) no default e com
`DS4_VK_MOE_TILE=1`.

### 8.5 Próximo passo

Com o MoE FP32 no teto do que o decode compartilhado compra, o próximo
passo é **novo perfil** (com o tile default) para decidir entre:
retune do Q8 denso/output_a (26% do prefill) ou abrir o caminho
Q8_K/integer-dot nos experts (mudança numérica, ganho potencial maior).

---

## 9. Campanha 3 (Q8 dense/output_a) — PROMOVIDA

### 9.1 Varredura de geometria do toktile (M=1024, shapes reais)

`tests/test_vk_microbench` M12 varre (rr,tr) via specialization constants
(todas bit-exatas: mesmo mapeamento por lane, mesma ordem de 8 termos e
mesma árvore `subgroupAdd`). Tempos em ms:

| shape | seletor antigo | melhor | 3x16 | 5x12 | ganho |
|---|---|---:|---:|---:|---:|
| q_a 4096→1024 | 5x12 | 3x16 | 6.88 | 7.05 | +2.4% |
| kv 4096→512 | 5x12 | **5x12** | 3.64 | 3.55 | — |
| q_b 1024→32768 | 3x16 | 3x16 | 51.9 | 57.8 | — |
| out_b 8192→4096 | 5x12 | 3x16 | 51.2 | 53.9 | +5.0% |
| shared 4096→2048 | 5x12 | 3x16 | 13.40 | 14.14 | +5.2% |
| shared_dn 2048→4096 | 3x16 | 3x16 | 13.40 | 14.35 | — |

Seletor novo: contração com `out_dim >= 1024` usa 3x16 (q_a/out_b/shared);
`out_dim < 1024` (kv 512, HC down 320) mantém 5x12; expansão mantém 3x16.

### 9.2 output_a: kernel fused → 8× toktile com strides

O kernel fused `vk_matvec_q8_0_groups_tiled` (2 linhas × 32 tokens) media
**88.2 ms** no shape real (8 grupos × [4096→1024], B=1024) contra ~55 ms
dos 8 dispatches toktile 3x16 (1.60×). O toktile ganhou dois campos de
stride no push constant (56 B; `x_tok_stride`/`dst_tok_stride`, 0 =
ne00/ne01) para consumir os layouts group-blocked de `heads`/`low`, e o
`ds4_gpu_attention_output_q8_batch_tensor` passou a emitir 8 dispatches
toktile 3x16 quando `n_tokens >= 32` (decode segue no kernel fused;
`DS4_VK_Q8_GROUPS_TILED=0` restaura o fused). Bit-exato: mesmo mapeamento
por lane e mesma redução.

### 9.3 Resultados

| Frontier | Antes (tile MoE) | Depois (Q8) | Ganho |
|---:|---:|---:|---:|
| 1024 | 26.80 t/s | **27.97 t/s** | **+4.4%** |
| 4096 | 22.20 t/s | **22.60 t/s** | **+1.8%** |

`output_a` @F1024: 4.01 s (groups) → ~2.56 s (8× toktile). Validação:
parity completa **1968/0** (o caso NT3=32 do `test_attn_out_low_q8` agora
exercita o caminho toktile) e logits reais F512 **byte-idênticos**
(`de3c446ee4ea1182e3009201f03dc54f`).

**Infra:** o microbench passava 40 B de push constant para os kernels
tiled/toktile (PC real de 48 B, `n_tok` em +40); `n_tok` lixo fazia o
kernel processar tokens além do fim quando `NTOK % TR != 0` → write OOB +
ring reset. Corrigido para 48 B (tiled) e 56 B (toktile com strides).

---

## 10. Campanha 4 (atenção indexada: ID direto) — PROMOVIDA

### 10.1 O que mudou

O caminho indexado (`ds4_gpu_attention_indexed_mixed_batch_heads_tensor`)
deixou de materializar a máscara densa `[n_q][C]` f32 (-inf/0) e de varrer
as C linhas comprimidas com pré-check. O `vk_attn_prefill.comp` ganhou o
modo `USE_TOPK` (flags bit4): o ponteiro do topk ordenado viaja em `cmask`
e `top_k` em `ratio` (ambos ociosos nesse modo), sem crescer o push
constant de 128 B. O loop direto percorre os ids ascendentes, pula
ids inválidos/padding e consome K/V na mesma ordem do caminho de máscara,
com o **mesmo corpo inline** (helper com parâmetro de array media 1.8%
mais lento; dois loops separados ficaram mais rápidos).

`DS4_VK_ATTN_TOPK_MASK=1` restaura a máscara densa (kill switch de A/B).

### 10.2 Bug latente corrigido: sort bitonic incompleto

O `vk_sort_i32_rows_asc.comp` só ordenava corretamente tamanhos potência
de 2. Com 11 ids o resultado era `0..7,10,9,8` — o consumidor direto
visitava fora de ordem (1 ULP de diferença vs a máscara). Corrigido com
padding para a próxima potência de 2 preenchido com INT_MAX (top_k ≤ 512);
produção usa top_k=512 (potência de 2, sem mudança de comportamento), mas
o fix elimina a dependência latente e torna o direto bit-exato para
qualquer top_k.

### 10.3 Validação

| Gate | Resultado |
|---|---|
| Parity completa | **1973/0** |
| A/B in-test direto vs máscara (mesma seleção ordenada) | **maxdiff=0** (check permanente) |
| Logits reais F4096 (indexado ativo, C=1024) | **byte-idênticos** `341c778922be382f4f82b86f3d2ba85d` |

### 10.4 Medições

Kernel isolado no microbench (M9b: 64q × 64h, 512 selecionados por query,
128 raw + C comprimidas), 3 modos:

| C | ratio-visibility | máscara densa | ID direto | direto vs máscara |
|---:|---:|---:|---:|---:|
| 1024 | 17.81 ms | 13.64 ms | **12.15 ms** | **1.12×** |
| 2048 | 31.79 ms | 15.97 ms | **12.11 ms** | **1.32×** |

O tempo do direto é praticamente constante com C (12.1 ms), enquanto a
máscara escala com o número de iterações. No modelo (F4096, C=1024,
gen 0): direto 22.48 t/s vs máscara 22.25 t/s (+1.0%, dentro do ruído de
±1.5% do F4096; o ganho do kernel é 1.12× na parte indexada). Além do
tempo, o direto elimina a alocação/escrita da máscara `[B,C]` (até 128 MB
em C=8192).

**Nota:** o audit esperava "C dots → ≤512"; o pré-check da máscara já
eliminava os dots, então o ganho restante é o número de iterações + a
máscara, que cresce com C — por isso o efeito é pequeno em C=1024 e
grande em C≥2048.

---

## 11. Perfil novo pós-campanha 4 (2026-09-21, sem mudança de código)

Binário medido: `ds4-bench` `da61fd4dc7b04ad7` (o mesmo da campanha 4;
rebuild `gen_spv.sh` + `make` reproduziu byte-a-byte). Prefill fresco de 1
chunk, `--gen-tokens 0`, `DS4_VK_SKIP_MEM_GATE=1 DS4_VK_TS=1`, sob guard
(GTT limit 95 GiB, piso 1200 MiB). Sem faults. Gate `DS4_VK_ATTN_ONLY=1`
= 191/0. Artefatos completos em
`artifacts/deepseek-prefill-attn-20260920/profile2/` (SUMMARY.md + logs +
CSVs + postruns + parser).

Wall: **27.87 t/s @F1024** (36.74 s) e **22.35 t/s @F4096** (183.28 s).
A soma dos kernels TS fecha com o wall (36.73 s / 183.42 s), então a
agregação das janelas cobre o run inteiro.

| grupo | F1024 | % | F4096 | % |
|---|---:|---:|---:|---:|
| MoE pair + gather/tile-build | 10.40 s | 28.3 | 41.14 s | 22.4 |
| Q8 dense (`qwen_q8_0_toktile`) | 9.09 s | 24.7 | 36.32 s | 19.8 |
| MoE sum6 | 7.49 s | 20.4 | 29.96 s | 16.3 |
| atenção + indexer + topk | 7.38 s | 20.1 | 66.74 s | 36.4 |
| f16 + rms dense | 1.90 s | 5.2 | 7.40 s | 4.0 |
| HC | 0.21 s | 0.56 | 0.83 s | 0.45 |
| compressor | 0.13 s | 0.36 | 0.53 s | 0.29 |

F4096, atenção: ratio-4 indexada (21 camadas, C=1024) = **53.5 s (29.2%)**,
ratio-128 (20) = 10.1 s, sem compressão (2) = 0.9 s; índice do indexer
(`vk_indexer_scores_batch`) = 2.06 s (1.1%). Comparado ao perfil da
campanha 2, o Q8 dense caiu 38.26 → 36.32 s (−1.94 s, campanha 3) e o
resto ficou dentro do ruído (~±1%); wall 22.20 → 22.35 t/s (o ID direto da
campanha 4 não move o F4096 com C=1024, ver §10.4).

Reprodução: a de §7 com `DS4_VK_TS=1` e o mesmo guard; a rota de perfil
foi `--ctx-start N --ctx-max N` (N=1024/4096), sem `--dump-frontier-logits`.

---

## 12. Protótipo Q8_K + dot inteiro nos experts (2026-09-21, medição; sem integração)

Executa a recomendação 1 da sessão (medir (b) antes de abrir o contrato
numérico). Protótipos em `vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k*.comp`
e `vk_moe_sum6_q8k.comp`, consumidos apenas pelo teste M14 do
`tests/test_vk_microbench`; nenhum caminho de produção foi alterado
(`ds4-bench` segue `da61fd4dc7b04ad7`). O quantizador é o
`vk_qwen_q8_k_quantize` pré-existente.

Validação: pair gate/up **exatos vs o oráculo CPU Q8_K** (max_rel=0),
mid 8.2e-7 (associação float), pair T=4 **bit-exato vs T=2**, sum6
exato, mid q8k == CPU. Única divergência: o quantizador GPU difere do
`ds4_quantize_row_q8_K` em 4–23 bytes por run, todos em empates exatos
`prod = ±63.5` (`lrintf` → even, GPU → odd); resolver antes de promoção
com paridade.

Timings (ms/layer, 6 experts, IN=4096, MID=2048, OUT=4096):

| NT | pair FP32 | pair Q8K T=2 | pair Q8K T=4 | sum6 FP32 | sum6 Q8K | completo FP32 | completo Q8K T4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 58.8 | 52.3 (1.12×) | **35.3 (1.67×)** | 44.1 | 41.4 (1.07×) | 102.9 | **77.2 (1.33×)** |
| 1024 | 232.2 | 207.7 (1.12×) | **139.3 (1.67×)** | 174.7 | 163.8 (1.07×) | 406.9 | **304.7 (1.34×)** |

O T=2 sozinho rende só ~10%; o footprint int8 (4× menor) permite o T=4
sem o estouro de VGPR que inviabilizou o T=4 FP32, e o pair chega a
1.67×. Extrapolação E2E com o perfil §11: F1024 MoE 17.88→13.3 s
(**+14% t/s**), F4096 71.1→52.9 s (**+11% t/s**). Custos de integração:
tile-build T=4, dispatches do quantizador (0.5–1.6 ms/layer), oráculo
Q8_K na parity, e validação de rotas/logits (o caminho FP32 atual não é
o contrato; a CPU já usa o Q8_K).

Recomendação 2 (bit-exata) fechada sem mudanças: no M=4096 o 3x16 vence
todas as shapes (kv 13.98 vs 14.41 do 5x12; ganho absoluto ~0.02% E2E),
e a fusão shared gate/up não compensa — o sweep de RR mostra 6x16 =
15.96 ms vs 3x16 = 13.31 ms para uma matriz (linha extra custa mais que
proporcional; VGPR), então 3+3 linhas num WG ficaria acima de 2×3x16.
Artefatos: `artifacts/deepseek-prefill-attn-20260920/q8k-prototype/`.

> **Executado em 2026-09-21 (campanha 5):** a integração do Q8_K T=4 foi
> aberta e **promovida a default single-node** (+13.4% @F1024, +10.6% @F4096,
> +10.0% @F8192), com kill switch `DS4_VK_MOE_Q8K=0`. Ver
> `HANDOFF-2026-09-21-deepseek-q8k-experts.md` para o contrato, os cinco bugs
> corrigidos, a validação e as hashes. TP-EP ainda pendente.


