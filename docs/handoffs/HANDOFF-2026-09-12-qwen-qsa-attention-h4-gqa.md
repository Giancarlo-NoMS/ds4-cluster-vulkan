# HANDOFF — 2026-09-12d — Qwen QSA atenção online com 4 heads por WG (GQA sharing)

Status: **promovido a produção (default).**  O kernel de atenção online do
prefill agora processa quatro query heads do mesmo grupo KV por workgroup,
reusando as cargas de K/V.  A aritmética por head é idêntica à de produção,
então o resultado é bit-exato.

- Contexto: [HANDOFF-2026-09-12-qwen-attention-wmma-dense.md](HANDOFF-2026-09-12-qwen-attention-wmma-dense.md)
  mediu o WMMA dense em 272,6 ms vs 203,5 ms da produção e recomendou
  compartilhar K/V entre heads.  Esta sessão implementou a ideia no próprio
  kernel online (SIMT), sem coopmat, e resolveu o gargalo.

## 1. Causa raiz

`vk_qwen_attention_indexed_online_batch.comp` lança um workgroup por
(token, head).  Com 24 query heads sobre 2 KV heads (GQA 12:1), cada
elemento de K/V é lido 12 vezes por token.  Na medição anterior o estágio
gastava ~203,5 ms por chunk de 128 (~17 ms/camada) e o tráfego L2 estimado
era ~6,5 GB/camada — um kernel limitado por banda L2, não por FLOP.

## 2. Mudança

Novo shader `vulkan/shaders/vk_qwen_attention_indexed_online_batch_h4.comp`:

- um workgroup de 32 lanes por (token, grupo de HG heads do mesmo KV head);
- K/V carregados uma vez por key slot e reusados por HG streams de
  online-softmax independentes;
- HG é uma **specialization constant** (2/3/4/6/12), com guarda de
  divisibilidade de `n_head` e do tamanho do grupo GQA;
- a aritmética por head é byte-a-byte a de produção: mesmos `qv`/`accum`
  por lane, mesmo `subgroupAdd(dot)`, mesma atualização online `m/l`, mesma
  divisão final.

Wiring em `ds4_gpu_qwen_attention_indexed_online_batch_tensor`: o caminho
H4 é o default; `DS4_QWEN_QSA_ATTN_H4=0` volta ao kernel de um head.
`DS4_QWEN_QSA_ATTN_HG` permite varrer a geometria.

## 3. Medições (story ctx2048, chunk 128)

| caminho | `batch_qsa_batched_attention` | prefill |
|---|---:|---:|
| produção 1 head | **203,5 ms** | **35,68 t/s** |
| H4 default (4 heads) | **109,5 ms (1,86×)** | **36,54 t/s (+2,4%)** |
| HG=6 | 110,6 ms | 36,42 t/s (sem ganho extra) |
| WMMA dense (opt-in) | 272,6 ms | 35,0 t/s |

Matriz incremental story/security × 128/512/2048/8192 (H4):

| fronteira | story | security |
|---:|---:|---:|
| 128 | 21,21 | 22,10 |
| 512 | 29,73 | 29,03 |
| 2048 | 41,07 | 38,67 |
| 8192 | 41,04 | 40,05 |

Ganho de +3,1–5,7% em ctx2048/8192 sobre o baseline promovido anterior
(story 39,82→41,07 em 2048; 38,82→41,04 em 8192), onde a atenção pesa mais.

HG=6 não melhora sobre HG=4: o estágio deixou de ser limitado por banda
L2 e passa a ser limitado pelo trabalho por key (reduções/exp).

## 4. Correção

- **Trajetória byte-idêntica** ao baseline em story/security ×
  128/512/2048/8192 (matriz completa em `matrix-*-attnh4.log`).
- Trajetória ctx128 de 16 tokens idêntica.
- Decode inalterado (15,2–15,5 t/s).
- Zero fault de GPU em toda a campanha.

## 5. Controles

| propósito | switch |
|---|---|
| voltar ao kernel de 1 head | `DS4_QWEN_QSA_ATTN_H4=0` |
| geometria de heads (2/3/4/6/12) | `DS4_QWEN_QSA_ATTN_HG=N` (default 4) |
| WMMA dense (experimental, mais lento) | `DS4_QWEN_QSA_WMMA_ATTN=1` |

## 6. Relação com o WMMA

O WMMA dense causal continua no tree como opt-in documentado (272,6 ms;
256 VGPRs, 1 subgroup/SIMD).  A recomendação "compartilhar K/V entre heads"
foi mais bem realizada no kernel SIMT: sem staging, sem coopmat, bit-exata e
1,86×.  Para esta forma (head_dim 256, GQA 12:1, seleção por lista), o
caminho SIMT com reuso de K/V é o desenho certo; o WMMA não deve ser
retomado sem mudar o cache para F16 (para `coopMatLoad` direto) ou o
mapeamento de linhas — e o ganho restante é pequeno frente ao MoE.

## 7. Artefatos

`docs/audits/artifacts/qwen-prefill-20260912/`:

- `ds4-attnh4-prof.{csv,log}` — perfil (atenção 109,5 ms).
- `ds4-attnh4-ctx2048.{csv,log}` — autoridade com a flag.
- `ds4-attnh4-default-ctx2048.{csv,log}` — default promovido (36,54 t/s).
- `matrix-{story,security}-attnh4.log` — matriz bit-idêntica.
- `ds4-attnh6-prof.{csv,log}` — HG=6 (sem ganho).
- `smoke-attnh4-ctx128.log` — trajetória curta.
