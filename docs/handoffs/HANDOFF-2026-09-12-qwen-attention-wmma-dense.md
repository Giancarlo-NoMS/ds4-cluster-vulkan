# HANDOFF — 2026-09-12c — Qwen QSA atenção dense com WMMA (opt-in, não promovido)

Status: **kernel implementado e correto; performance medida pior que a
produção; mantido opt-in.**  Continuação da investigação P1, atendendo ao
pedido de usar WMMA onde ele é naturalmente relevante no prefill.

- Predecessores:
  [HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md](HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md)
  (P0 promovido) e
  [HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md](HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md)
  (P1; inclui o WMMA Q5 v2).

## 1. Alvo

`batch_qsa_batched_attention` custa ~203,5 ms por chunk de 128 tokens
(~17 ms/camada em ctx2048), contra ~0,6 ms/camada do `FLASH_ATTN_EXT` do
llama.cpp no mesmo contexto.  É o único estágio grande do prefill sem
contrato inteiro exato — o caso canônico para cooperative matrix.

## 2. Desenho implementado

`vulkan/shaders/vk_qwen_attention_wmma_dense.comp`:

- escopo dense causal: só é chamado quando
  `position + n_tokens <= 2051` (top_k + ratio - 1), regime em que a seleção
  QSA cobre o prefixo causal inteiro; a lista `selected` é ignorada e o
  kernel usa as posições brutas do cache K/V;
- um subgrupo (32 lanes) por (head de query, bloco de 16 tokens), grid
  `(24, ceil(n_tokens/16))`;
- QK^T e PV com `coopmat<float16_t,16,16>` e acumulação F32; K/V vêm do
  cache BF16 e são convertidos a F16 (exato) em LDS; Q F32 é arredondado
  para F16;
- softmax em duas passadas (máximo da linha, depois exp/P) para evitar o
  rescale online dos 16 acumuladores de saída;
- máscara causal por posição de query/key.

Wiring: `ds4_gpu_qwen_attention_indexed_online_batch_tensor` seleciona o
kernel quando `DS4_QWEN_QSA_WMMA_ATTN=1` e a condição dense vale; senão o
caminho online de produção permanece.

## 3. Correção

- A trajetória greedy de 16 tokens em ctx128 (story) é **byte-idêntica** ao
  baseline com o WMMA ativo, apesar da mudança numérica (arredondamento de Q
  e P para F16 e softmax por blocos).
- Sem NaN/infinitos; nenhum fault de GPU em nenhuma execução.
- A condição dense é verificada no host sem readback (`position + n_tokens`).

## 4. Performance (story ctx2048, chunk 128, GPU por chunk)

| caminho | `batch_qsa_batched_attention` | prefill total |
|---|---:|---:|
| produção online (F32 por key) | **203,5 ms** | **35,8 t/s** |
| WMMA dense (16 acumuladores) | 272,6 ms | 35,0 t/s |
| WMMA dense split-2 (8 acumuladores) | 395,0 ms | 34,0 t/s |

O WMMA é **1,34× mais lento** que a produção.  O split-2 piorou (2× de
trabalho redundante de QK e mais staging), então a versão completa foi
restaurada como o caminho opt-in.

## 5. Diagnóstico (captura ACO/estatísticas)

`docs/audits/artifacts/qwen-prefill-20260912/attn-wmma-isa/`:

```
VGPRs=256
Subgroups per SIMD=1
LDS size=27648
Pre-Sched VGPRs=157
```

- **1 subgrupo por SIMD**: os 16 acumuladores de saída (128 VGPRs) levam o
  kernel ao teto de 256 VGPRs; não há outra wave para esconder as latências
  de LDS/WMMA/barreira.
- ~1000 barreiras por workgroup (staging de K em 2 passadas, S, P, V), com
  apenas uma wave em voo.
- O kernel online de produção, apesar de reler K/V por head de query (12×
  redundância GQA via L2), tem ocupação alta e streaming simples.

## 6. Caminho de correção recomendado (próxima campanha)

1. **Compartilhar K/V entre heads dentro do workgroup**: mapear a dimensão
   M=16 como pares (token, head) — por exemplo 4 tokens × 4 heads — de modo
   que uma única tile K/V sirva 4 heads.  Reduz staging e aumenta a
   aritmética por byte; a máscara causal continua por linha.
2. **Passada única com rescale**: evita o QK dobrado; o rescale pode ser
   feito em LDS (16 fragmentos) ou com o truque de acumular O já corrigido.
3. **Tile de chaves maior (64)** para reduzir o número de rodadas de
   barreira.
4. Alternativa que elimina o staging de K: usar cache K/V **F16** (em vez de
   BF16) e `coopMatLoad` direto do buffer global via `buffer_reference`
   (o cache mode é configurável, mas isso muda a numérica do modelo inteiro
   e exige decisão).

## 7. Controles

| propósito | switch |
|---|---|
| habilitar o WMMA dense causal | `DS4_QWEN_QSA_WMMA_ATTN=1` (default off) |
| forçar o caminho online de produção | unset ou `=0` |

## 8. Artefatos

Em `docs/audits/artifacts/qwen-prefill-20260912/`:

- `smoke-attnwmma-ctx128.log` — trajetória idêntica com o WMMA ativo.
- `ds4-attnwmma-ctx2048.{csv,log}` — autoridade (35,0 t/s).
- `ds4-attnwmma-prof.log` — perfil com 272,6 ms no estágio de atenção.
- `ds4-attnwmma2-prof.{csv,log}` — variante split-2 (395 ms, rejeitada).
- `attn-wmma-isa/` — stats/NIR do kernel (256 VGPRs, 1 subgroup/SIMD).

## 9. Próximo passo único (resolvido na sequência)

O item 6.1 (compartilhar K/V entre heads) foi implementado **no kernel
online SIMT** na sequência desta sessão: 4 heads por workgroup, bit-exato,
atenção 203,5 → 109,5 ms (1,86×) e promovido a default.  Ver
[HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md](HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md).
O WMMA dense permanece opt-in como evidência negativa; para retomá-lo seria
preciso cache F16 com `coopMatLoad` direto ou outro mapeamento de linhas.
