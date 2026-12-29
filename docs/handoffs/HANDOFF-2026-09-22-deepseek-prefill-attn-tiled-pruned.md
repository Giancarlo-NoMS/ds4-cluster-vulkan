# HANDOFF — DeepSeek V4 prefill: Campanha G (atenção tiled com poda exata)

Data: 2026-09-22 (-03). Prompt/audit: `AUDIT-deepseek-v4-prefill-vulkan.md`
§6, rank 8 (head/query tiles depois da poda exata). Artefatos:
`docs/handoffs/artifacts/deepseek-prefill-compressor-20260922/`
(`state-g/`, `state-g2/`, `g-dumps-*`, `g2-dumps-*`).

> Nota: o binário desta campanha foi reconstruído pelo rank 12 (wider
> loads no down tile); os hashes abaixo são os do build da época.  Estado
> atual no `RESUME.md` / handoff do rank 12.

## 1. Resultado

O kernel tiled opt-in (`vk_attn_prefill_tiled.comp`, 16 queries × 1 head por
workgroup) estava obsoleto: percorria **todas** as chaves com máscara. Portei
a poda exata do kernel denso promovido:

- **bounds por query** (causal + janela raw; visibilidade comprimida
  `c < (qpos+1)/ratio`);
- o warp percorre a **união das janelas raw** das suas 2 queries e carrega a
  linha K/V **uma vez por warp por chave**; a chave fora da faixa de uma
  query é uma identidade exata no softmax online (só acumula S no estado
  inicial todo-mascarado, como a primeira chave válida do caminho denso);
- a parte comprimida usa a contagem de visibilidade por query; no modo
  **topk** cada query percorre seus IDs ascendentes (sem compartilhar a
  linha, mas bit-exato por construção).

| Métrica (F1024) | denso | tiled podado | ganho |
|---|---|---|---|
| kernel `vk_attn_prefill*` (43 camadas) | 7 368,1 ms | **6 607,9 ms** | **1,115×** |
| soma dos histogramas TS | 29 073,0 ms | 28 314,3 ms | −759 ms |
| **E2E (2 reps)** | 35,26 / 35,24 t/s | **36,22 / 36,16 t/s** | **+2,7%** |

Bit-exato: dump de fronteira F1024 tiled **byte-idêntico** ao denso
(`6f808a9653b9508a`, o mesmo do par T8). Parity 2002/0 + MOE 96/0 (o harness
roda os dois kernels explicitamente). **Promovido a default** para
`n_q >= 16 && head_dim == 512`; kill switch `DS4_VK_ATTN_PREFILL_TILED=0`
volta o denso.

Acumulado do dia no F1024: baseline 31,5 → **36,2 t/s (+15%)**.

## 2. Estado a confiar (SHA-256 16)

| Arquivo | Hash |
|---|---|
| `ds4` | `f36408738cb602eb` |
| `ds4-bench` | `17352c421af0cc92` |
| `ds4_vulkan.c` | `32ba8a280fad742c` |
| `vk_attn_prefill_tiled.comp` | `f63b170574968fcf` |
| `tests/test_vulkan_parity` | `fc56f94aa5372e28` |
| `tests/test_vk_microbench` | `66558ce9eb9b25e6` |

## 3. O que ficou aberto

- F4096/long-context (topk ativo) do kernel tiled: não re-medido (headless
  fora de escopo nesta sessão); o ramo topk é por query e bit-exato por
  construção, e a parity cobre o caminho.
- WMMA/cooperative-matrix na atenção (rank 8 residual): UNCERTAIN, exige
  prova de tipo/precisão/geometria na GFX1103.
- Próximos ranks do backlog: ver o fechamento em `docs/AGENT.md`.
