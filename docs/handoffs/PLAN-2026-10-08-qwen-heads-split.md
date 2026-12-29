# Plano — Qwen #3: particionar GDN/QSA por heads 50/50 (2026-10-08)

Campanha #3 do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8.  É o maior alvo Qwen restante depois do T4: perfil pós-T4
(`artifacts/qwen-ple-20261008/qwen-post-t4-profile.txt`) mede **GDN+QSA
replicados = 1121,6 + 288,0 = 1409,6 ms/M64 no worker (31,8% do rank)** e
297,9 + 74,7 = 372,6 ms/M64 no líder.  O teto bruto da metade é ~705
ms/M64 W + ~186 ms/M64 L, menos o gate novo (~655 KB/layer × 48 = 31,5
MB/M64; wire floor ~10 ms/M64 + signal/merge).  No decode, GDN+QSA ≈
23,6/45,3 ms/token (L/W) no audit F32; com o T4 o peso relativo subiu.

## O que já existe (reusar)

- `ds4_qwen_gdn_head_partition_contiguous(rank, world, value_heads,
  qk_heads, &part)` (`ds4_qwen4exp.c`) — partição contígua validada em
  `tests/test_qwen_heads_partition.c`.
- `qwen_vulkan_gdn_value_heads_for_rank()` (`ds4.c`) — gating por
  env/hello, hoje **decode-only** (`n_tokens <= 1`).
- `qwen_vulkan_gdn_recurrence/split` já move o **state** para a janela de
  heads e o `ssm_out` por K-slice (contrato Q5_K/Q6_K×Q8_K legado).
- `qwen_vulkan_tp_attn_split_enabled()` + o **gate de denso**
  (`qwen_vulkan_tp_dense_gate_transport_ready`, hello
  `ds4_tp_qwen_attn_split_requested`) — transporte e redução do output
  split já negociados no par.
- `tests/test_qwen_heads_partition.c` para a partição.

## O que falta (por etapa)

1. **Contrato final Q8_0×F32**: os caminhos de split legados são
   Q5_K/Q6_K×Q8_K.  Criar/validar as variantes Q8_0 dos matvecs de
   projeção (row-split com `row_offset`) e do `ssm_out` K-slice Q8_0,
   sem tocar a semântica (o audit proíbe simplesmente ativar os knobs
   legados).
2. **GDN por camada (36)**: cada rank computa a metade contígua de value
   heads (24/48) de:
   - QKV projection (row-split; Q/K heads correspondentes à janela);
   - control z/alpha/beta + gate (row-split);
   - conv + recorrência com **estado local** (a infra já faz no decode;
     estender ao batch/prefill);
   - `ssm_out` K-slice → partial F32 e **um gate ATTENTION por
     camada** somando os dois partials antes do HC (o HC continua
     replicado, como o audit exige).
3. **QSA por camada (12)**: 12/24 query heads e 1/2 KV heads por rank,
   KV cache local, indexer global preservado, projeções row-split,
   atenção por head, output K-slice + o mesmo gate.
4. **Gate**: um por camada (nunca GDN e QSA na mesma), payload F32
   n_embd×tokens; reusar o transporte/wire do gate de denso e a ordem
   de redução existente.  Rollback/transaction do estado no primeiro
   uso de cada camada (o par pode falhar e cair no replicado).
5. **Qualificação**: não é bit-exato (soma dos partials pela metade +
   gate); exigir mesma-classe do audit: determinismo same-arm, primeira
   divergência em near-tie, trajetória 16/16 quando possível, e
   **resolver/contornar a flake de digest COMMON-RISK** (hoje ~40% dos
   runs) antes de confiar em E2E — repetir same-arm e comparar digests
   por camada.

## Ordem sugerida e riscos

- Protótipo de mecanismo primeiro: medir o gate isolado (payload/ordem)
  e a paridade do split Q8_0 contra o replicado num microbench.
- Depois GDN (maior: 1122 W / 298 L), começando pelo par
  QKV+control+recurrence+ssm_out de **uma** camada atrás de flag
  (`DS4_QWEN_DENSE_GDN_SPLIT` existe; usar um flag novo para o contrato
  final) e A/B por camada.
- QSA depois, com menos camadas e atenção auto-contida.
- Riscos: alto TP/estado/ordenação, digest flaky, regressão silenciosa
  se o gate não cobrir rollback.  Não promover sem A/B E2E e
  qualificação de trajetória.

## Etapa 1 executada (2026-10-08) — split GDN ssm_out Q8_0

Evidência: `docs/audits/artifacts/qwen-gdn-split-20261008/stage1.txt`.

- Braço **Q8_0 × F32** no `qwen_vulkan_gdn_ssm_out_kslice_rows`; enabler
  e `gdn_output_split` aceitando Q8_0.
- **Quatro bugs de geometria do split legado corrigidos** (head_blocks
  min→gcd; q/k com o mesmo ponteiro no frontend → janelas separadas;
  z sem janela por bloco; v/decay/beta com offset local em buffers
  globais → offset global).  O split nunca havia funcionado no 48/16.
- Resultado: trajetória ON×ON determinística e **OFF×ON 16/16, top8 8/8,
  drift 0,174**; decode **+1,69%** (5,625→5,72 t/s).  O +5,7% anterior
  era do caminho errado.
- Mantido **opt-in** (`DS4_QWEN_DENSE_GDN_SPLIT=1`): ganho pequeno e
  contrato de decode não bit-exato.

**Próxima etapa**: row-split de QKV + control (e conv) por heads no
decode (depois prefill), com o gate já validado; teto ~22 ms/token W +
~12 L (~12% decode no par).  Depois QSA 12/24 heads.

Binário final `db491c703bfa409c` L+W (default: split off, T4 ON).
