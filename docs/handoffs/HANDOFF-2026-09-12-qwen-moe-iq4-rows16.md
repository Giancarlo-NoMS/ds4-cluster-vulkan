# HANDOFF — 2026-09-12e — Qwen MoE down: grouped IQ4_NL com 16 linhas/WG

Status: **promovido a produção (default).**  O produtor grouped IQ4_NL do
down roteado agora cobre 16 linhas de saída por workgroup com staging por
bloco; a aritmética é idêntica à de produção (bit-exata).

- Predecessores: [HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md](HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md)
  (P1; R16 full-K rejeitado, staged rejeitado) e
  [HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md](HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md)
  (H4 promovido).

## 1. Contexto e hipótese

Depois do P0 e do H4, o chunk de 128 tokens gastava ~2.895 ms de GPU, dos
quais o MoE roteado era ~1.724 ms (59%); o down IQ4 sozinho ~764 ms em 48
camadas (~16,3 ms/camada, ~129 GMAC/s contra ~451 GMAC/s do `MUL_MAT_ID` do
llama.cpp no mesmo M).

O kernel `vk_qwen_moe_grouped_iq4_nl.comp` lança um workgroup de 32 lanes por
(4 linhas, expert) — 327.680 WGs por camada com ~2,5 entradas/expert.  Duas
hipóteses anteriores falharam:

- **R16 full-K** (16 linhas, peso decodificado inteiro em LDS): bit-exato,
  3,3× mais lento (LDS 20 KB → ocupação).
- **staged** (hoist do staging por bloco, 4 linhas): bit-exato, 1,33× mais
  lento (a barreira não era o gargalo).

Nova hipótese: o custo é dominado pelo número de iterações
(entrada × bloco) com latência de load exposta.  **16 linhas/WG com staging
APENAS do bloco corrente** (16 × 18 B = 288 B de LDS) corta 4× o número de
WGs e 4× as iterações totais, e uma carga de ativação (`xd`/`xbits`) alimenta
quatro cadeias de dot independentes.

## 2. Mudança

Novo shader `vulkan/shaders/vk_qwen_moe_grouped_iq4_nl_rows16.comp`:

- grid `(out_dim/16, experts)`;
- 4 clusters de 8 lanes; cada cluster cobre 4 linhas (`cluster*4 + i`);
- staging por bloco para as 16 linhas (qs 16×16 B + d 16×2 B);
- no loop de entradas, uma decodificação de ativação por lane alimenta 4
  dot4 + 4 `subgroupClusteredAdd(packed, 8)` (um por linha);
- mesma expressão `acc += f16(wd) * f16(xd) * float(block_sum)` em ordem
  crescente de bloco, mesmos layouts `down_slots`/`partials`.

Wiring: `qwen_moe_iq4_small_pipeline` seleciona o kernel rows16 para o
caminho de *small experts* (o transient INT8-WMMA continua cobrindo
`m >= threshold`); default ligado, `DS4_QWEN_MOE_IQ4_R16B=0` faz rollback.

## 3. Medições (story ctx2048, chunk 128)

| estágio | antes | depois |
|---|---:|---:|
| `batch_moe_down_matmul` (IQ4) | 764,3 ms | **684,6 ms (1,12×)** |
| prefill (autoridade limpa) | 36,54 t/s (H4) | **37,38 t/s (+2,3%)** |
| decode steady | 15,36 t/s | 15,33 t/s |

Ganho absoluto: ~80 ms por chunk de 128 (~2,7% do GPU do chunk).

## 4. Hipóteses irmãs testadas e descartadas

- **IQ2 gate/up rows16** (`vk_qwen_moe_grouped_iq2_xs_rows16.comp`, opt-in
  `DS4_QWEN_MOE_IQ2_R16=1`): bit-exato, mas **sem ganho** (755,9 vs 748,1 ms).
  O decode IQ2 (grid/signs/escala por segmento) já expõe bastante ILP; o
  gargalo não é o número de WGs.  Fica como evidência; default off.
- **IQ4 R16 full-K** e **staged**: ver handoff anterior.

## 5. Correção

- Trajetória ctx128 byte-idêntica; matriz story/security × 128/512/2048/8192
  (`matrix-*-iq4r16b.log`) byte-idêntica ao baseline.
- Decode inalterado (o caminho M=1 não usa o kernel grouped de prefill).
- Zero fault de GPU.

## 6. Controles

| propósito | switch |
|---|---|
| voltar ao grouped de 4 linhas | `DS4_QWEN_MOE_IQ4_R16B=0` |
| IQ2 rows16 (experimental, sem ganho) | `DS4_QWEN_MOE_IQ2_R16=1` |
| transient INT8-WMMA dos large experts | `DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA[_THRESHOLD]` |

## 7. Artefatos

`docs/audits/artifacts/qwen-prefill-20260912/`:

- `ds4-iq4r16b-prof.{csv,log}` — perfil (down 684,6 ms).
- `ds4-iq4r16b-ctx2048.{csv,log}` — autoridade com flag (37,25 t/s).
- `ds4-iq4r16b-default-ctx2048.{csv,log}` — default promovido (37,38 t/s).
- `ds4-moe-r16-prof.{csv,log}` — IQ2 R16 + IQ4 R16B (IQ2 sem ganho).
- `smoke-moe-r16-ctx128.log`, `smoke-iq4r16b-ctx128.log` — trajetórias.
- `matrix-{story,security}-iq4r16b.log` — matriz byte-idêntica.

## 8. Próximo recomendado

O down agora está em ~685 ms e o gate/up IQ2 em ~748 ms (o maior estágio do
chunk).  As três hipóteses de geometria para o IQ2 falharam/não ganharam;
o caminho restante é o **batch maior** (chunk 512–1024, hoje limitado pelo
loop host da QSA e pelo fault P1 pós-2048) ou aceitar o custo.  Alvos menores
e baratos ainda abertos: router F32 (88 ms, geometria rows4 → token-tiled) e
HC (~247 ms).
