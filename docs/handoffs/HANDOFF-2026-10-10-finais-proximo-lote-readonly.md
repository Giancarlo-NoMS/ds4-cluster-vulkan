# Handoff — próximo lote dos quants finais, auditoria entregue

Data: 2026-10-10. Pedido vigente: auditar as oportunidades restantes de
Qwen Q8_0 + PLE e DeepSeek0731 Q4_K no cluster, elaborar documento para
implementação futura, **sem implementar código**. Pedido concluído.
As ordens antigas de executar as campanhas do primeiro lote são histórico;
não interpretar este handoff como ordem de implementar o próximo lote.

Entrega:
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md).
Artefatos:
[final-performance-next-20261010](../audits/artifacts/final-performance-next-20261010/).

## Decisões

Próximo lote: **R0 (baseline/profile vigente) → Q1 (MoE Qwen Q8×F32,
cargas/reuso T4 e híbrido T8 condicional) → D1 (GEMM F16 batched DS,
RR/TR preservando F32) → D2 (poda de compressed invisível no CM DS) →
Q2 (batch128 Qwen com fragmentação correta) → Q3 (caudas QSA)**.
D3 (Q4 INT8-WMMA), Q4 (dense CM Qwen) e D4 (Q8 CM com decode por tile)
são pesquisa condicional. Sem ganhos E2E demonstrados para esses candidatos.

Pontos novos com evidência:

- O CM DS percorre `ceil(n_comp/16)` nas duas passadas e mascara depois do
  QK. M17 inicial com NC512, só64 visíveis: **11,462 ms**; fixture NC64:
  **3,146 ms**. Tiled22,091/22,130 ms. Limitação do prefixo é hipótese
  forte; não houve implementação, memcmp entre processos ou A/B E2E.
- Os perfis corretos pós-front-end Qwen somam45 chunks M64/rank de3 runs
  OK (`runs4/fe3-on-1,2,4`). `ssm_out` e QSA output **incluem exchange**;
  L551,8/179,0 ms não são tempos puros de projeção. Não extrapolar metade
  desses waits como economia de kernel.
- Tail19 QSA custa294,5/286,1 ms L/W; ordered-batch/split exigem múltiplo
  de16. Teto limitado no PF979, relevante para prompts curtos/incrementais.
- M128 Qwen tem1.310.720 B de payload, além do header; fast gate cap1MiB.
  Aumentar somente FAST_MAX_ROWS não resolve e pode desabilitar splits.
- Rotas DS M512: ~78–80% dos assignments em experts≥16; T16 cheio só
  62,6–65,3%. Justifica híbrido CM/DP4, não tile16 indiscriminado.
- Qwen `.selected.u32` é snapshot do **último layer** de cada chunk, não
  de todos48. Não usar esse recorte como histograma global.

## Execução e integridade

Somente3 microbenches M17 existentes, sem modelos, build ou código novo,
por fila destacada. Estado `state-micro`: **3 DONE/0 FAIL**, rc0,
nonfinite0, postruns sem faults GPU, guard82GiB/5000MiB. PicoGTT≤197263360B,
MemAvailable mínimo≥89729MiB. M17 mede mediana5 submits host com wait;
braçoCM inclui conversão do compF32→F16.

Hash vigente L/W via SSH: `ds4=ba35171820dae879`.
Fontes: `ds4.c=aa4ecfd6d0998b80`, `ds4_vulkan.c=49a19bac9884dabd`,
`ds4_tp.c=72cc831a5a46dd07`, `ds4_gpu.h=9acb9db21450d700`.
**319 hashes de fontes/shaders/executáveis iguais antes/depois** nos
manifestos. Executável M17 identificado por hash completo no manifesto;
sem reconstrução. Nenhum clock, split, peso ou serviço foi alterado.

O resume de início registrou Xorg ausente. O harness final de modelos
exige Xorg; não foi alterado/contornado. Apenas microbenches necessários.
Fechamento: ambos drenados, sem modelo vivo; GTT196911104 B líder e
47775744 B worker; MemAvailable91909700 kB no líder. Binário remoto
reconfirmado `ba35171820dae879` depois dos microbenches.
Nenhum commit criado; WIP anterior permanece.

## Reprodução das análises

- `offline-analysis.json`: parse dos blocos `qwen GPU coarse profile`,
  selecionar n_tokens64 e19 separadamente; contar15+1 por rank/run,
  excluir FAIL e validar stdout8287c62a. Média das3 séries; `scope=top`
  para total, child separado. Fontes `qwen-gdn-fe-20261010/runs4/`.
- Rotas DS: ler `final-performance-20261007/routes-ds/*.i32`, seis IDs por
  token, rank=id//128; por layer/posição contar assignments por expert.
  `tiles(T)=sum ceil(count_e/T)`, `fill=assignments/(T*tiles)`; separar
  M512/M11/M1. Defaults pós-lote não foram executados para esses counts.
- Qwen:13 `final-perf-qw-router-r2-*.selected.u32` por rank;640 IDs por
  snapshot, sentinel256 remoto, ID<256 local. Mesma fórmula de tiles;
  somente o último layer, captured no run parcial de07/10.
- `queue-micro.queue` mantém cada comando completo. Retomada com
  `vk-queue --detach` pula labels DONE; não rerodar para validar links/docs.

Para implementação futura, o audit §5–§8 contém funções/shaders, contratos,
shapes, gates, limites de memória e critérios de fechamento por campanha.
