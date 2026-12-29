# Handoff — Qwen Q8_0 final, auditoria readonly — 2026-10-12

Documento: [audit](../audits/AUDIT-2026-10-12-qwen-q8-final-shaders-readonly.md).
Reprodução e logs: [artefatos](../audits/artifacts/qwen-q8-final-readonly-20261012/README.md).

Código, shaders, objetos, testes e executáveis de produção intactos:
1.270 hashes iguais. Sem make, commit, nova inferência GGUF ou escrita no
worker. Binário local/worker permanece
`2bcdeddecd90ed9dd3b91a385f7ae5a1d3ff95aa59549c7adcc8f410aedb87b4`.

Suporte Q8_0 conferido no inventário real: seis shards, 811 tensores Q8_0,
389 F32 e 24 BF16. Router permanece F32. O host bridge Q8 usa a cadeia T4
também single-node; não é exclusiva de TP. ABI SPIR-V/header e alinhamento
do bloco Q8 de 34 bytes conferidos. Wrappers existentes: Qwen 166/0,
K-slice rc0. Bancada: 61 labels rc0, 1.022 paridades normais sem falha,
10.731 amostras. Pesos/ativações sintéticos com IDs de rotas reais.

Pendências encontradas, **não corrigidas nesta sessão readonly**:

- Q01: merge lê partial remoto NaN mesmo com peso zero, contaminando saída.
  Reprodução adversarial; merge mascarado isolado restaura paridade.
- Q02: guard K-slice compara bytes do tensor com contagem de elementos F32.
  Witness estático, sem dispatch com buffer insuficiente.
- Q03: crescimento do workspace T4 sobrescreve owner de `tile_count` sem
  retirar a alocação antiga. Não atribuir faults históricos a esse achado.
- Q04: comentários/observabilidade inconsistentes. Remover env R2 já
  deixava R2 ON; o relatório anterior não demonstra controle R2 OFF.

Próximo alvo: T8 lazy coordenado pair/down/tilebuilder, mediana wall
+9,70% M64, +14,55% M65 e +12,81% M128 nos dois ranks e três percentis.
Repetições p50 em três processos positivas; paridade exata. Grade T8 exata
acrescenta mediana +3,29%, mas a fixture conhece a contagem antecipadamente:
implementar mecanismo real e medir antes de promover. PK4 foi mais lento.
Refatoração proposta: plano de rotas Q8 e workspace com ownership explícito;
depois avaliar router residente em GPU com contrato de rotas preservado.

Produção continua T4 lazy default M≥64 na forma final. T8 é só protótipo.
Qualificar correções, wrapper real, trajetórias/REPL e E2E antes de promoção
automática por shape; não criar opt-in de produto para candidato aprovado.

Líder 8700G/780M, worker 8500G/740M temporário; split 50/50 preservado.
Campanha headless após reboot, kernel 7.2.7/Mesa 26.2.3, zero novos faults.
Pico GTT guard 0,915 GiB e MemAvailable mínima 86,73 GiB. Contador atual
zero pertence a este boot; os sete CS faults do boot anterior permanecem
históricos. Ler RESUME e executar pi-resume antes de nova fila.
