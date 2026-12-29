# Retomada — auditoria read-only concluída

Primeiro ler RESUME, executar `scripts/pi-resume.sh`, ler `docs/AGENT.md`
e [HANDOFF-2026-10-07-finais-performance-readonly.md](HANDOFF-2026-10-07-finais-performance-readonly.md).

A auditoria solicitada está entregue em
[AUDIT-2026-10-07-finais-performance-readonly.md](../audits/AUDIT-2026-10-07-finais-performance-readonly.md).
Não há inferências ou filas novas pendentes:25 labels,21 OK/4 FAIL.
O usuário autorizou **auditoria, nenhuma implementação nesta etapa**.
Não começar campanhas nem corrigir o guard Qwen por conta própria.

Se o usuário pedir discussão/revisão, usar os logs/derivados já coletados.
Se pedir uma campanha posteriormente, conservar split 50/50, usar 8700G/8000
como referência e marcar TEMP-HW-IMBALANCE do 8500G/7200. A proposta deve
continuar válida com dois 8700G. Seleção de campanha consta do audit§8;
percentuais E2E são sensibilidade estimada, não resultado de candidato.

Caveats obrigatórios: três divergências de digest Qwen sem causa provada;
TS Qwen async incompleto (usar coarse completo); short markers cobrem 14
avaliações/reader 15 e não o contexto longo; gen 16 tem 15 avaliações de decode;
Q4 batch já T4/DP4/word-load/rowlists, ambos shaders NR8. Há alvo concreto
de fatorar escala inteira após 8 DP4/grupo (mul_lo516/260, sem overflow int32),
mas nenhum shader novo foi escrito.

Nunca retomar baterias antigas por estarem PENDING em pi-resume.
Runs futuros: somente fila destacada, admissão real, um por vez e drenagem
dos dois ranks;ctx≤2048 com Xorg;82GiB/5000MiB. WIP anterior não foi limpo
ou commitado. Hashes do binário L+W e fontes monitoradas permanecem iguais.
