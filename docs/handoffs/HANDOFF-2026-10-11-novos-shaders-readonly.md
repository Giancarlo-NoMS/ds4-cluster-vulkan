# Handoff — novos espaços nos shaders — 2026-10-11

Pedido vigente concluído: nova investigação **readonly**, microbenchmarks
autorizados, sem implementar sugestões no DS4.

Leia o [audit](../audits/AUDIT-2026-10-11-novos-shaders-proximas-otimizacoes-readonly.md)
e o [README dos artefatos](../audits/artifacts/shader-next-readonly-20261011/README.md).

69 labels em seis filas destacadas, todos rc0; seis capturas ISA excluídas
da performance. 1.504 verificações de paridade sem diferenças/não finitos/
padding corrompido; nenhum evento de kernel novo. Xorg vivo; GTT máxima
amostrada 0,229 GiB; MemAvailable mínima 90.843 MiB. Filas encerradas.

Resultados do líder 8700G/780M, **sem extrapolação E2E**:

- Qwen T4: guardar referências Q8 e adiar cargas ao pacote reduz 7,12–10,53%
  da subcadeia M128; M83 reduz 5,03%, M65 reduz 2,44%. **M17 perde 3,22%**.
  Pair256→112 VGPRs, down112→64. Controle mantendo byte original ficou
  melhor que u16; priorizar pair, depois down/selector separados.
- Output_a groups8 em grid.z: M64 reduz15,07%, M256 3,44%, M512 5,86%;
  **M128 perde 4,43%**. NOBARRIER tem resultado próximo, mas o controle
  retira também barreira inicial que deve continuar em produção.
  Preservar conversão→primeiro grupo e último grupo→out_b.
- K-slice RR4/TR12: M17 reduz 7,08%, M83 reduz 2,23%, economizando somente
  ~0,022/~0,025 ms por matvec. Perde M64/M128; não mudar default global.
- Janela K maior em LDS, store direto como default, mais linhas Qwen e
  u16 no K-slice não sustentaram promoção. Fusão/grid exato secundários.
  F16 e atenção longa apenas revistos, sem ganho novo medido.

1.259 arquivos de produção com hashes iguais, inclusive fontes/SPIR-V/
objetos/executáveis; WIP git fora de docs inalterado. Binário ativo:
304029cf8aa2233dac024cf405482818c020023f54d925765a7d76087accd5b2, TP v14.
Novos shaders/harnesses/executáveis só nos artefatos. Nenhum make, deploy,
commit ou acesso ao worker nesta campanha.

Alvo permanece o futuro par 8700G/8700G, split 50. Worker 8500G provisório não
orienta balanceamento. A validação parcial integrada anterior continua
documentada no audit próprio; esta campanha não implementa o próximo lote.

Antes de eventual implementação: ler gates e limites do audit, caracterizar
caudas/rotas reais, incluir cadeias completas no timer, flags OFF explícitas,
paridade com pesos reais/CPU vigente e E2E 4+4 com fault gate local/remoto.
Não há fila desta campanha pendente para continuar automaticamente.
