# Revisão e próximos alvos — readonly — 2026-10-11

[Audit](../../AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md).
136 labels concluídos sem falhas; 2.452 relatórios de paridade e 13.486 amostras. Nenhum código de produção ou fonte de harness foi alterado; não houve make, novo build, run de modelo ou troca de binário remoto.

## Evidência

- results.csv/json: 1.226 medianas de variante/fixture com label e fase.
- samples.json: tempos GPU/wall por iteração; três warmups não entram nas amostras.
- summary.csv/json: agregação por fixture, redução contra o baseline automático por processo. Fase discovery usa protótipos antigos e não equivale a uma nova medida do binário de produção.
- comparisons.csv/json: comparações explícitas contra shaders de produção, faixas e amostras por processo. Este é o ranking dos próximos candidatos.
- parity.json e verification.json: diferenças bit a bit, não-finitos, padding, rc e faults.
- shader-equality.json: hashes de SPIR-V, normalização, igualdade com headers e presença nos executáveis atuais.
- implementation-review.json: nova análise independente dos logs/dumps E2E anteriores.
- gate-probes/: duas fixtures CPU mostram falsos positivos do compare-logits traj (comprimento e não-finitos).
- worker-readonly.txt: CPU e hashes consultados por SSH root, sem substituição de executável.
- hashes-before/after.json, hash-comparison.json, git-before/after.txt: preservação de 1.268 arquivos e WIP.
- environment.json e resume-*.txt: ambiente, drenagem e contador de falhas.

## Reprodução sem build

As três filas utilizam exclusivamente executáveis existentes de shader-next-readonly-20261011: audit_tile_groupz, audit_qwen_v2, audit_qwen_geometry, audit_kslice e os testes de produção já compilados.

queue-sweep.queue é a descoberta; queue-production-confirm.queue e queue-controls.queue usam o diretório mirror. Nesse espelho, o caminho relativo docs/audits/artifacts/shader-next-readonly-20261011/spv contém links para os SPIR-V originais, com seis substituições por links aos shaders atuais: pair/down hoist, pair/down lazy, tile64 e tile64 groups. O caminho vulkan/shaders/spv também é um link para produção. Nenhum arquivo original foi alterado. As substituições garantem que o baseline e os caminhos já promovidos sejam exatamente os SPIR-V atuais; KT64, fusion e outras propostas permanecem variantes de pesquisa.

Rodar primeiro scripts/pi-resume.sh; nenhuma outra fila/modelo pode estar vivo. Repetir com scripts/vk-queue.sh --detach, uma fila por vez e um diretório de estado novo. A campanha definiu VK_QUEUE_ALLOW_DESKTOP=1, GTT_LIMIT_GIB=4 e MEM_FLOOR_MIB=16000, e manteve o fault gate run.sh existente. Não iniciar os programas GPU diretamente nem reutilizar estados históricos para sobrescrever evidência. Os caches dos microbenchmarks estão isolados neste diretório; os três wrappers de produção puderam usar o cache padrão do backend.

## Limites

Tile parte de x F16 pronto e não inclui packing/out_b. Qwen mede pair→SwiGLU→down, não gather/scan/tile-build/merge/rede. K-slice fullx1 é stride6144/k_off3072, não a segunda janela compacta. Tabelas positivas usam três processos, REP11/WARM3. Nenhum desses tempos é novo E2E ou qualificação 8700G/8700G.
