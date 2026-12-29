> Checkpoint: este handoff descreve a conclusão local antes da campanha distribuída. A validação 8700G/8500G que veio depois está em [handoff mais recente](HANDOFF-2026-10-11-validacao-parcial-8700g-8500g.md) e [audit](../audits/AUDIT-2026-10-11-validacao-parcial-8700g-8500g.md).

# Handoff — implementação após audit — 2026-10-11

Leia primeiro [RESUME.md](RESUME.md). Resultado detalhado e links de evidência:
[AUDIT-2026-10-11-implementacao-pos-auditoria.md](../audits/AUDIT-2026-10-11-implementacao-pos-auditoria.md).

## Fechado nesta execução

- TP hello passou para versão14; peer v13 de 144 B é rejeitado antes do gate.
- Planner/validador de fragmentos Qwen é compartilhado entre produção e testes; matriz de limites, headers inválidos, comprimentos, fallback e ring wrap passou.
- Tile64 direto foi integrado como default no `output_a` Q8 agrupado; `DS4_VK_Q8_OUTA_TILE64=0` restaura conversão+CM. M256, 8 grupos: memcmp zero, 86/0 checks; integrado 6,603 vs 8,535 ms (1,292×, relógio monotônico).
- Bound matemático de `grid.y` foi integrado aos dispatches pair/down T4 Qwen, sem alterar tile-count; 296.003 distribuições exaustivas e paridade de produção Q8-T4 31/0.
- Benchmarks Qwen/D4 passaram a propagar mismatch e não-finito como falha. Corrigido push-constant local `sp[96]` que era escrito/dispatchado como 104 B.
- Documentação viva e comentário D4 alinhados. Fila QSA explícita 4+4 e fila REPL separada preparadas para 8700G/8700G.
- O logger de skew MoE agora imprime `valid_rows` com formato uint64 correto, removendo um warning de formato da reconstrução.

## Estado e continuação

`make vulkan-incremental` e `make test-tp-verify-protocol test-qwen-t4-grid-bound` passaram. Filas GPU isoladas passaram sob `vk-test-guard`; uma suíte GPU completa não foi repetida porque a tentativa anterior sofreu device-lost.

Worker ainda 8500G e não foi atualizado para o binário v14. Nenhum E2E TP novo foi executado. Depois da troca por 8700G, reconstruir/sincronizar os dois binários v14, confirmar hashes e drenagem e só então executar as filas em `docs/audits/artifacts/qwen-qsa-tail-8700g-20261011/` pela fila destacada. A integração RDMA malformada real e o grafo/cache/GDN/continuação/REPL QSA completos continuam pendentes.

SHA256 do executável Vulkan local: `bc3ef1503806400dfcac2fec423ee69f5be2fa0f9a86a97de8990493f20eb011`.

`make ds4` sem flags Vulkan falha neste checkout WIP no ramo não-Vulkan de `ds4.c`; para este backend, use `make vulkan-incremental`. Nada foi commitado.
