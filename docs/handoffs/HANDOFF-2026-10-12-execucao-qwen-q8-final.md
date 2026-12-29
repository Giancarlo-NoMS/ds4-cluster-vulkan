# Handoff — execução Qwen Q8_0 final — 2026-10-12

Leia o [audit de execução](../audits/AUDIT-2026-10-12-execucao-qwen-q8-final.md)
e o [audit readonly base](../audits/AUDIT-2026-10-12-qwen-q8-final-shaders-readonly.md).

Q01–Q04 foram corrigidos. O merge Qwen mascara partials remotos pelo ID/
`n_owned` em T4/T8, fallback selecionado e decode Q8 M1. K-slice rejeita
buffers F32 curtos com faixa em bytes validada. O workspace Q8 cresce de modo
transacional e preserva tile-count. T8 + plano exato está default em
M64/M65/M128; os outros shapes seguem em T4.

Build e `spirv-val` passaram. No 8700G/780M, o wrapper Qwen passou 15.815/0,
incluindo rota vazia, partials remotos NaN, crescimento/shrink e canários.
T8/plano host marcou +15,48% a +16,31% contra T4/metadata GPU nos shapes
testados; M64 repetido após crescimento marcou +16,52%. A fixture é sintética
pequena; não representa throughput do GGUF. K-slice passou, inclusive a
rejeição do buffer curto, com exit 0.

Não houve run do modelo nem escrita no worker. Líder headless; harness de
TP final exige Xorg. Worker ainda é 8500G com binário anterior. Próxima
qualificação E2E deve manter split 50/50 e ocorrer após disponibilidade do
8700G no worker. O frontend router Q8 residente continua condicionado ao
perfil E2E e à igualdade de rotas/digests nos dois ranks. Nenhum commit.
