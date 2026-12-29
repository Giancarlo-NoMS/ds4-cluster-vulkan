# Handoff — auditoria pós-lote, somente leitura — 2026-10-11

Pedido: conferir as implementações do audit10/10 e buscar novas otimizações,
sem alterar o código do ds4. Meta: par8700G/8700G; worker atual8500G é
temporário, sem rebalancear o split para ele.

Resultado e evidência:
[AUDIT-2026-10-11-pos-lote-implementacoes-proximas-otimizacoes-readonly.md](../audits/AUDIT-2026-10-11-pos-lote-implementacoes-proximas-otimizacoes-readonly.md),
[artefatos/README](../audits/artifacts/final-review-next-20261011/README.md).

**Conformidade parcial:** caminhos promovidos conferidos, paridades novas
sem FAIL, nenhum erro de saída encontrado nos caminhos testados. Hello
mudou offsets136/140 (`qwen_fast_frags`/`flags`), mantém144 B e versão13
nos binários anterior/atual: corrigir versionamento numa futura sessão.
Ainda faltam gates de fragmentação, caudas/estado/continuação/REPL e
qualificação4+4 para todas as campanhas; ver A01–A07 no novo audit.

Q3 histórico OFF é implícito na fila, hoje defaultON: reprodução precisa
de flag OFF e M físico explícitos. Não declarar toda a matriz de caudas
testada a partir apenas da elegibilidade do código.

**Oportunidades:** tile64 no output_a agrupado8 (site ainda convertido),
7,568→5,278 ms em M256 no8700G, memcmp0/não-finitos0/padding0, três
execuções. Grade T4 menor com limite matemático seguro: **−3,64% tempo
E64 e −2,45% E256** no corpo sintético, memcmp0; limites e gates no audit. Nenhuma
integração ou ganho E2E novo desses candidatos foi realizado.

D3 continua sem promoção. Nova bancada favorece WMMA1,12–1,24×, porém
tem `bad=2` contra oráculo e não compara toda a cadeia ao DP4 T4 atual;
conclusão antiga “sempre negativo” é excessiva. Q4 tem cruzamento favorável
em M128 para alguns shapes, mas segue barrado pelo contrato F32.

Controles atuais: Qwen20,71/6,89 t/s PF/gen; DS33,24/6,30; perfis tiveram
mesmo stdout do controle e resets0/0. DS kernels dos dois chunks principais:
líder8700G9,72 s, worker8500G28,55 s. Esperas do líder não são latência
pura RDMA. Repetir R0 após substituir o worker, mantendo split50.

Binário L+W `7aa75a3d41244c3f28c1ba731a0abbccee7170cd3664dc30926b217290d1c799`.
1.321 itens do inventário SHA256 preservados; código, shaders, scripts e
executáveis originais inalterados. Harnesses novos só na pasta de artefatos.
Nenhum commit. Consultar RESUME e status das filas antes de qualquer run.

Encerramento:46/46 labels DONE/rc0, zero skips; nenhum ds4 vivo nos dois
nós, GTT drenado, Xorg vivo. Snapshot final em `session-final.txt`.

**Execução complementar do audit:** suite TCP/hello `ALL OK`; planner de
fragmentos passou 16.416 combinações CPU; seletor QSA GPU batch vs token-wise
passou 34/34 casos (M1..128, posições0/37; diffs de IDs/counts/scores/futuro
iguais a0). Isso testa as APIs do seletor, não o grafo completo nem estado,
continuação ou REPL. As tentativas iniciais do harness Q3 tiveram erros de
setup/stride e foram corrigidas; somente `r4` é válida. Guard sem aumento
relevante de GTT/reset. Veja §9 do audit e `state-execute-q3-r4/`.

Snapshot final da sessão: líder sem ds4, GTT 0,21 GiB, Xorg vivo; worker via
`ssh root`, Ryzen 5 8500G sem ds4, GTT 63.569.920 B, MemAvailable ~89,9 GiB. O
binário `/root/ds4-cluster/ds4` confere com o líder (`7aa75a3d…`). A checagem
de hash pós-execução preservou os 1.320 arquivos não-GGUF; GGUF já estava
incluído na comparação completa anterior. Detalhes em
`session-execute-final.txt`, `worker-execute-final.txt` e
`hash-comparison-execution.json`.

Próxima implementação só em sessão que a autorize: correção ABI/gates,
R0 homogêneo e N1/N2 separadamente. Modelo somente via fila destacada,
admissão real, Xorg ctx≤2048 e drenagem dos dois nós.
