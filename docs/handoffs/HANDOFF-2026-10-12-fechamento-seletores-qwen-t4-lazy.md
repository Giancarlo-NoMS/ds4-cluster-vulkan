# Handoff — fechamento Qwen T4 down-lazy — 2026-10-12

Leia primeiro o [audit de fechamento](../audits/AUDIT-2026-10-12-fechamento-seletores-qwen-t4-lazy.md)
e os audits de [execução](../audits/AUDIT-2026-10-11-execucao-revisao-seletores.md)
e [revisão readonly](../audits/AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md).
Evidências e filas: `docs/audits/artifacts/selector-completion-20261011/`.

O down-lazy Qwen T4 está ativo por padrão na forma final de 10 slots a partir
de M64. O threshold foi sustentado por 30 comparações de rota real p10/p50/p90
nos dois ranks: redução GPU positiva em todos os casos, de 1,498% a 4,408%
conforme o M. O wrapper completo passou 166 checks sem falhas, incluindo
scratch M64→M83→M64. O A/B TP M64 e M65 passou sem divergência; o REPL de três
turnos deu stdout byte a byte idêntico nos braços.

O binário atual em ambos os nós tem SHA256
`2bcdeddecd90ed9dd3b91a385f7ae5a1d3ff95aa59549c7adcc8f410aedb87b4`. O
controle anterior `ba2a444410f63f1e88cccf586d593708b7e0c85fcfc6d25e510c1e99e3bd1194`
permanece preservado localmente e em `/root/ds4-cluster/ds4.pre-m64-lazy-20261011`.
O worker segue 8500G/740M; não ajustar o split 50/50 com essa assimetria.

`tests/test_vulkan_parity.c` agora mantém R2 ativo nos dois braços (hoisted
contra lazy) e testa crescimento e reuso de scratch. A execução filtrada foi
feita via fila/guard e terminou com 166/0. O E2E de throughput M64 deu +1,90%
no prefill e +0,15% na geração, portanto esta medição de geração é neutra e o
ganho medido permanece principalmente no wrapper de prefill.

Depois da troca do worker pelo 8700G:

1. Confirmar hardware, hash e drenagem nos dois ranks.
2. Repetir controle/candidato em M64 e M65 com `TP_PCT=50`, gates ligados,
   mesmos prompts, chunks e sementes; coletar trajetórias e throughput com
   pelo menos quatro amostras por braço.
3. Manter a promoção default se a trajetória continuar dentro do contrato e
   o resultado final não regredir. Não alterar o split com os números atuais.

Pós-fila nesta sessão: DS4 encerrado, GTT local 0,26 GiB, MemAvailable 88,9
GiB, Xorg vivo, contador local amdgpu 7 sem delta e worker drenado. A matriz
geral de rotas DeepSeek permanece aberta; não foi repetido run de alta memória
devido aos incidentes anteriores perto de 80,56 GiB GTT. Nenhum commit.
