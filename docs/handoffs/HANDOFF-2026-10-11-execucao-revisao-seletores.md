# Handoff — execução da revisão de seletores — 2026-10-11

Leia primeiro o [audit de execução](../audits/AUDIT-2026-10-11-execucao-revisao-seletores.md), que executa [as recomendações readonly](../audits/AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md). Artefatos: `docs/audits/artifacts/implementation-20261011/`.

R01/R02/R03/R05 foram corrigidos; R04 foi fechado para os wrappers, offsets e execuções remotas das shapes implementadas, com gaps de skew/estado/cache/REPL e rotas DeepSeek ainda registrados. O executável local e `/root/ds4-cluster/ds4` têm SHA256 `ba2a444410f63f1e88cccf586d593708b7e0c85fcfc6d25e510c1e99e3bd1194`; versões anteriores continuam preservadas no worker. `compare-logits.py traj` exige comprimento esperado e valida estrutura/finitude; seus 8 testes CPU passaram. O guard desktop agora usa 78 GiB/10.000 MiB, pré-checagem de 24.000 MiB e TP margin 12 GiB. Não se deve tratar esses valores como limiar físico provado.

N1 groupz foi estendido por padrão a M96/144/192/240, com teto em M512 e M128 excluído. N2 KT64 está por padrão em M192/384/448. N3 RR4/TR12 foi estendido a M33/M65 na geometria compacta elegível e ambos os offsets de peso. Os wrappers passaram bit-exatos e tiveram ganhos consistentes nos três processos; logs só anunciam caminho depois do dispatch. N4 down-lazy M64 ficou sem alteração por causa da regressão em rotas mistas e falta de histograma real.

Foram concluídos 8/8 TP funcionais e 8/8 TP de throughput, Qwen Q8, 50/50, líder 8700G e worker 8500G temporário. As seis comparações de trajetória deram 32/32 tokens e drift zero. Throughput fim a fim não mudou de forma detectável: M33 −0,10%, M65 +0,00%; os ganhos medidos são do wrapper/kernel, não do modelo inteiro. Repetir no par 8700G/8700G antes da qualificação final e não ajustar split.

Estado pós-fila: DS4 encerrado, GTT 0,25 GiB, MemAvailable 88,8 GiB, Xorg vivo e command-submission counter 7, sem delta novo. Próximo passo útil após troca do worker: confirmar hashes/hardware e repetir a qualificação 50/50; coletar histograma real antes de reconsiderar down-lazy M64. Nenhum commit.
