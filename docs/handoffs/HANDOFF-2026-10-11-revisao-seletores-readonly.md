# Handoff — revisão readonly dos seletores — 2026-10-11

[Audit novo](../audits/AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md), [artefatos](../audits/artifacts/shader-followup-readonly-20261011/README.md). Nenhuma alteração de código/build/objeto/binário, nenhum modelo rodado e nenhum commit. Worker só consultado por SSH root.

S01/S02/S03 presentes no fonte, defaults por shape, shaders/headers/SPIR-V alinhados aos binários atuais. Wrappers existentes reexecutados: Qwen 121/0, output_a 226/0 e K-slice rc0/bit-exato. Rechecagem independente dos oito dumps E2E anteriores: todos 32 passos e valores finitos, trajetória aceita. Taxas anteriores recalculadas: Qwen +10,293%, DeepSeek +0,297% no par assimétrico, sem nova qualificação homogênea.

Pendências reais: worker padrão ainda hash 304029cf…, novo binário apenas na cópia temporária 722d271b…; compare-logits traj aceita dump truncado e top-k não finito (duas fixtures CPU exit0); guard desktop 82/5000 não impediu as duas falhas baseline de submissão anteriores. Fonte implementado não equivale a ativação padrão em ambos os nós ou encerramento integral dos gates. Logs output_a compartilham o marcador tile64/groupz e podem ocultar mudança de caminho; ampliar observabilidade e cobertura scratch/REPL/caudas antes de uma próxima promoção.

136 labels de microbenchmark/verificação concluídos em três filas sequenciais, rc0. 1.226 medianas, 13.486 amostras, 2.452 relatórios de paridade sem diferenças/não-finitos/padding; GTT amostrada máxima 0,205 GiB, MemAvailable mínima 90.788 MiB e nenhum fault novo. Contador de submissão permaneceu 7. Produção permaneceu idêntica pelos 1.268 hashes.

Próximos alvos no 8700G: groupz M96/144/192/240 (-7,88/-12,70/-14,31/-3,88% GPU); KT64 específico M192/384/448 (-18,76/-3,58/-2,64% contra o caminho atual); K-slice RR4/TR12 M33 (-8,24% compacto janela0 e -7,25% stride cheio janela3072), M65 secundário. Down lazy M64 só ganha com rotas todas locais: +4,36% uniforme/+3,54% skew, mixed regride 0,25%. Fusão lazy reduz menos de 0,5% GPU, mas regride wall: sem prioridade.

Controles importantes: groupz M128 regride 6,49%; KT64 M256/M272/M320/M512 regrediu. Não usar seletor universal. K-slice ainda precisa comprovar a segunda janela compacta em M33/M65. Novos números são kernels/cadeias sintéticas; nenhum novo E2E foi executado.

Próxima execução: corrigir gates/admissão e alinhar executáveis, medir ocorrência real de shapes, qualificar wrappers e E2E ≥4+4 antes de promover automaticamente o que ganhar. Alvo final permanece 8700G/8700G, split 50; o 8500G não determina balanceamento. Ler RESUME e rodar pi-resume antes de qualquer nova GPU. Sessão terminou com filas encerradas e memória drenada.
