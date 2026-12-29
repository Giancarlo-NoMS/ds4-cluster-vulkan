# Pesquisa original de shaders — 2026-10-11

Este README registra a fase inicial readonly. A execução posterior integrou e
promoveu os três seletores vencedores; os novos logs, fila e binário de teste
estão no fim deste documento. [Audit consolidado](../../AUDIT-2026-10-11-novos-shaders-proximas-otimizacoes-readonly.md).
Alvo das microbenchmarks: líder 8700G/780M; worker 8500G só entrou na fase
posterior de validação parcial, sem alterar seu executável ativo.

## Evidência

- results.csv/json: medianas por label/fixture/variante; captura marcada.
- samples.json: 11 tempos GPU e wall por variante/fixture.
- summary.csv/json: agregação entre processos, sem labels de captura.
- verification.json: 69 rc0, 1.504 paridades sem falhas, memória/faults.
- parity.json: comparações de todos os elementos, checkpoints inicial/final.
- isa-summary.json e isa-*/: estatísticas, NIR, ACO e assembly dos pipelines.
- hashes-before/after.json e hash-comparison.json: 1.259 arquivos iguais.
- git-before/after.txt e git-production-comparison.json: WIP preservado.
- environment.txt e resume-after.txt: hardware/versões/estado final.
- baseline-equality.json: baselines de bancada versus SPIR-V de produção.
- state-*/: logs, rc/done, snapshots, memória e postrun por label.

## Harnesses e geração

common.h usa query pool Vulkan e CLOCK_MONOTONIC; REP11/WARM3.
build.sh liga objetos Vulkan já existentes; nenhum make/rebuild de produção.
generate.py, followup.py e geometry.py escrevem somente shaders/ e spv/.
Todo SPIR-V novo é validado por spirv-val.

| Executável | Comparação |
|---|---|
| audit_tile | tile64, store direto, KT64/256/512 e nobarrier |
| audit_tile_groupz | mesmos braços mais grupo em grid.z |
| audit_qwen | pair→SwiGLU→down, cargas u16, fusão e grid exato |
| audit_qwen_v2 | controle de carga adiada mantendo Q8 byte, pair/down separados |
| audit_qwen_geometry | RROWS/PK ampliados e fusão de lazy |
| audit_kslice | RR/TR e controle u16 na janela K F32 |

Qwen usa referência GPU atual e rotas preparadas no host fora do timer.
Não inclui gather/tile-build/merge/rede. Grouped tile parte de x F16 pronto;
não inclui conversão ou out_b. K-slice mede um matvec, não grafo QSA.
Nenhuma paridade sintética substitui os gates de integração/E2E.

## Reproduzir com segurança

A partir da raiz do repositório, ler RESUME/AGENT e rodar pi-resume antes da
GPU. Confirmar ausência de outros runs/filas vivas e memória drenada.
Não iniciar executáveis GPU diretamente; usar fila destacada e guard.

Para recompilar apenas os harnesses de pesquisa:

~~~bash
bash docs/audits/artifacts/shader-next-readonly-20261011/build.sh \
  audit_tile audit_tile_groupz audit_qwen audit_qwen_v2 \
  audit_qwen_geometry audit_kslice
~~~

Para repetir o controle principal, preservar os estados históricos e usar
um estado novo; não executar outras filas em paralelo:

~~~bash
scripts/vk-queue.sh --detach \
  --state docs/audits/artifacts/shader-next-readonly-20261011/replay-followup \
  docs/audits/artifacts/shader-next-readonly-20261011/queue-followup.queue
~~~

As outras cinco filas seguem a mesma forma. O wrapper run.sh limita cada
processo a 120 s e bloqueia labels seguintes após novo fault de kernel.
O guard protege GTT/MemAvailable. Hardware-stop não existe nesta campanha;
se aparecer numa reprodução, investigar antes de retomá-la.

Para reconstruir somente os resumos dos estados originais:

~~~bash
python3 docs/audits/artifacts/shader-next-readonly-20261011/analyze.py
~~~

O analisador exclui runner.log e captura da performance; distingue harnesses
v1/v2/geometry/groupz, sem misturar distribuições, strides ou shapes.
Não recriar hashes-before: esse arquivo é o inventário anterior à campanha.

## Implementação e qualificação parcial posteriores

- Fila local final: [queue-wrapper-validation-final.queue](queue-wrapper-validation-final.queue), estado `state-wrapper-validation-final/`.
- A/B TP parcial 8700G/8500G: [queue-tp-partial-8700g-8500g-20261011.queue](queue-tp-partial-8700g-8500g-20261011.queue), resultados e logs em `tp-partial-8700g-8500g-20261011/` e estado em `state-tp-partial-8700g-8500g-20261011/`.
- O executável de teste no worker fica em `/root/ds4-cluster/audit-shader-next-20261011/ds4`; o executável ativo e o backup preexistentes permanecem intactos.
- Para reconstruir o binário que foi medido, use o build Vulkan incremental do repositório, não `build.sh` de harnesses. Todo teste de modelo segue `scripts/vk-queue.sh --detach` e `scripts/tp-final-run.sh` com guard e fault gate.

### A/B integrado final deste lote — 2026-10-11

- Fila: [queue-tp-e2e-partial-final-20261011.queue](queue-tp-e2e-partial-final-20261011.queue); estado `state-tp-e2e-partial-final-20261011/`; logs e dumps em `tp-e2e-partial-8700g-8500g-20261011/`.
- Retries de diagnóstico do controle DeepSeek OFF: [queue-deepseek-dump-off-retry-20261011.queue](queue-deepseek-dump-off-retry-20261011.queue), estado `state-deepseek-dump-off-retry-20261011/`, dados em `tp-e2e-retry-8700g-8500g-20261011/`.
- Alvo medido: líder 8700G/780M + worker temporário 8500G/740M, split 50/50, contexto 2048, Xorg vivo. Binário v14 SHA256 `722d271bd1df5b759799d5271d789291391fb4827149e42c94944bc07a4744f4`; só a cópia temporária `/root/ds4-cluster/audit-shader-next-20261011/ds4` foi usada no worker.
- Todos os 16 labels de performance (4+4 por braço e modelo) passaram. Qwen T4 lazy + RR4/TR12: mediana prefill 20,985→23,145 t/s (+10,29%). DeepSeek `output_a` groupz: 33,725→33,825 t/s (+0,30%); os quatro pares foram positivos. Logs em ambos os ranks confirmam a rota selecionada.
- Dumps Qwen: quatro arquivos com MD5 `bff595848489d263c42fe17a2636a55f`, 32/32 tokens e logits top-20 idênticos. Dumps DeepSeek: 32/32 tokens, top-8 inicial 8/8, sem não-finitos; ON2 é idêntico ao OFF limpo e ON3 tem drift máximo 0,046 no token selecionado / 0,076 no top-k, dentro do contrato atual.
- Resultado de faults: 25/26 labels originais passaram. O label restante, `deepseek-dump-off-4`, e sua única repetição falharam no gate `leader-cs-submission-memory`: dois erros amdgpu de submissão por tentativa no líder, zero no worker e zero ring reset. Pico guardado 80,562 GiB GTT; MemAvailable mínima 7.991/8.039 MiB. Os dumps produzidos coincidem com o controle OFF limpo. Nenhum label ON teve fault. Contador total do kernel terminou em 7, partindo de 3 antes deste lote. A falha está registrada, não contada como amostra limpa; o guard desktop 82/5000 não a impediu.
- A seção 10 do [audit consolidado](../../AUDIT-2026-10-11-novos-shaders-proximas-otimizacoes-readonly.md) contém o veredito e as limitações. Estes números continuam parciais: repetir no par 8700G/8700G e revisar o envelope de memória antes de nova campanha longa.
- [Resumo JSON dos labels e comparações](tp-e2e-summary.json).
