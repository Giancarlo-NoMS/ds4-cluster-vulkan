# Evidências da auditoria pós-lote de 2026-10-11

Resultado consolidado:
[audit](../../AUDIT-2026-10-11-pos-lote-implementacoes-proximas-otimizacoes-readonly.md).

O ds4, seus shaders, scripts, testes e executáveis existentes foram
preservados. Só esta pasta contém novos programas de bancada; nenhum
harness foi incorporado ao produto. Os objetos de `build/vulkan/obj/`
existentes foram reutilizados, sem `make`/rebuild de produção.

## Harnesses

- `audit_qwen_grid.c`: cópia do microbench Qwen, com `AUDIT_NEXP` e
  `AUDIT_GRID=full|bound|exact` no bench T4. A alteração compara o mesmo
  código/shader com grades distintas. Rowlist/tile descriptors preparados
  no host, fora do tempo; pair e down medidos separadamente, sem SwiGLU,
  gather e redução. M128, slots10, experts64 ou256, rotas uniformes
  todos-locais, pesos/ativações sintéticos. Não é replay de rotas EP reais.
- `audit_group_tile64.c`: cadeia de4 grupos, controle exploratório.
- `audit_group8_tile64.c`: cadeia de8 grupos4096→1024 no layout strided
  real do output_a. x F16 comum aos braços; referência inclui conversão
  de pesos. Uma iteração de warmup, mediana de7 por braço, três execuções
  externas. Memcmp de saída, não-finitos e padding; rc2 se qualquer falhar.
- `audit_tp_protocol.c`: cópia da suite verify-protocol, com teste adicional
  de hello fast-frags mismatch. Sem modelo/GPU/RDMA: enquadramento TCP e
  negociação com objetos atuais. Não testa data-path fragmentado RDMA.
- `audit_qwen_frag_geometry.c`: testa o planner público CPU de fragmentos,
  cap/anel, linhas e bytes em 16.416 combinações (linhas0..512). Não envia
  mensagens nem exercita o ring pela rede.
- `audit_q3_batch_selector.c`: compara as APIs GPU de seleção QSA em batch e
  token a token para M1/2/3/7/11/15/16/17/19/31/33/63/64/65/83/127/128, em
  posições0 e37. Confere IDs, contagens, scores causais e `-inf` futuro;
  não roda o grafo Qwen completo, cache, continuação ou REPL.

Os arquivos copiados mantêm comentários históricos do harness de origem;
esses comentários não descrevem todas as alterações locais desta pasta.

Comando de ligação usado, a partir da raiz (trocar apenas o nome do harness):

```sh
cc -O3 -ffast-math -fno-finite-math-only -march=native -D_GNU_SOURCE \
  -std=c99 -DDS4_VULKAN_BUILD -I. -Ivulkan \
  docs/audits/artifacts/final-review-next-20261011/audit_group8_tile64.c \
  build/vulkan/obj/ds4.o build/vulkan/obj/ds4_qwen4exp.o \
  build/vulkan/obj/ds4_qwen_pack.o build/vulkan/obj/ds4_distributed.o \
  build/vulkan/obj/ds4_tp.o build/vulkan/obj/ds4_ssd.o \
  build/vulkan/obj/ds4_layer_pack.o build/vulkan/obj/ds4_vulkan.o \
  build/vulkan/obj/vulkan/vk_setup.o build/vulkan/obj/vulkan/vk_mem.o \
  build/vulkan/obj/vulkan/vk_pipeline.o \
  build/vulkan/obj/vulkan/ds4_vk_stubs.o \
  -lm -pthread -lvulkan \
  -o docs/audits/artifacts/final-review-next-20261011/audit_group8_tile64
```

Não sobrescrever o executável evidência ao reproduzir com objetos de outra
versão: usar novo nome/diretório e registrar hashes. Os resultados desta
sessão usam o workspace e o binário `7aa75a3d41244c3f…`.

## Filas e análise

`queue-micro.queue` contém paridades e sweeps existentes; `queue-grid.queue`
contém a grade E64; `queue-grid256.queue`, E256; `queue-followup.queue`,
repetições D3/F16 e agrupado4; `queue-final.queue`, agrupado8 e quatro
runs de modelo. Cada uma tem `state-*` separado, `.rc/.log/.guard*` e
`queue.log`. Runs de modelo usam o harness existente `tp-final-run.sh`,
com admissão real, split50, chat/nothink, temp0/seed42, ctx2048.

Reproduzir **uma fila por vez**, numa nova pasta de estado, aguardando GTT
drenar em ambos os nós. Labels em estado concluído não são reexecutados:

```sh
scripts/vk-queue.sh --detach --state /tmp/audit-grid-repro-state \
  --log /tmp/audit-grid-repro-state/queue.log \
  docs/audits/artifacts/final-review-next-20261011/queue-grid.queue
```

Isso ainda executa os comandos/paths definidos na fila; para runs de modelo
é preciso copiar/adaptar também `ARTIFACT_DIR` e labels, preservando esta
evidência. Nunca rodar modelo diretamente em tool call, nem usar ctx>2048
com Xorg vivo. A configuração guard82 GiB/5000 MiB permaneceu ativa.

`python3 docs/audits/artifacts/final-review-next-20261011/analyze.py` recompõe
`analysis.json`; não executa benchmarks. Os tempos DS são agregados a partir
dos histogramas por kernel; worker, que não imprime progresso, é separado
pelos payloads de gates4/8 MiB dos chunks principais,180224 B da cauda e
gates row do decode. Tempos Qwen são coarse, com scopes top/child separados.
Gate `total_ms` inclui espera do peer, não equivale a tempo de rede.

## Preservação e checagens adicionais

`hashes-before.json` e `hashes-after.json`:1.321 itens inventariados, incluindo
o modelo `ds4flash.gguf`; `hash-comparison.json`: nenhuma diferença.
`git-before.txt`: WIP preexistente. A documentação nova é a mudança
intencional; os harnesses desta pasta não são fontes do ds4.

`shader-validation.json`: cinco shaders recompilados em `spv/` e validados,
iguais aos SPIR-V/headers de produção. `hello-*-layout-disassembly.txt`:
DWARF/disassembly do binário antigo/novo, sem executá-los como modelo.
`protocol-test.log`: suite CPU/TCP atual e mismatch adicional.

`session-after.txt` e `worker-after.txt` são o snapshot após os quatro
modelos; a rodada E256 posterior usa apenas a bancada do líder. O snapshot
de encerramento está em `session-final.txt`. Os hashes de produção não
dependem da conclusão de timing desses harnesses.

## Execução complementar de 2026-10-11

`protocol-test-execute.log` repetiu a suite TCP/hello com `ALL OK`;
`fragment-geometry.log` registrou16.416 combinações válidas. A fila
`queue-execute-q3-r4.queue` é a única execução válida do novo seletor:
34/34 casos passaram no líder 8700G, com todos os diffs em zero. As tentativas
anteriores em `state-execute-q3`, `state-execute-q3-r2` e `state-execute-q3-r3`
falharam por setup/expectativa incorretos do harness e foram corrigidas antes
do resultado r4; consulte os `.log` e `.guard.postrun` para a trilha completa.
Não houve aumento relevante de GTT ou reset.

`session-execute-final.txt` e `worker-execute-final.txt` registram o estado
final. No worker, o executável de referência é `/root/ds4-cluster/ds4` e
confere com o hash do líder; ele segue Ryzen5 8500G/Radeon740M, sem ds4 vivo.
O arquivo `/home/terminator/ds4` nessa máquina é uma cópia antiga, não usada
como referência. `hash-comparison-execution.json` revalidou os1.320 arquivos
não-GGUF sem mudanças; o GGUF já tinha sido comparado na verificação integral.
