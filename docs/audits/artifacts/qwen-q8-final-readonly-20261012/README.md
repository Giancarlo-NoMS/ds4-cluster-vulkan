# Bancada Qwen Q8_0 readonly — 2026-10-12

Conclusões: [audit](../../AUDIT-2026-10-12-qwen-q8-final-shaders-readonly.md).
Produção preservada: `preservation.json`, 1.270 arquivos sem alteração.

## Reprodução

Executar da raiz do repositório. `build.sh` compila somente os executáveis
deste diretório, vinculando objetos de produção já existentes; não executar
`make` para reproduzir esta fotografia. As fontes em `spv/` são protótipos
isolados, compilados com `glslangValidator -V --target-env vulkan1.3 -Os`
e validados com `spirv-val --target-env vulkan1.3`.

```sh
bash docs/audits/artifacts/qwen-q8-final-readonly-20261012/build.sh qwen_full_chain qwen_full_chain_v2 qwen_full_chain_v3
scripts/vk-queue.sh --help
python3 docs/audits/artifacts/qwen-q8-final-readonly-20261012/summarize.py
```

Antes de rodar GPU: `scripts/pi-resume.sh`, guard de memória e ausência de
outro run. Usar exclusivamente fila destacada com `--detach`; os manifests
`sweep.queue`, `v2.queue`, `repeat.queue` preservam os comandos e caches.
Usar um novo diretório de estado para uma repetição, sem sobrescrever logs.
Esta campanha foi headless no líder 8700G; o worker 8500G foi apenas lido.

## Versões e contratos

- `qwen_full_chain.c`: sete variantes, metadados GPU/CPU, grade limitada/exata
  e controles PK4. O preparo CPU inclui packing e upload dos IDs em RAM host.
- `qwen_full_chain_v2.c`: acrescenta T8 e merge que ignora pesos zero; suporta
  controle com todos os 512 experts locais, além dos dois ranks TP.
- `qwen_full_chain_v3.c`: acrescenta grade T8 exata conhecida pela fixture.
  Esta contagem não representa ainda um mecanismo dinâmico integrado.
- `common.h`: 21 amostras, três warmups, timestamps e helpers Vulkan.
  Rotação da ordem dos candidatos; cinco tensores completos comparados
  bit a bit, não-finitos e canários verificados.

Rotas reais capturadas anteriormente estão em
`../selector-completion-20261011/routes-*.txt`. Pesos Q8_0, ativações F32 e
pesos de mistura são sintéticos: não são runs de inferência do GGUF.
A comparação usa a sequência gather → tilebuild → pair → SwiGLU → down →
merge. Probes individuais por estágio são cache-hot e não um perfil E2E.

O smoke inicial leu IDs de memória mapeada GPU no preparo CPU. Seu tempo
foi descartado; a bancada aceita usa `selected_host` em RAM normal.
O probe remoto NaN é deliberadamente adversarial: reproduz contaminação no
merge de produção e confirma saída finita/exata no protótipo mascarado.
Não confundir esse achado com falha na paridade normal dos candidatos.

## Evidência

`state-sweep/`, `state-v2/`, `state-repeat/`: 22 + 19 + 20 labels rc0,
59 microbenchmarks e dois wrappers existentes. `state-smoke/` é diagnóstico.
Os wrappers filtrados Qwen passaram 166/0; K-slice passou os controles.
`measurements.json`, `comparisons.csv`, `summary.json` agregam 1.022
comparações normais sem falha e 10.731 amostras da cadeia completa.

Speedup percentual = `100 * (tempo_referencia / tempo_candidato - 1)`.
Não é redução percentual de tempo. Sem intervalos de confiança: os
intervalos publicados são os mínimos/máximos observados entre fixtures.

`gguf-inventory.json` e `model-shards.json` registram os seis shards e os
tipos reais; `spirv-headers.json` verifica os oito headers/SPIR-V em uso;
`pair-lazy.spvasm` confirma stride 34/alinhamentos do bloco Q8_0.
`contract-witness.json` documenta limites K-slice sem dispatch inseguro.
`tile-occupancy.json` contém as contagens T4/T8 por rank.
`environment.json`, guards e hashes registram hardware, memória, driver
e preservação da produção. Nenhum protótipo foi promovido.
