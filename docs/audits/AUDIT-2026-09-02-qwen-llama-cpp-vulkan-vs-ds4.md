# Qwen3.8-Flash-Next: perfil Vulkan do llama.cpp e comparação com DS4

Data da captura: 2026-09-02  
Host: Ryzen 7 8700G, Radeon 780M (RADV Phoenix), memória compartilhada DDR5-8000  
llama.cpp: `159b741427337a2e9a58b08121001545d66b5825` (`b10774-159b74142`)  
Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf` (Q2_K Medium, 176,94 B parâmetros, 73,44 GiB)  
Build: Release, `GGML_VULKAN=ON`, `/usr/bin/glslc` 2026.2, Mesa 26.1.3.

O caminho `/home/llama.cpp` informado na solicitação não existe neste host. O
checkout usado foi `/home/terminator/llama.cpp`; o diretório estava limpo e não
houve commit, push ou alteração do código C++.

## Resumo executivo

O `llama.cpp` reproduziu a geração observada pelo usuário e mostrou onde a
vantagem sobre o DS4 está:

| cenário | llama.cpp | DS4 atual | relação |
|---|---:|---:|---:|
| prompt ENSO conversacional | 33,6 t/s | 10,71 t/s | 3,14x |
| geração do prompt ENSO | 16,3 t/s | 10,16 t/s | 1,60x |
| pp128 sintético (`llama-bench`) | 95,0 t/s (melhor batch) | 11,95 t/s em N128 | 7,95x |

O pp128 sintético não substitui o prompt real: o template de chat e o modo de
thinking mudam o número de tokens e o grafo. A comparação operacional justa é
o primeiro par da tabela, com o mesmo GGUF, contexto 32768, seed 42 e
temperatura 0.

Conclusão: o DS4 não está perdendo apenas por uma flag. A diferença de decode
é estrutural. O logger do llama.cpp mede cerca de 60 ms por token e mantém o
GDN em 2,5 ms; o perfil equivalente do DS4 mede 96,75 ms por token, com
MoE em 38,00 ms e GDN em 30,85 ms. O maior retorno esperado é fundir
movimentação/roteamento e reescrever os shaders GDN/MoE; ajustar `batch` ou
ligar mais opt-ins isolados não deve levar 10,16 para 20--25 t/s.

## Como o llama.cpp foi instrumentado

Não foi necessário adicionar um profiler novo. O backend Vulkan já possui:

* `GGML_VK_PERF_LOGGER=1`: timestamps GPU por operação, com contagem, tempo
  médio/total e GFLOP/s quando aplicável;
* `GGML_VK_PERF_LOGGER_FREQUENCY=1`: imprime cada grafo medido;
* `GGML_VK_PERF_LOGGER_CONCURRENT=1`: agrega operações concorrentes numa janela;
* `llama-bench`: pp/tg, profundidade, tipo de KV, Flash-Attention e matriz
  `batch/ubatch`.

O harness reproduzível está em
[`tools/qwen-vulkan-bench.sh`](/home/terminator/llama.cpp/tools/qwen-vulkan-bench.sh). Ele usa `-st`
para sair após uma resposta; sem isso, o modo conversacional pode continuar
imprimindo o prompt interativo e gerar logs enormes.

Exemplo:

```bash
bash tools/qwen-vulkan-bench.sh \
  /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  /tmp/qwen-vulkan-llama-bench
```

## Captura do prompt ENSO

Comando usado:

```bash
env LD_LIBRARY_PATH=/home/terminator/llama.cpp/build/bin \
  /home/terminator/llama.cpp/build/bin/llama-cli \
  -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
  -c 32768 -ngl 999 \
  -p 'explique resumidamente o que é o sistema enso, el nino, la nina e neutralidade' \
  -n 128 --temp 0 --seed 42 --no-display-prompt -st
```

Resultado impresso pelo próprio binário:

```text
[ Prompt: 33.6 t/s | Generation: 16.3 t/s ]
```

O perfil curto (`-n 4`, mesma entrada, `GGML_VK_PERF_LOGGER=1`) produziu três
grafos de prompt e três grafos de decode estáveis. Nos três últimos grafos de
decode, a média foi 60,5 ms/token (16,5 t/s no timestamp GPU), coerente com o
tempo fim-a-fim de 16,3 t/s.

### Operações dominantes no decode

Valores abaixo são a média dos três grafos de decode do logger; o total é
aproximadamente 60,5 ms/token.

| operação/forma | tempo por token |
|---|---:|
| `MUL_MAT_VEC q5_K m=10240 k=2560` | 5,64 ms |
| `MUL_MAT_ID_VEC iq2_xs` (MoE) | 5,44 ms |
| `MUL_MAT_ID_MUL ... iq4_nl` (MoE) | 4,97 ms |
| `MUL_MAT_VEC q6_K m=2560 k=6144` | 4,41 ms |
| `MUL_MAT_VEC q8_0` (duas formas principais) | 6,67 ms |
| `MUL_MAT_VEC q4_K m=248320` | 3,00 ms |
| `GET_ROWS` | 2,84 ms |
| `GATED_DELTA_NET` | 2,50 ms |
| `CPY` | 2,33 ms |
| `MUL` + `SCALE` + `SIGMOID` | 2,17 ms |
| `FLASH_ATTN_EXT` | 0,16 ms |

O logger mostra dois fatos importantes. Primeiro, a atenção não é o gargalo
no decode deste modelo/hardware. Segundo, `GET_ROWS`/`CPY` somam quase 5,2 ms
e acompanham o roteamento MoE; remover essa ida e volta é mais promissor que
um novo seletor de tile.

## Microbenchmarks

### Prefill sintético

`llama-bench -p 32,64,128,256 -n 0 -b 512 -ub 512 -r 2 --no-warmup`:

| prompt | t/s |
|---:|---:|
| 32 | 54,26 +/- 0,41 |
| 64 | 67,69 +/- 1,06 |
| 128 | 86,71 +/- 8,80 |
| 256 | 112,58 +/- 3,59 |

Na matriz `pp128`, o melhor ponto medido foi `batch=512, ubatch=512`: 95,04
`+/-` 0,99 t/s. Variar `batch/ubatch` entre 128 e 512 muda poucos por cento;
não há um valor mágico que explique a diferença para o DS4.

### Decode sintético

`llama-bench -p 1 -n 32 -b {128,256,512} -ub {128,256,512} -r 2`:

| faixa | resultado |
|---|---:|
| todos os 9 pares batch/ubatch | 15,96--16,25 t/s |

O melhor ponto foi `batch=256, ubatch=512`: 16,25 `+/-` 0,08 t/s. A dispersão
é menor que 2%; o decode é dominado pelos kernels de uma sequência, não por
esses parâmetros.

### Profundidade de contexto, KV f16, `-fa on`

Protocolo: `-p 512 -n 32 -d 0,8192,16384,24576 -b 512 -ub 512 -r 1`.

| profundidade | pp512 | tg32 |
|---:|---:|---:|
| 0 | 128,00 | 16,16 |
| 8192 | 111,09 | 14,73 |
| 16384 | 86,85 | 13,46 |
| 24576 | 72,47 | 12,58 |

Essa curva é a referência para qualquer mudança de KV/atenção: uma melhoria
real deve reduzir a inclinação com a profundidade, não apenas o ponto d0.

### Flash-Attention e KV q8 em d16384

| configuração | pp512 | tg32 |
|---|---:|---:|
| f16, `-fa on` | 87,74 | 13,52 |
| f16, `-fa off` | 101,38 | 6,75 |
| q8_0 KV, `-fa on` | 103,99 | 13,43 |

No 8700G, o FA atual é essencial para decode, mas o caminho de prefill está
15,5% atrás do fallback nesse ponto. Q8 KV acelera o prefill em 18,5%, mas
não mudou o decode de forma mensurável nesta captura, porque MoE/GDN e
movimentação dominam. Isso deve virar um A/B automático por profundidade, não
uma flag manual para o usuário.

## O que o DS4 precisa copiar ou refatorar

### Prioridade 0: medir e promover por padrão

1. Usar um protocolo comum: mesmo prompt tokenizado, `temp=0`, seed 42,
   contexto 32768, pelo menos três repetições depois de uma execução de
   aquecimento. Registrar t/s fim-a-fim e ms GPU separadamente.
2. Fazer o DS4 imprimir contagem de dispatches, barreiras, bytes lidos e
   tempo por estágio em toda execução. O valor atual, 2254 dispatches/1882
   barreiras por token, torna o custo de coordenação visível, mas não há
   comparação direta com o grafo do llama.cpp.
3. Transformar gates de desempenho em seleção baseada em hardware/shape:
   testar, validar saída e promover o vencedor. Deixar uma variável apenas
   como escape de diagnóstico, com motivo e data de expiração.

### Prioridade 1: eliminar o caminho de dados do MoE

O `llama.cpp` mantém `MUL_MAT_ID` agrupado e expõe row-list prepass; o fork
Strix relata +8--11% de prefill em MoE ao construir prefix-sums/offsets/scatter
uma vez, em vez de escanear IDs em cada workgroup. No DS4, implementar:

* router -> contagem por expert -> prefix sum -> row-list compactada;
* uma única lista de tokens por expert usada por gate/up/down;
* acumulação ponderada diretamente no destino, sem `GET_ROWS` e `CPY` por
  expert;
* fallback somente para shapes não suportados, com contador explícito.

Isso é uma refatoração de executor + shader, não outro opt-in de tile.

### Prioridade 2: GDN como kernel persistente por camada

A diferença de 30,85 ms (DS4) para 2,50 ms (llama.cpp) exige uma auditoria de
layout, não microajuste. O alvo é manter estado, Q/K/V, convolução e
coeficientes em buffers residentes e fundir:

* projeções QKV/z e conversão de coeficientes quando a forma permitir;
* conv causal + separação Q/K/V;
* normalização/redução e recorrência em um pipeline com LDS reutilizada;
* escrita de `ssm_out` já no layout consumido pelo próximo matmul.

Evitar um shader monolítico sem medir: separar em dois ou três kernels pode
ser melhor se permitir mais ocupação e menos registradores. O teste de
aceitação é o mesmo checksum F32 por camada e equivalência autoregressiva,
seguido de ms/token; não basta o shader compilar.

### Prioridade 3: Flash-Attention/KV para prefill

O fork de referência documenta três mudanças aplicáveis como hipóteses
testáveis no DS4:

* desquantizar K/V uma vez para scratch transposto e reutilizá-lo em todas as
  passagens do FA;
* contiguizar KV f16 estriado antes do FA;
* no coopmat1, retirar o carregamento de P de dentro do loop de tile, relayout
  de `Psh` para carga vetorizada e escolher subgroup 32 somente quando a
  propriedade do dispositivo suportar.

No nosso host o Vulkan reporta subgroup/warp 64; portanto, o `wave32` do fork
  Strix não pode ser copiado cegamente. O ganho deve ser medido em shader
  separado para gfx1103, mantendo wave64 como fallback.

### Prioridade 4: retile e LDS dos matmuls quantizados

Os matmuls que dominam o logger (`q5_K`, `q6_K`, `q8_0`, `iq2_xs`) devem ter
uma matriz de formas fixa: `M=1`, `M=4`, `M=32/128` e MoE `M=640,N=10,K=2560`.
Para cada forma medir:

* wave32 e wave64 quando ambos forem legais;
* padding LDS 0/1/2/4 para evitar conflito de bancos;
* tile e vetor de carregamento de escala separados do acumulador;
* número de registradores e ocupação reportados pelo compilador;
* bytes lidos por FLOP e tempo, não só GFLOP/s.

O fork Strix encontrou ganhos de dois dígitos em alguns matmuls quantizados
com retile wave32 e padding LDS, mas também documentou knobs negativos. Isso
reforça que esses parâmetros devem ser escolhidos por shape e hardware, não
expostos como cinco variáveis globais.

### Prioridade 5: reduzir dispatch/barreira sem quebrar hazards

O DS4 já removeu algumas barreiras de destinos disjuntos, mas o perfil ainda
tem uma ordem de grandeza mais coordenação por token. Construir um command
graph por bloco que agrupe elementwise independentes e use uma barreira apenas
antes do consumidor real. O contrato deve registrar para cada buffer:

* produtor que escreve;
* leitores concorrentes;
* se o scratch é reutilizado ou somente leitura;
* ponto exato de sincronização.

Qualquer redução deve ser acompanhada de saída idêntica, teste de estado GDN e
smoke sem `DEVICE_LOST`; desempenho isolado sem isso é rejeitado.

## Referência externa usada

O fork [Nathanw1014/strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp)
foi consultado apenas como fonte de hipóteses e metodologia. O seu pacote de
evidências descreve `FA dequant-once`, contiguidade de KV f16, P-hoist,
row-lists de `MUL_MAT_ID`, retile wave32 e padding LDS, incluindo ganhos e
regressões por forma; os números não são transferidos diretamente para a
Radeon 780M. Consulte também o
[benchmark protocol](https://github.com/Nathanw1014/strix-halo-llamacpp/blob/master/benchmarks/BENCHMARKS.md)
para a distinção entre pp512/tg32 e profundidade.

## Arquivos de captura

Os resultados brutos desta sessão ficaram em `/tmp`:

* `llama-qwen-enso-clean-20260902.log`;
* `llama-qwen-enso-vkprof-20260902.log`;
* `llama-qwen-bench-prefill-20260902.md`;
* `llama-qwen-bench-prefill-bub-20260902.md`;
* `llama-qwen-bench-decode-bub-20260902.md`;
* `llama-qwen-bench-depth-f16-20260902.md`;
* `llama-qwen-bench-fa-ab-20260902.md`;
* `llama-qwen-bench-q8kv-20260902.md`.

Eles podem ser recriados pelo harness; não são adicionados ao Git por serem
logs grandes e dependentes da máquina.

