# Desempenho parcial Qwen Q8_0 — 8700G/8500G — 2026-10-12

**Veredito:** a implementação atual funcionou no par assimétrico e preservou
a trajetória, mas não ganhou throughput neste ensaio. A mediana do prefill caiu
3,08%; geração ficou praticamente neutra. São números parciais do par atual,
não uma qualificação do par-alvo 8700G/8700G.

## Configuração e braços

- Líder: Ryzen 7 8700G/Radeon 780M. Worker: Ryzen 5 8500G/Radeon 740M.
- TP/EP 50/50, Qwen3.8-Flash-Next Q8_0, contexto 1024, 32 tokens gerados,
  prompt `prompt-m33-target.txt` (353 tokens processados), chunk de prefill 64,
  chat template (`RAW=0`, `--nothink`), temperatura 0 e seed 42.
- Controle: executável anterior `2bcdedde…`, T4 lazy no M64.
- Candidato: build atual `9313b96d…`, T8 lazy + plano host-exact por shape.
  Cada braço usou o mesmo SHA256 nos dois ranks. O candidato foi copiado para
  um caminho temporário do worker durante as medições; o executável ativo não
  foi substituído e permaneceu `2bcdedde…`.
- `make -j4 vulkan-incremental` passou. Esta tarefa não alterou código-fonte.

## Correção e caminho executado

Uma execução de 32 tokens por braço com `--dump-logprobs` terminou com verdict
`OK` nos dois nós. O MD5 dos dois arquivos de logprobs foi idêntico:
`7df3e2677b764f68f37669978e33a726`.

Os logs do candidato confirmam T8 pair/down lazy-u8 e `route=host-exact` para
M64 nos dois ranks; o restante M33 usou T4. O controle usou T4 lazy-u8 em M64.
Os seis runs medidos também terminaram `OK`; todos tiveram delta zero de ring
reset e de falha de command submission nos dois hosts.

## Throughput

Três medições por braço, alternadas em três pares. Ganho calculado como
`mediana(candidato) / mediana(controle) - 1`.

| Métrica | Controle T4 | Build atual | Variação |
|---|---:|---:|---:|
| Prefill | 20,47 t/s | 19,84 t/s | **−3,08%** |
| Geração | 6,71 t/s | 6,68 t/s | **−0,45%** |

Prefill por run: controle 20,48 / 20,43 / 20,47 t/s; atual 19,79 / 19,86 /
19,84 t/s. Os três pares foram negativos (−3,37%, −2,79%, −3,08%). Geração
variou entre −1,19% e +0,45% por par, sem sinal útil de mudança.

O resultado líquido no hardware disponível é, portanto, **sem ganho**: o
prefill ficou aproximadamente 3% mais lento e o decode não mudou de forma
mensurável. O wrapper sintético local anterior no 8700G havia mostrado +15–16%
para T8/plano exato, mas isso não prediz a execução distribuída completa. Este
A/B compara o pacote de implementação atual ao binário anterior; não separa o
custo do T8 do custo do plano exato ou das correções de contrato.

## Conclusão e próximo gate

O teste confirma que a implementação roda funcionalmente com o 8500G e dá uma
medida real do par assimétrico. Ele **não comprova ganho de performance** nessa
configuração. O candidato não foi promovido no worker: o binário ativo foi
preservado. Como o alvo é 8700G/8700G, não retunei a geometria com base no nó
temporário menor. Repetir o mesmo A/B, com split 50/50 e contexto/chunk iguais,
quando o segundo 8700G estiver disponível. Se o E2E continuar sem ganho no par
homogêneo, medir T4+plano exato contra T8+plano exato para localizar a causa e
reavaliar o seletor.

Logs, filas, binários e comandos reproduzíveis:
[artefatos do ensaio](artifacts/qwen-q8-current-8700g-8500g-20261012/README.md).
