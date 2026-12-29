# Qwen Q8_0 — A/B parcial 8700G/8500G — 2026-10-12

O ensaio compara o executável ativo anterior T4 com a implementação atual
T8/plano exato no par disponível, mantendo 50/50. O resultado e os limites
estão no [audit](../../AUDIT-2026-10-12-desempenho-parcial-qwen-8700g-8500g.md).

## Conteúdo

- `ds4-control-2bcd.bin`: snapshot do controle, SHA256
  `2bcdeddecd90ed9dd3b91a385f7ae5a1d3ff95aa59549c7adcc8f410aedb87b4`.
- `ds4-current-9313.bin`: snapshot da build candidata, SHA256
  `9313b96d0a2722a5208cd5d5315fa1908ef00a137e338f832d24590ea9770f63`.
- `build.log`: build `make -j4 vulkan-incremental`.
- `queue-current-parity.queue` e `queue-current-perf.queue`: comandos da
  validação de logprobs e dos seis runs de throughput.
- `state-current-parity/`, `state-current-perf/`: logs da fila, guards e
  snapshots de memória.
- `runs/`: logs completos dos oito runs e respectivos `status.txt`.

## Repetição

O worker voltou ao estado anterior ao fim do ensaio; `/root/ds4-cluster/ds4`
continua no SHA `2bcdedde…`. Para recriar os caminhos temporários esperados
pelas filas, a partir da raiz do repositório:

```sh
ssh root@10.10.10.2 'mkdir -p /root/ds4-cluster/bench-qwen-q8-final-20261012'
scp -q docs/audits/artifacts/qwen-q8-current-8700g-8500g-20261012/ds4-control-2bcd.bin root@10.10.10.2:/root/ds4-cluster/bench-qwen-q8-final-20261012/ds4-control-2bcd.bin
scp -q docs/audits/artifacts/qwen-q8-current-8700g-8500g-20261012/ds4-current-9313.bin root@10.10.10.2:/root/ds4-cluster/bench-qwen-q8-final-20261012/ds4-current-9313.bin
ssh root@10.10.10.2 'chmod 755 /root/ds4-cluster/bench-qwen-q8-final-20261012/ds4-control-2bcd.bin /root/ds4-cluster/bench-qwen-q8-final-20261012/ds4-current-9313.bin'
scripts/vk-queue.sh --detach --state docs/audits/artifacts/qwen-q8-current-8700g-8500g-20261012/state-current-parity docs/audits/artifacts/qwen-q8-current-8700g-8500g-20261012/queue-current-parity.queue
scripts/vk-queue.sh --detach --state docs/audits/artifacts/qwen-q8-current-8700g-8500g-20261012/state-current-perf docs/audits/artifacts/qwen-q8-current-8700g-8500g-20261012/queue-current-perf.queue
```

As filas gravadas foram as usadas no ensaio; os estados `.done` fazem a fila
pular labels já concluídos. O `status.txt` de cada run registra hash dos ranks,
throughput, delta de faults, stdout/logprobs e memória. A medição de throughput
não habilita `--dump-logprobs`; a coleta extra ficou restrita ao par funcional.
