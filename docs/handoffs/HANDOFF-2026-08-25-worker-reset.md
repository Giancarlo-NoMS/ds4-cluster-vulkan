# Handoff — 2026-08-25 — reset do worker durante TP TCP

## Estado congelado

O teste foi interrompido depois de o worker perder conectividade/resetar. Não
há processo `ds4` de teste ativo no líder. O worker deve ser religado antes de
qualquer nova carga de modelo.

O dSpark não foi colocado no worker. O suporte GGUF ficou somente no líder,
conforme a topologia prevista.

## Pré-condição observada

- líder: `/dev/dri/renderD128`, GTT total `94489280512` bytes (88 GiB);
- worker antes do teste: GTT total `45097156608` bytes (42 GiB),
  `pages_limit=11010048`, `MemAvailable=46571736 kB` (~44,4 GiB);
- binário igual nos dois nós: SHA-256
  `d14375734eb52a52e28f5e99dc9551c073259e4396066b7b5d878d250feea0b2`;
- 65/35 foi recusado corretamente pelo preflight do worker:
  `39.01 GiB + margem 8.00 GiB > MemAvailable 44.39 GiB`;
- o split foi alterado, de forma conservadora, para 70/30.

## Execução que caiu

Controle TCP, porta 50052, contexto 32768, temperatura 0, seed 42, prompt de
2 tokens. O worker não recebeu `--mtp` nem `--dspark`; o líder também estava
sem dSpark neste controle.

Worker:

```sh
./ds4 --cuda --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 --transport tcp \
  --tp-expert-percent 70 -m <worker-target.gguf> -c 32768
```

Líder:

```sh
./ds4 --cuda --role coordinator --tensor-parallel \
  --listen 10.10.10.1 50052 --transport tcp \
  --tp-expert-percent 70 -m <leader-target.gguf> -c 32768 \
  --temp 0 --seed 42 -p 'Responda apenas: OK.' -n 2
```

O líder carregou o shard e registrou:

```text
worker connected, transport=tcp
TP gate service rank 0, expert split 0/179
70/30 expert split, tcp transport
```

O worker perdeu a rota/SSH durante a carga seguinte. O líder foi então
encerrado manualmente com `SIGINT`, deixando `exit_code=130` no harness.

## Evidências persistentes

Bundle local do líder:

`logs/cluster/20260825T174226Z-tp-tcp-control-leader-70-p50052/`

Ele contém `context-pre.txt`, `stdout-stderr.log`, `context-post.txt` e
`command.txt`. O bundle remoto fica no worker em:

`/root/ds4-cluster/logs/cluster/*tp-tcp-control-worker-70-p50052/`

O bundle remoto não tinha `context-post.txt` quando o host ficou inacessível,
compatível com reboot abrupto antes do trap do harness.

No líder, o `dmesg` não registrou, durante essa execução, reset de amdgpu,
GPU fault, OOM, Xid ou ring timeout. O único registro novo relevante foi:

```text
amdgpu: VM memory stats for proc ds4 ... is non-zero when fini
```

Isso ocorreu após a interrupção explícita do processo e não prova falha do
software. Há um aviso antigo de `Not enough memory for command submission` às
12:24, anterior ao teste; deve ser separado da ocorrência atual.

## Retomada segura depois de religar

1. Não iniciar `ds4` ainda.
2. Coletar no worker: `date -Is`, `uptime`, `boot_id`, `who -b`,
   `last -x`, `journalctl -b -1 -k`, `dmesg -T`, logs de `amdgpu`, `ttm`,
   `ras`, `mce`, `edac`, `watchdog`, `rdma`, `mlx` e `oom`.
3. Confirmar novamente GTT de 42 GiB, `pages_limit`, `MemAvailable`,
   `/dev/dri`, temperatura/telemetria disponível e ausência de processos ds4.
4. Preservar o bundle remoto anterior antes de criar uma nova rodada.
5. Só se o boot/logs estiverem normais, repetir primeiro o controle TCP
   70/30 com `-n 2`; dSpark continua sendo um segundo teste separado e o
   suporte continua somente no líder.

Não concluir “falha de hardware” sem o journal do boot anterior. As hipóteses
atuais são reset/energia/watchdog/enlace ou falha de software sob carga; os
registros acima distinguem essas classes.
