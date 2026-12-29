# Bateria de geração de código DSpark — 2026-09-30

> **ARQUIVADA em 2026-10-06** — pausada até o 8700G do worker voltar da
> garantia; **não retomar com o 8500G** (worker temporário, números
> incomparáveis).  Estado congelado (9/36 da fase 1, sem `.fail`) e
> roteiro de retomada:
> [ARCHIVE-2026-10-06-pausada-ate-8700G.md](ARCHIVE-2026-10-06-pausada-ate-8700G.md).

Execução da recomendação §5 do
[REVIEW-2026-09-30-dspark-campanha-4a-4b.md](../../../REVIEW-2026-09-30-dspark-campanha-4a-4b.md):
testar geração de código **por instrução, em modo chat**, antes de concluir
que o DSpark não pode ganhar.  O teste histórico usava `--raw`
(continuação textual, ver `pong-htmljs.txt` da campanha anterior), que não
avalia uma resposta de chat.

## Desenho

- **Binário**: `ds4` = `767ccbafbbccabec` nos dois ranks (confere).
- **Template**: chat do próprio encoder (`ds4_encode_chat_prompt`, sem
  `--raw`), que corresponde ao formato oficial do DeepSeek-V4
  (`encoding_dsv4.encode_messages`): BOS + system + `<｜User｜>` + pedido +
  `<｜Assistant｜>` + `</think>`.
- **Modo de raciocínio explícito**: `--nothink` em todos os braços
  (`THINK_ARGS`, formato `</think>` summary da model card).  Com 1024 tokens
  de budget, é o modo que permite um arquivo completo; `--think` consumiria
  o orçamento em raciocínio.
- **Greedy**: `--temp 0 --seed 42`, ctx 3072, TP split 65/35, `-n 2560`,
  parada no EOS normal.  A calibração mostrou que ctx 2048 não fecha as
  tarefas (Pong cortava no meio do JS mesmo com 1900 tokens; o parser C
  precisava de 2143); ctx 3072 tem GTT pico de 58 GiB (limite 82) e
  preserva a comparação (não é a variável testada).
- **Três tarefas** (alvo 512–1024 tokens úteis): Pong HTML/JS em
  `pong-chat-lean.txt` (versão enxuta do exemplo do review), módulo Python
  CSV (`csvtool-chat.txt`) e parser C INI (`ini-parser-chat.txt`).
- **Calibração (smoke, base, modo chat)**: o exemplo literal do review
  (`pong-chat.txt`) não fecha em ctx 2048 — com 1024 tokens para no meio do
  JS e com 1536 ainda para dentro de `resetBall`; a variante enxuta
  (`pong-chat-lean.txt`) também para em 1024 tokens no meio do loop.  Com
  ctx 2048 e 1900 tokens, Pong e csvtool fecham (1833/1334) mas o
  ini-parser para em 1868.  Com **ctx 3072 e 2560 tokens** as três tarefas
  fecham com EOS e sintaxe válida (Pong 1833 JS ok; csvtool 1334 Python ok;
  ini-parser 2143 C ok).
- **Braços da fase 1 (c0, diagnóstico)**:
  `base`; `safe-c0` (`--dspark`, commits replay-safe, confidence 0);
  `direct-c0` (`DS4_DSPARK_DIRECT_COMMIT=1`, defaults econômicos do direct
  desligados); `direct-c0-guard` (idem + `BREAK_EVEN_WINDOW=4`,
  `MAX_EXTRA_SAVED_RATIO_MILLI=1000`).
- **Fase 2 (calibrada)**: `safe-def`, `direct-def`, `direct-def-guard`
  (confidence default 0.7 Vulkan) — só depois de ver a fase 1.
- **Ordem**: por repetição, braços rotacionados; 3 repetições por
  tarefa/braço.

## Ferramentas

- `dspark-code-run.sh ARM NTOK [EXTRA...]` — harness derivado do
  `dspark-tp-run.sh` (hash dos ranks, ring resets, stdout/stderr separados,
  veredito), com modo chat e campos extra de status (tokens gerados, razão
  de parada, `DSpark resolved`, auto-bypass, wall do líder).
- `aggregate_code.py [DIR] [--csv]` — agrega os `status-*.txt` em TSV/CSV
  com V/chamada, propose/replay por ciclo, aceitação e net_saved.
- `queue-code-phase1.queue` / `state-code-phase1` — 36 runs.
- `queue-smoke.queue` / `state-smoke` — smoke base chat (Pong, 1024 tok).

## Execução

```sh
scripts/vk-queue.sh --detach \
  --state docs/audits/artifacts/dspark-code-battery-20260930/state-code-phase1 \
  --log   docs/audits/artifacts/dspark-code-battery-20260930/state-code-phase1/queue.log \
  docs/audits/artifacts/dspark-code-battery-20260930/queue-code-phase1.queue
```

Reler com: `python3 aggregate_code.py DIR`; saídas de código em
`tp-code-<label>-leader.stdout`.
