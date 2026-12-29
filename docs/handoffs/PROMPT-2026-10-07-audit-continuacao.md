# PROMPT de retomada — 2026-10-07 (audit etapa 4/5: corpus chat e divergência de chunk)

Cole isto na próxima sessão (depois de `scripts/pi-safe.sh -c` e de ler
`docs/handoffs/RESUME.md`):

---

Retome o **AUDIT-2026-10-06-modelos-finais-tp-ep.md**, etapas 4 (corpus/
qualificação) e 5 (benchmark).  Estado exato da parada no handoff
[HANDOFF-2026-10-07-etapa4-corpus-chat.md](HANDOFF-2026-10-07-etapa4-corpus-chat.md):
binário `ds4`=`d12e732bf485380c` (nada commitado), harness de chat já
estendido (`RAW=0`, `THINK_ARGS`, `TEMP/SEED`, `DUMP_LOGPROBS=1`,
`PERPLEXITY_FILE`), gate PLE Q8 novo (`make test-qwen-ple-q8`, 33/0) e o
corpus chat 50/50 OK nos dois modelos (greedy ×2 determinístico, EOG,
não-greedy).

## Antes de qualquer run

1. `scripts/pi-resume.sh` e **checar o worker**: ele resetou 2× nesta
   sessão (00:01 e ~00:18, sem rota) e já vinha de 2 congelamentos na
   sessão anterior.  Se estiver sem rota, avisar o usuário (pode precisar
   de power cycle) e não iniciar run pesado.  Confirmar `uptime`, RDMA
   `4: ACTIVE`, GTT drenado e MemAvailable alto nos dois nós.
2. A fila de probe **foi encerrada com o worker caindo**; os 4 labels
   ficaram PENDING.  Relançar quando o worker voltar:
   ```sh
   A=docs/audits/artifacts/final-models-tp-ep-20261006
   VK_QUEUE_ALLOW_DESKTOP=1 scripts/vk-queue.sh --detach \
     --state $A/state-chunk-probe $A/queue-chunk-probe.queue
   scripts/vk-queue.sh --status --state $A/state-chunk-probe $A/queue-chunk-probe.queue
   ```
   Os 4 labels (`ds4k-dump-p512r`, `-p640r`, `-q512`, `-q640`) são dumps
   de logprobs DeepSeek Q4_K com chunk 512/640 no par, admissão real.
   Um run por vez.

## 1. Resolver o ACHADO ABERTO: DeepSeek chunk 512 vs 640

O dump do mesmo prompt (1016 tok + template chat, 1025 tokens) diverge
grosseiramente: chunk 512 elege `EOG` no passo 0 (logit 15,71) e chunk 640
elege `I` (logit 24,24) — não é arredondamento.

Decisão em árvore (usar `scripts/compare-logits.py traj A.json B.json`):

1. `p512r` vs `long512` e `p640r` vs `long640`: **mesma config, mesma
   saída?**  Se um par same-arm divergir, é a flake multi-atrator do par
   (documentada) — repetir 2–3× para medir o piso e registrar.
2. Se same-arm for determinístico e cross-chunk (p512 vs p640) divergir:
   **é bug de fronteira de chunk**.  Localizar a primeira camada
   divergente com dump de grafo no líder (o worker recusa dump por
   default) no mesmo prompt/posição para 512 vs 640:
   - `DS4_METAL_GRAPH_DUMP_NAME=<nome>[,<nome>]` e
     `DS4_METAL_GRAPH_DUMP_POS=<pos>` (só no líder; nunca no worker sem
     `DS4_METAL_GRAPH_DUMP_WORKER=1`; `/tmp` do worker é tmpfs);
   - comparar com `docs/audits/artifacts/.../dump_diff.py` ou um diff
     Python simples, procurando a primeira camada acima do ruído;
   - bisseccionar o chunk (512/640/768/1024; cuidado com o guard 82 GiB —
     chunk 1024 pode estourar, é aceitável falhar e registrar).
   Suspeitos: fronteira da atenção de continuação (P0-2), compressor/
   indexer com chunk não padrão, ou o MoE Q4_K agrupado (scratch
   reutilizado entre chunks).
3. Se cross-chunk convergir nos dumps `-q*` (prompt com pergunta, que
   gera em vez de EOG), o caso `promessi` era EOG/near-tie — documentar e
   seguir.

## 2. Fechar a etapa 4 (corpus/qualificação)

Ainda faltam, com o harness novo:

- **PLE Q8 cross-check E2E**: um run Qwen chat com
  `DS4_EXTRA_ENV="DS4_QWEN_PLE_VERIFY=1"` (a fila atual não usa; o verify
  compara o staging pool/host com o leitor direto row a row e imprime
  `mismatches`).  Verificar `mismatches=0` no log do líder.
- **Teacher forcing**: se o TP aceitar `--perplexity-file` (usa
  `cli_wait_distributed_route`; testar com um texto curto), rodar
  NLL nos dois modelos com 2 chunkings e comparar; senão, usar
  `DUMP_LOGPROBS` + `compare-logits.py traj` como proxy (já feito para o
  Qwen; falta o DeepSeek com prompt que gera).
- **C11/lifecycle**: fronteira prefill→decode já exercitada pelos longos;
  se houver caminho barato para reuso de prefixo/rewind no par, testar;
  `--decode-consistency` é local-session-only e não roda no TP.
- Lembrar: `PREFILL_CHUNK` no harness só vale para `deepseek-q4k`; para o
  Qwen o chunk default é usado (todo o prompt em 1 chunk).  Se quiser A/B
  de chunk no Qwen, adicionar `DS4_GLM_PREFILL_CHUNK` ao caso ou estender
  o harness.

## 3. Etapa 5 (benchmark de referência 50/50)

Para cada modelo no par (Xorg, admissão real, fila destacada):

- baseline **chat** (`RAW=0 THINK_ARGS=--nothink`) com prompt longo
  (`chat-long-1016.txt`, sem `DUMP_LOGPROBS` para sair a linha
  `prefill: X t/s, generation: Y t/s`) e um curto; registrar
  prefill/TTFT≈prompt/prefill e decode;
- baseline **raw** para continuidade histórica (`RAW=1`, mesmo prompt):
  DeepSeek `ds4k-grp-long-*` já deu 28,85 t/s prefill (chunk 512, worker
  8500G); Qwen `qwen-long` deu 12,86/6,87 t/s com o binário
  `84f025408a692069`;
- memória por rank (GTT pico/MemAvail mín no status/guard) e counters
  (`moe_q4k`, `grouped Q8_K path active` L+W, `Q8_0 selected F32 expert
  matvec active`, PLE stats);
- 2 reps por config para determinismo; documentar no handoff.

## Comandos/estados úteis

```sh
A=docs/audits/artifacts/final-models-tp-ep-20261006
# corpus chat (já concluído; labels DONE)
scripts/vk-queue.sh --status --state $A/state-chat-corpus $A/queue-chat-corpus.queue
# probes de chunk (parada; labels PENDING — relançar com o worker ok)
scripts/vk-queue.sh --status --state $A/state-chunk-probe $A/queue-chunk-probe.queue
python3 scripts/compare-logits.py traj $A/runs/ds4k-dump-p512r/logprobs.json \
                                          $A/runs/ds4k-dump-p640r/logprobs.json
# gate PLE (CPU, rápido)
make test-qwen-ple-q8
# gate agrupado Q4_K (regressão)
DS4_VK_MOE_Q4K_GROUPED=1 DS4_VK_MOE_Q4K_ONLY=1 tests/test_vulkan_parity
```

## Não fazer

- Não rodar bateria dentro do tool call: `scripts/vk-queue.sh --detach`.
- Não usar `DS4_VK_SKIP_MEM_GATE=1` como solução (admissão real).
- Não usar dump de grafo no worker sem `DS4_METAL_GRAPH_DUMP_WORKER=1` e
  nunca sem `_POS` (tmpfs do worker → OOM).
- Não commitar sem o usuário pedir.
- Não retomar a bateria DSpark arquivada (espera o 8700G).
- Se o worker resetar de novo, registrar no fault/handoff e avisar o
  usuário; o retry dos labels costuma passar (o reset é do hardware).
