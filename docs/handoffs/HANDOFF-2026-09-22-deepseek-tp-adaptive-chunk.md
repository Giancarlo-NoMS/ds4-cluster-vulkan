# HANDOFF — DeepSeek V4 TP-EP: continuation chunk adaptativo (2026-09-22)

Status: **promovido e qualificado (2026-09-22)** — virou default do TP
Vulkan; ver §9. O par TP Vulkan agora aceita
`DS4_PREFILL_CONTINUATION_CHUNK=N`: o **primeiro** chunk mantém o
`--prefill-chunk` (4096) e **todo chunk não-inicial** é limitado a N. Com
N=2304 (ou 2048), o F8192 passa em 31,8 t/s e o F4096 volta a 40,3 t/s —
a perda de 16,6% do chunk 2048 global está eliminada. As alternativas de
microbatch da atenção e de segmentação do command buffer **não foram
necessárias**.

Base: `HANDOFF-2026-09-21-deepseek-tp-q8k-qualification.md` §6/§8 (regra
empírica "chunk não-inicial > 2048 trava"; hipótese de máquina worker
marginal). Este trabalho responde à pergunta "2048 é limite duro?" com
**não**: o limite está entre 2304 e 2432.

## 1. Mudança de código (default promovido; env = override)

Em `ds4.c` (promoção de 2026-09-22; ver §9):

```c
#define DS4_TP_DEFAULT_CONTINUATION_CHUNK 2048u

static uint32_t ds4_prefill_continuation_cap(void) {
    const char *env = getenv("DS4_PREFILL_CONTINUATION_CHUNK");
    if (!env || !env[0]) return DS4_TP_DEFAULT_CONTINUATION_CHUNK;
    char *endp = NULL;
    const long v = strtol(env, &endp, 10);
    if (endp == env) return DS4_TP_DEFAULT_CONTINUATION_CHUNK;
    if (v == 0) return 0; /* kill switch: política antiga */
    if (v < 0 || v > 65536) return DS4_TP_DEFAULT_CONTINUATION_CHUNK;
    return (uint32_t)v;
}
```

Sem a env o default é 2048 (não mais 0); `=0` é o kill switch. O resto
do racional abaixo continua valendo.

Em `metal_graph_prefill_chunked_range()` (o loop de chunks do prefill):

```c
    const uint32_t cont_cap =
        g->tp_world == 2 ? ds4_prefill_continuation_cap() : 0;
    ...
    for (uint32_t pos0 = start; pos0 < end; ) {
        ...
        uint32_t local_cap = chunk_cap;
        if (cont_cap != 0 && pos0 != 0 && local_cap > cont_cap) {
            local_cap = cont_cap;      /* primeiro chunk = prefill_cap */
        }
```

- `g->tp_world == 2` restringe a mudança ao par TP; single-node/Metal
  ficam intocados (a env é inerte lá).
- `pos0 != 0` é o critério: o chunk inicial do range mantém 4096; os
  demais (inclusive em prefill retomado, `start != 0`) usam o cap.
- Sem `DS4_PREFILL_CONTINUATION_CHUNK`, vale o default 2048; `=0`
  restaura a política antiga (chunk cheio em todo chunk).

## 2. Resultados (par 65/35, RDMA, Q8K, build `6aec4391ee277f9a`)

Varredura do chunk não-inicial no F8192 (primeiro chunk sempre 4096):

| `DS4_PREFILL_CONTINUATION_CHUNK` | Chunks efetivos | Resultado | t/s |
|---:|---|---|---:|
| 2048 | 4096+2048+2048 | passa | **31,84** / 31,84 (r2 manual) |
| 2176 | 4096+2176+1920 | passa | **31,83** / 31,44 (r2) |
| 2304 | 4096+2304+1792 | passa | **31,84** / 31,84 (r2) |
| 2432 | 4096+2432+1664 | **trava** layer 5 gate 1 seq 92 | — |
| 2496 | 4096+2496+1600 | **trava** layer 5 gate 1 seq 92 | — |
| 2560 | 4096+2560+1536 | **trava** layer 3 gate 1 seq 90 | — |
| 2816 | 4096+2816+1280 | **trava** layer 3 gate 1 seq 90 | — |
| 4096 (=default antigo) | 4096+4096 | **trava** layer 3 gate 1 seq 90 | — |

Controles:

| Run | Política | t/s | vs chunk 2048 global |
|---|---|---:|---:|
| F4096 Q8K | adaptativo (1 chunk 4096) | **40,32** | +20,1% (33,56) |
| F8192 Q8K | adaptativo cont=2048 | **31,84** | +7,9% (29,50) |
| F8192 Q8K | adaptativo cont=2304 | **31,84** | +7,9% |
| F1024 Q8K | adaptativo (1 chunk 4096) | 47,40¹ | neutro (47,31 com 2048) |

¹ medido no começo da sessão com o build `2e8fc3de` (antes da mudança);
o caminho F1024 é 1 chunk e não usa o cap. A/B do cap no F1024 no fim da
sessão (mesmo build): 45,58 (env=2048) vs 45,52 (env ausente) — a env é
inerte no caminho de 1 chunk; a queda vs 47,40 é estado térmico/pós-hangs
da máquina, não a mudança.

Validação numérica (F8192 Q8K, dump de logits): adaptativo
(4096+2048+2048) vs chunk 2048 global (4×2048) → argmax 77179 idêntico,
max|diff|=3,40, top8 8/8, top32 28/32, top512 464/512. Fica dentro do
contrato Q8K+TP do handoff anterior (TP Q8K vs single Q8K: max|diff|=6,12,
top8 7/8, top32 25/32). Detalhe em
`artifacts/deepseek-tp-adaptive-chunk-20260922/tp-logits-compare-adaptive.txt`.

Referências do handoff anterior: F4096 chunk 4096 = 40,25; chunk 2048 =
33,56 (−16,6%); chunk 3072 = 36,15; F8192 chunk 2048 = 29,50; chunk 4096
trava.

Leitura: o throughput do F8192 é praticamente **insensível** ao cap
(31,8 em 2048/2176/2304); o ganho vem de o primeiro chunk ser 4096. O cap
de 2304 é o maior valor validado; 2048 é o conservador.

## 3. Assinatura do travamento (sem mudança de causa raiz)

- N>=2432: o par trava no **início do segundo chunk**, como em §6:
  - 2432/2496: `TP gate exchange failed (layer 5 gate 1 seq 92)` no líder;
  - 2560/2816/4096: `TP gate exchange failed (layer 3 gate 1 seq 90)`.
- Worker: `radv/amdgpu: ... context is lost` + `VK_ERROR_DEVICE_LOST`;
  `dmesg`: `ring gfx_0.0.0 timeout` → `Ring reset succeeded` → `device
  wedged, but no recovery needed`. O reset recupera; as runs seguintes
  funcionam.
- Com o cap seguro, **nenhum** ring timeout novo no worker nas runs que
  passam (dmesg limpo pós-run).
- A falha em layer 3 **ou** 5 (não fixo) sugere gatilho dependente do
  tamanho/história e não um kernel específico; o worker é o nó que perde o
  contexto nos runs que travam.
- A causa raiz segue aberta (o §8 do handoff anterior aponta
  marginalidade da máquina worker; o limite 2304/2432 é compatível com
  isso, mas não o explica).

## 4. O que NÃO foi preciso testar

O plano do usuário era uma escada: (1) 4096+2048+2048, (2) varredura do
segundo chunk, (3) microbatch só da atenção, (4) segmentação de command
buffer. (1) e (2) fecharam a mitigação; (3) e (4) ficam **não
executados** e só valem a pena se o objetivo passar a ser "continuation
chunk 4096" (aí sim há que investigar a fundo), não para recuperar os 16%.

## 5. Estado a confiar

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` (líder e worker, idênticos; pós-promoção) | `36694949506fbb08` |
| `ds4` pré-promoção | `6aec4391ee277f9a` (`ds4.bak-6aec4391` no worker) |
| `ds4` backup antigo no worker | `ds4.bak-2e8fc3de` (`2e8fc3dee68a4786`) |
| `ds4.c` (com a promoção) | `2c0ad1fe026d139d` |
| `ds4_vulkan.c` | `1fd86d5705681431` (inalterado) |

Build: `make -j16 vulkan-incremental`. Sincronização: `scp ds4
root@10.10.10.2:/root/ds4-cluster/ds4.new` + `mv` (o binário do worker
fica em `/root/ds4-cluster/ds4`).

## 6. Como usar

```sh
# os DOIS lados precisam da env (o harness /tmp/tp-run2.sh já repassa TP_ENV)
TP_ENV="DS4_PREFILL_CONTINUATION_CHUNK=2304" \
    /tmp/tp-run2.sh tp65-q8k-f8192-adapt 65 1 8192 timing 12288 700
```

- **Promovido** em `metal_graph_prefill_chunked_range`: default 2048 no TP
  Vulkan, primeiro chunk 4096, kill switch `DS4_PREFILL_CONTINUATION_CHUNK=0`.
  Qualificação final em §9.
- O cap precisa ser **idêntico** nos dois ranks (o harness garante via
  `TP_ENV`); assimetria desincroniza os gates.

## 7. Artefatos

`docs/handoffs/artifacts/deepseek-tp-adaptive-chunk-20260922/`:

- `tp-adapt-*-{leader,worker}.log`: runs da varredura (pass e hang).
- `queue-adaptive{,2,3,4}.log`: transcrições das filas.
- `harness-tp-run2.sh`: harness com timeout e watchdog.
- `tp-logits-compare-adaptive.txt`: comparação de logits
  adaptativo × chunk 2048 global + A/B do cap no F1024.
- `tp-adapt-f8192-c2048-dump.json` / `tp-global-f8192-c2048-dump.json`:
  dumps de logits do F8192 (adaptativo vs global 2048).

Pós-promoção (2026-09-22): `artifacts/deepseek-tp-continuation-chunk-promotion-20260922/`
— fila de qualificação, timings, dumps, comparador e §9.

## 8. Pendências

1. ~~Decidir a promoção~~ **feito**: default 2048 promovido e qualificado
   em §9 (2304 segue disponível por env).
2. Se quiser fechar a causa raiz: a fronteira exata está em (2304, 2432];
   um teste `2048+2432` (primeiro chunk 2048) distingue "tamanho do chunk"
   de "história+tamanho" — não executado.
3. ~~Validação de logits adaptativo × global-2048~~ **feita** (§2).

## 9. Promoção (2026-09-22) e qualificação final

Branch do dia: o cap virou **default** do TP Vulkan em `ds4.c`
(`DS4_TP_DEFAULT_CONTINUATION_CHUNK 2048u`), com override por env e
kill switch `=0`. Binário `ds4` = `36694949506fbb08` (líder e worker
idênticos; pré-promoção `6aec4391` preservado como `ds4.bak-6aec4391` no
worker).

Fila `queue-qual.sh` (12:53–13:23, 8 runs, todos rc=0, sem hang):

| Run | Efetivo | t/s |
|---|---|---:|
| F1024 | 1 chunk 1024 | 47,36 |
| F4096 r1 | 1 chunk 4096 | 38,02¹ |
| F4096 r2 | 1 chunk 4096 | **40,37** |
| F4096 r3 | 1 chunk 4096 | **40,31** |
| F8192 | 4096+2048+2048 | 31,92 |
| F8192 `=2304` | 4096+2304+1792 | 31,84 |

¹ outlier: as repetições r2/r3 reproduzem o 40,32 pré-promoção; o r1
rodou logo após o F1024 e a máquina vinha de um dia com hangs/resets.

Reproduz os números da varredura (F4096 40,3; F8192 31,8) e mantém o
ganho vs chunk 2048 global no F8192 (29,50 → 31,9, +7,9%).

Validação numérica (`--dump-logits`, binário promovido):

- F1024: dump vs dump-r2 **byte-idênticos** (argmax 7117, max|diff|=0).
- F8192: default promovido vs dump da sessão anterior com env=2048
  **byte-idênticos** (argmax 77179, max|diff|=0) — a promoção é
  comportamento-preservante cross-build.

Saúde do worker: nenhum ring timeout novo durante a qualificação (último
evento de dmesg em uptime 4808 s; a fila rodou ~6000–8300 s). O kill
switch `=0` foi verificado por inspeção, não re-exercitado (levaria ao
hang 4096+4096 já documentado).

Artefatos: `artifacts/deepseek-tp-continuation-chunk-promotion-20260922/`
(`queue-qual.log`, `timings.txt`, dumps, `determinism-f1024.txt`,
`logits-vs-prev-env2048.txt`, `compare-logits.py`, harness e logs).

Pendência que segue aberta: causa raiz da fronteira (2304, 2432] (§8.2).
