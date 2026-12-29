# AUDITORIA — Fase 6, bug 2: causa raiz da divergência do decode TP encontrada (combine sem wait + colisão do plano de valores da timeline)

> **Para auditoria.** Continuação do `AUDIT-2026-08-17-fase6-tp-decode-divergencia.md`
> (bug 1 fechado; bug 2 caracterizado com causa aberta). Esta auditoria **fecha a
> causa raiz do bug 2 por análise de código + evidência já persistida**: a causa é
> **dupla** e vive no maquinário stream-ordered dos gates, não no compute nem no
> transporte:
>
> - **BUG 2a — o combine de cada gate do DECODE viaja num batch que não espera o
>   exchange.** No decode TP o único submit entre gates são os próprios *kicks*
>   (`ds4_vk_gate_kick`), que submetem **sem wait** (signal-only). O comentário de
>   design ("the NEXT submit — the batch with the combine kernels — waits on the
>   group's last signal_tl") só vale para o **último** gate antes de um submit; no
>   decode, 84–85 dos 86 combines por passo viajam no kick do gate seguinte e leem
>   `tp_in` **antes** a service thread terminar o exchange → **parcial do peer
>   STALE** (do passo anterior / do prefill).
> - **BUG 2b — colisão estrutural do plano de valores da timeline quando o grupo
>   acumula ≥3 kicks.** No decode o grupo acumula os 86 kicks do passo inteiro
>   (provado nos logs: `signal_tl` consecutivos). O plano `kick j sinaliza
>   base+j−1`, `exchange j sinaliza base+j+1` colide: **o sinal do batch do kick
>   j+2 é igual ao sinal planejado do exchange j**. Como a GPU está à frente da
>   service thread (587/602 gates com `arrival_wait=0.0ms`), o sinal da GPU chega
>   primeiro e o `vkSignalSemaphore` do exchange é **engolido em silêncio**
>   (`if (value <= current) return 1`, vk_setup.c:1026) — qualquer wait armado
>   nesse valor seria satisfeito **antes** do dado chegar.
>
> Ambos os bugs são invisíveis no prefill atual (chunks < 32 tokens não têm gate
> de ATTN; o combine do FFN viaja no `end_commands` por camada, que anexa o wait) e
> são **mascarados pelos dumps** (o `synchronize` do dump consome o grupo com host
> wait entre o kick e o combine — foi exatamente assim que a camada 0 "validou
> limpa" na sessão anterior). O fix proposto (§6) é pequeno, localizado em
> `vk_setup.c`, e cobre também um buraco latente no prefill ≥ 32 tokens.

---

## 0. Resumo executivo

| Item | Situação |
|---|---|
| Bug 2 (divergência decode TP pós-fix) | **CAUSA RAIZ ENCONTRADA** — não é compute, não é transporte, não é race aleatória: é **ordenação** (2a) + **plano de valores** (2b) no maquinário de gates |
| Mecanismo | Combine do gate k é gravado após o kick k e submetido pelo **kick k+1** (signal-only, sem wait) → lê `tp_in[k]` antes do exchange escrever → parcial do peer **do passo anterior** (determinístico) |
| Colisão de valores | Grupo com 86 kicks ⇒ sinal do kick j+2 == sinal do exchange j ⇒ host signal engolido (`value <= current → return 1`) ⇒ waits podem abrir cedo (UB de timeline) |
| Por que o prefill é limpo | `end_commands` **por camada** consome o grupo com wait; chunks < 32 tokens nem têm gate de ATTN (o combine de ATTN ≥32 tokens tem o MESMO buraco — latente) |
| Por que o dump "validou" a camada 0 | O `synchronize()` do dump é um `submit_cb(wait)` entre o kick e a gravação do combine — consome o grupo e espera o exchange → a camada dumpada fica correta, as demais não |
| Assimetria líder×worker | A profundidade da "staleness" (quantos gates a GPU corre à frente da service thread) é uma propriedade estável por nó (760M+harness vs 780M+CLI) → determinístico por nó, diferente entre nós |
| Fix | `ds4_vk_gate_kick` passa a **consumir o grupo anterior** (wait no kick, §6) + defesa do plano de valores + teste de regressão decode-shaped no arrival-slots |
| Perf | O 12,5–13 t/s do run 7 é **inválido** (medido sobre saída errada, gates ~grátis). Pós-fix os 86 gates viram pontos de sincronização reais; TCP ≈ −20–30%, RDMA-RC ≈ −3–5% (projeção §8). A pendência do RC (§9.2) fica crítica |

---

## 1. Como o decode TP empacota os batches (o fato estrutural central)

O passo de decode de um token é codificado por `metal_graph_eval_token_raw_swa`
(ds4.c:30864):

```c
bool ok = ds4_gpu_begin_commands() != 0;                                  /* 1 begin  */
if (ok) ok = metal_graph_encode_token_raw_swa(g, model, weights, token, pos, ...);
if (ok) ok = ds4_gpu_end_commands() != 0;                                 /* 1 end    */
```

e dentro de `metal_graph_encode_token_raw_swa` (ds4.c:27576) as 43 camadas são
codificadas em sequência, com os **split-flushes explicitamente desligados sob
TP** (ds4.c:27665, `allow_split_flush && g->tp_world != 2` — correto por si, o
comentário local explica por quê). Cada camada (`tp_world==2`) faz (ds4.c:23608 e
25107):

```
[... kernels pré-gate ATTN da camada il ...]   → kick(ATTN il)      ← SUBMIT (signal-only)
[combine ATTN il (hc_expand_add lê tp_in[ATTN il])]
[ffn_norm, router, shared lane, routed owned]  → kick(FFN il)       ← SUBMIT (signal-only)
[combine FFN il (hc_expand_add_split lê tp_in[FFN il])]
[... próxima camada: hc_attn_pre, atenção ...] → kick(ATTN il+1)    ← SUBMIT (signal-only)
...
[combine FFN 42 + output head]                 → end_commands       ← SUBMIT (COM wait)
```

Ou seja: **o passo inteiro produz 86 kicks + 1 submit final**. O combine do gate
k é sempre o **primeiro kernel** do batch submetido pelo kick k+1.

## 2. BUG 2a — o kick não espera o exchange do grupo anterior

O contrato de design está comentado em ds4_vulkan.c:474-480 e vk_setup.c:684-696:

> *wait*: no-op. The NEXT submit (**the batch with the combine kernels**) waits
> on the group's last signal_tl (pWaitSemaphoreValues attached in
> **ds4_vk_submit_cb**) and signals above it.

O `gate_take_wait()` (vk_setup.c:758) — que devolve o valor a esperar — **só é
consumido por `ds4_vk_submit_cb`** (vk_setup.c:810). O `ds4_vk_gate_kick()`
(vk_setup.c:705) submete com `signalSemaphoreCount=1` e **nenhum wait**. Como no
decode o "next submit" de cada gate é o **kick do gate seguinte**, o combine viaja
num batch que não espera nada: ele executa logo após o batch anterior completar
(ordem de fila), enquanto a troca na rede (service thread: wake de
`vkWaitSemaphores` + par do peer + RTT + memcpy) leva de centenas de µs a ms.
**O combine lê `tp_in` com o conteúdo do exchange anterior daquele slot** — no
regime observado, o parcial do peer do **passo de decode anterior** (slot é
`il*2+gate`, o mesmo a cada passo) ou, no primeiro passo, o do **prefill**.

Isso não é uma "race aleatória": o conteúdo lido é determinístico (o que quer que
o último exchange concluído daquele slot tenha deixado), e *qual* exchange estava
concluído no momento em que a GPU executou o combine é uma função estável do
empacotamento CPU/GPU/service-thread **daquele nó** — por isso cada nó é
determinístico entre runs e transportes, e os nós divergem entre si (§4).

### 2.1 Prova empírica do "GPU à frente" (worker, wkd2, TCP)

```
$ grep 'gate trace' dumps-worker-pair/wkd2-layer0/worker.log | grep 'rows=0' | grep -o 'arrival_wait=[0-9.]*' | sort | uniq -c | sort -rn
    587 arrival_wait=0.0ms        ← 97,5% dos gates: a GPU JÁ tinha sinalizado
      6 arrival_wait=1.0ms        ← a chegada quando a service thread acordou
      1 arrival_wait=9.9ms
      1 arrival_wait=24.9ms
      1 arrival_wait=15.3ms ...
```

`arrival_wait=0.0ms` significa que quando a service thread tirou o request da
fila, o arrival já estava sinalizado — **a GPU está vários gates à frente da
service thread o passo inteiro**. Os exchanges custam 0,0–0,2ms quando ambos os
lados já chegaram (parciais trocados "no passado"), e a soma dos exchanges de um
passo (~56–79ms) domina o tempo do passo (~87ms): o passo atual é paced pela
service thread drenando o backlog, **não** pela GPU — a GPU termina cedo e o
`end_commands` final espera o drain.

## 3. BUG 2b — colisão do plano de valores com grupos ≥ 3 kicks

Plano documentado (vk_setup.c:684-696) para um grupo de *n* kicks entre submits:

```
batch A_k sinaliza   base + (k-1)      (k-ésimo arrival)
exchange k sinaliza  base + k + 1
batch B espera       base + n + 1
```

O plano **só é livre de colisões para n ≤ 2**: para n ≥ 3, o batch do kick j+2
sinaliza `base+(j+2)-1 = base+j+1` — **exatamente o valor planejado do exchange
j**. No decode o grupo acumula os 86 kicks do passo (nenhum submit intermediário),
logo TODOS os exchanges exceto os 2 últimos colidem com um sinal de GPU.

### 3.1 Prova empírica (worker, wkd2): `signal_tl` consecutivos dentro do passo

```
step decode: tl=881 882 883 884 ... (delta=1 em TODOS os 86 gates do passo)
fronteiras de passo (end_commands): delta=4/5/6 — o submit consome o grupo
```

(parsing completo em §10; `signal_tl` consecutivo ⇒ `base` fixo e `pending`
crescendo ⇒ grupo gigante ⇒ colisão estrutural ativa.)

### 3.2 Consequência: host signal engolido em silêncio

```c
int ds4_vk_timeline_signal_host(uint64_t value) {          /* vk_setup.c:1023 */
    uint64_t current = 0;
    vkGetSemaphoreCounterValue(g_vk.device, g_vk.timeline, &current);
    if (value <= current) return 1;                         /* ← no-op silencioso */
    ...
}
```

Como a GPU está à frente (§2.1), o sinal do kick j+2 chega **antes** do exchange j
→ `vkSignalSemaphore(exchange j)` vira no-op. O dado do exchange **é** escrito
(eventualmente), mas o sinal que deveria marcar sua prontidão não existe mais. No
regime atual isso é "benigno" apenas porque **nenhum batch espera** esses valores
(o bug 2a); qualquer correção parcial que apenas armasse waits sem corrigir o
plano de valores abriria waits cedo (satisfeitos pelo sinal colidente do GPU
antes do dado chegar) ou violaria a monotonicidade da timeline. **2a e 2b têm que
ser consertados juntos.**

## 4. Reconciliação com TODA a evidência da sessão 2026-08-17

| Evidência (AUDIT anterior) | Explicação pelo mecanismo 2a+2b |
|---|---|
| run1 (RDMA-fallback) == tcp2 (TCP puro), byte-a-byte | O conteúdo lido é o do último exchange **concluído** do slot — independe do transporte (ambos os runs eram TCP de facto no decode; e mesmo variando, o padrão de defasagem por nó é estável) |
| Cada nó determinístico entre runs (sld3==sld4, wkd3==wkd4) | A defasagem (qual exchange estava concluído quando o combine rodou) é função estável de velocidades fixas do nó (GPU encode/run) — não de eventos aleatórios |
| L≠W (estados combinados diferentes entre nós) | A profundidade de staleness difere por nó: líder 760M+harness (GPU mais lenta/CPU mais carregada → service thread quase alcança) fica **perto** do solo (hc_attn_pre_comb 0,037); worker 780M+CLI (GPU mais rápida) corre mais à frente → dado mais velho → 0,44 |
| Camada 0 dumpada (sld2/wkd2) MATCH solo ≤1e-6 e bit-exact L×W | O dump insere `synchronize()` (= `submit_cb(wait)`) entre o kick e a gravação do combine → consome o grupo, **espera o exchange**, e o combine do dump lê o dado atual; a soma comutativa dá bit-exact. As camadas NÃO dumpadas continuam erradas |
| Dumps "corrompem os steps" de runs com dump | O synchronize muda o pacing (GPU espera, service thread alcança no meio do passo) e consome grupos mudando a aritmética base/pending dos gates seguintes (mais colisões 2b) |
| Steps 0–1 acertam os tokens, step 2+ diverge | Stale-by-one-step: no 1º passo lê o parcial do prefill (pos 0), depois o do passo anterior — parciais vizinhos são correlacionados → erro moderado no logit (+0,056 / +1,0) que só flipa o argmax no step 2 |
| Prefill limpo (drift 1e-7 → 3,3e-4 suave) | Chunks de 2 tokens: sem gate de ATTN (`DS4_TP_PREFILL_SPLIT_MIN=32`) e o combine do FFN big gate viaja no `end_commands` **por camada** (ds4.c:35063-35072) que anexa o wait ⇒ ordenado corretamente |
| Sem nenhum desync/timeout/desync de payload | Correto — o transporte é fiel; o bug é local (ordenação GPU×service-thread) |
| `--tp-expert-percent 99` divergia (sessão anterior) | O combine do shared+routed é o mesmo caminho — consistente |
| topk idêntico entre nós/solo na camada 1 | Router é computado antes de qualquer combine da camada 1... a divergência entra pelos tensores pós-combine da camada 0 (hc_ffn_post→cur_hc→pre-comb) |

## 5. Hipóteses do audit anterior — veredito

| Hipótese | Veredito |
|---|---|
| H1: "wait de timeline do combine do gate no DECODE não ancorado no batch correto" | **CONFIRMADA — é o bug 2a**, com a extensão 2b (colisão de valores) que o audit não previu |
| H2: estado cur_hc/pre comprimido montado diferente por rank | **DESCARTADA como causa** — é consequência: o pre-comb da camada 1 consome `hc_ffn_post(0)` já combinado com stale; não há split TP no pre-comb (cálculo replicado) |
| H3: assimetria de slot/ordem de gate entre camadas | **DESCARTADA** — slots são `il*2+gate`, únicos por camada; a assimetria vem da defasagem por nó (§4) |

## 6. Fix proposto

### 6.1 Fix principal (2a+2b juntos): o kick consome o grupo anterior

Em `ds4_vk_gate_kick()` (vk_setup.c:705), passar a **esperar o último sinal do
grupo pendente anterior** e iniciar um grupo novo — i.e., o batch que contém o
combine do gate k espera o exchange k:

```c
uint64_t ds4_vk_gate_kick(void) {
    if (!g_vk.cb_active || !g_vk.cb_has_work) return 0;
    if (vkEndCommandBuffer(g_vk.cb) != VK_SUCCESS) { ... }
    pthread_mutex_lock(&g_tl_mutex);
    const uint64_t gate_wait = gate_take_wait();          /* NOVO: grupo anterior */
    const uint64_t signal_value =
        gate_wait ? gate_wait + 1 : g_vk.timeline_value + 1;
    VkTimelineSemaphoreSubmitInfo tsi = { ... signal = signal_value ... };
    VkSubmitInfo si = { ... };
    if (gate_wait) {                                       /* NOVO: wait no kick */
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &gate_wait;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &g_vk.timeline;
        VkPipelineStageFlags st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        si.pWaitDstStageMask = &st;                        /* idem submit_cb */
    }
    ... submit, ds4_vk_pending_push, timeline_value = signal_value ...
    if (g_gate_pending == 0) g_gate_group_base = signal_value;
    g_gate_pending++;                                      /* grupo novo, size 1 */
    pthread_mutex_unlock(&g_tl_mutex);
    return signal_value;
}
```

**Plano de valores resultante** (grupos ficam de tamanho 1 quando kicks se
encadeiam; sem colisão por construção):

```
kick 1:            sinal  S1 = tv+1          (sem wait — grupo anterior vazio)
exchange 1:        sinal  X1 = S1+2
kick 2:            espera X1, sinal  S2 = X1+1
exchange 2:        sinal  X2 = S2+2
...
end_commands:      espera X86, sinal  X86+1
```

Verificações: (i) todos os valores usados são estritamente crescentes
`S1 < X1 < S2 < X2 < ...` (monotonicidade da timeline preservada); (ii) o host
signal `X_j = S_j+2` nunca colide com sinal de batch pendente (`S_{j+1} = X_j+1 >
X_j`), e a ordenação por valor do vkSignalSemaphore nunca cria ciclo (o arrival
`S_j` já foi esperado antes); (iii) sem deadlock: o batch do kick k+1 espera
`X_k`, que só depende do arrival `S_k` (batch k, sem wait novo) e da rede.

**Semântica**: restaura o lockstep BSP que o protocolo TP exige — o combine do
gate k fica ordenado após o exchange k. Não há overlap a preservar: o pré-gate do
gate k+1 **depende** do combine k (a atenção da camada il+1 consome o pós-FFN de
il), então o custo do exchange no caminho crítico é inerente ao desenho
("activation exchange at the TP gates"). O prefill por camada continua com
grupos ≤2 e passa a ter o combine de ATTN (≥32 tokens) também ordenado.

### 6.2 Defesa em profundidade (2b)

- `planned_signal`/`gate_take_wait`: adicionar `assert`-style check (ou clamp +
  log) de que o valor planejado é **estritamente maior que `timeline_value`** —
  pega qualquer regressão futura do plano.
- `ds4_vk_timeline_signal_host`: o no-op `value <= current` deve **logar
  alto** (`fprintf(stderr, "ds4: timeline host signal %llu <= current %llu —
  value-plan collision\n", ...)`) — hoje engole em silêncio e esconde exatamente
  a classe de bug que custou esta sessão.

### 6.3 Ajuste do branch "sem trabalho" do submit_cb

`ds4_vk_submit_cb` com CB vazio consome o grupo (`gate_take_wait`) e, no flush
(`wait=false`), **descarta o wait** (vk_setup.c:787-798) — o próximo batch com
trabalho rodaria sem o wait do grupo. Com o 6.1 os kicks consomem os grupos, mas
o branch deve passar a **não consumir** o grupo quando não for anexá-lo a batch
algum (deixar pendente para o próximo submit com trabalho; o host-wait do
`wait=true` continua cobrindo `gw`).

### 6.4 O que NÃO mudar

- Sem flags/spin-waves GPU-side (a classe de bug já aposentada em 2026-08-15
  permanece aposentada; o 6.1 é 100% timeline semaphore, driver-mediated).
- `metal_graph_encode_token_raw_swa` mantém o passo em um fluxo de comandos
  (sem split-flush sob TP) — correto e agora seguro.
- `ds4_gpu_tp_big_gate_wait` continua no-op (o submit carrega o wait — agora em
  todo caminho).

## 7. Teste de regressão (local, sem o par)

O teste existente de arrival-slots valida gates com submits intermediários. Falta
o **formato decode**: kicks encadeados sem submits. Estender o teste com:

1. sequência de N=8 gates emendados (kick→record combine→kick→…→submit final),
   cada combine = `copy/add` de `tp_in` (16 KB) para um buffer verificado;
2. exchange fn artificial com **atraso** (sleep 5–20 ms > tempo de GPU do batch)
   e conteúdo monotônico por gate (seq no payload);
3.asserção: o buffer final contém o payload do **seq de cada gate** (não do
   anterior), nos dois "ranks" (loopback de dois service threads ou o
   test_tp_rdma_bulk em loopback);
4.asserção de plano de valores: depois da run, `vkGetSemaphoreCounterValue` ==
   último sinal esperado e **nenhum log de colisão** (6.2).

Isso teria pegado 2a e 2b localmente: o bug se manifesta com qualquer atraso do
exchange maior que o tempo de GPU do batch — exatamente o que o sleep injetado
produz.

## 8. Impacto de performance esperado (o que medir pós-fix)

- O 12,5–13 t/s do run 7 **não é um número válido** — foi medido com os gates
  "de graça" (combines liam stale). Pós-fix os 86 exchanges/passos viram pontos
  de sincronização reais: custo por gate ≈ wake da service thread + par do peer +
  RTT. TCP observado: exchanges 0,1–1,8ms quando ambos presentes ⇒ projeção
  ~86×(0,3–0,8ms) ≈ 26–69ms/passo ⇒ **~9–10 t/s no TCP** (vs 8,78 solo — ganho
  marginal). Com o RC funcionando no par (pendência §9.2; ~20–60µs/exchange):
  ~12–12,5 t/s ⇒ dentro do alvo ≥1,5× do plan §6.5. **O RC deixa de ser
  perf-optional e vira requisito para o alvo de decode.**
- Otimizações posteriores (sem mudar o protocolo): poll curto de
  `vkGetSemaphoreCounterValue` (~50µs) antes do `vkWaitSemaphores` bloqueante no
  arrival (continua driver-mediated, não é flag); reduzir o custo do
  vkSignalSemaphore (o RADV ordena por valor — manter o plano enxuto do 6.1
  minimiza espera implícita).

## 9. Itens secundários encontrados nesta auditoria

1. **Stalls de ~30ms (layer 15) e ~18ms (layer 33) no líder, todo passo de
   decode** (worker log: exchanges 30,3ms/17,8ms nestas camadas em todos os
   passos; `arrival_wait=0.0` no worker ⇒ o atraso é do lado do líder). ~48ms dos
   ~87ms/passo. Com as colisões 2b ativas toda análise de timing está
   contaminada — **re-medir pós-fix**; se persistir, investigar (camada
   comprimida pesada? backpressure do ring?).
2. **Primeiro exchange do run = 43s** (trace: `exchange=43013.2ms`) — é o drain
   RDMA→TCP do primeiro big gate (pendência herdada §4 do audit anterior; o fix
   do RC `e31ec94` ainda não validado no par). Pós-fix-2a isso continua sendo o
   gargalo de startup de run.
3. **Prefill ≥ 32 tokens (row-split ATTN) tem o mesmo buraco latente** — o
   combine do ATTN (`hc_expand_split` pós `big_gate_wait` no-op) viaja no batch do
   kick seguinte. Nunca apareceu porque as validações de prefill do par foram
   com 2 tokens (sem gate de ATTN) ou com dumps (que salvam o combine, §4). O
   6.1 cobre; ao validar prefill 1024 (plan §6.5), fazer runs SEM dump.
4. **Dumps alteram o timing e mascaram bugs de ordenação** — regra para as
   próximas sessões: validação de *steps*/logits só em runs sem dump; dumps
   single-layer apenas para inspecionar valores sabendo que a camada dumpada é
   "salva" pelo synchronize (documentar isso no cabeçalho da facility).
5. **`--debug-hash` continua declarado e não implementado** (citado desde o
   handoff 16/08) — o hash cross-node por camada teria localizado o bug 2 em
   minutos (a camada 0 limpa e a 1 suja num run sem dump).

## 10. Índice de evidências desta auditoria

Tudo já persistido (nada novo foi gerado; análise sobre o acervo de
`log/evidence-fase6-2026-08-17/`):

```
dumps-worker-pair/wkd2-layer0/worker.log   trace de gates (DS4_TP_GATE_TRACE):
  - 602 gates de decode (rows=0); 587 com arrival_wait=0.0ms (GPU à frente)
  - signal_tl consecutivos dentro de cada passo (delta=1) ⇒ grupo de 86 kicks
    ⇒ colisão do plano (kick j+2 == exchange j)
  - exchanges 0,0–0,2ms típicos; 30,3ms@layer15 e 17,8ms@layer33 por passo
  - primeiro exchange 43013ms (drain RDMA→TCP)
ds4.c:30864-30916   decode step: 1 begin/end_commands, 43 camadas sem flush
ds4.c:27665          split-flush desligado sob TP ( correto; mantém 1 fluxo)
ds4.c:23608/25107    kick(ATTN)/kick(FFN) por camada; combines gravados na sequência
ds4.c:35063-35072    prefill: begin/end_commands POR CAMADA (por que o prefill é limpo)
ds4.c:28173          DS4_TP_PREFILL_SPLIT_MIN=32 (gate de ATTN só em chunks ≥32)
vulkan/vk_setup.c:705-741  ds4_vk_gate_kick: submit signal-only, SEM wait (2a)
vulkan/vk_setup.c:684-696  plano de valores "n≤2" comentado (2b)
vulkan/vk_setup.c:758-765  gate_take_wait — só consumido por submit_cb
vulkan/vk_setup.c:810-874  submit_cb anexa o wait (único caminho coberto hoje)
vulkan/vk_setup.c:1023-1030 ds4_vk_timeline_signal_host: no-op silencioso (2b)
ds4_vulkan.c:474-480      o comentário de design que o decode viola
```

## 11. Receita de validação no par (pós-fix, sem dumps)

```bash
# líder (harness, TCP puro para isolar; depois repetir com RDMA+RC):
DS4_TP_TRANSPORT_HARNESS=tcp /tmp/logits_dump ds4flash.gguf 8 /tmp/pair-steps.txt leader 60
# worker (CLI, binário NOVO nos 2 nós — conferir md5):
DS4_TP_GATE_TRACE=1 ./ds4 --cuda --role worker --coordinator 10.10.10.1 50052 \
  --tensor-parallel --transport tcp --tp-expert-percent 60 -m ds4flash.gguf -c 512

diff <(awk '{print $1,$2,$3,$4}' log/solo-steps-2026-08-16.txt) \
     <(awk '{print $1,$2,$3,$4}' /tmp/pair-steps.txt)
```

Critérios de fechamento do bug 2:
1. steps 0–7: **tokens idênticos ao solo**; mean |Δlogit| ≲ 1e-2 (drift
   local-golden; flips só em empates reais);
2. trace: `arrival_wait` > 0 na maioria dos gates (a GPU agora espera) e
   `signal_tl` com o padrão X+2/X+1 do §6.1 — nunca consecutivos puros;
3. nenhum log de colisão (§6.2);
4. um dump single-layer da camada 1 **depois** da validação dos steps (só para
   registrar hc_attn_pre_comb L≈solo≈W ≤ drift);
5. medir t/s decode (TCP e RDMA) — atualizar o registro do run 7 como inválido.

---

Fim da auditoria. O bug 1 (lane-write) permanece fechado (commit `2e4a03c`); o
bug 2 deixa de ter "causa aberta": são os bugs 2a/2b acima, com fix proposto no
§6, teste de regressão no §7 e receita de validação no §11.
