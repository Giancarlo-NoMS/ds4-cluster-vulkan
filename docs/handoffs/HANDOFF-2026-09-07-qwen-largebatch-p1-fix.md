# HANDOFF — 2026-09-07 — Qwen large-batch P1: estabilidade promovida, throughput reprovado

Doc path: `docs/handoffs/HANDOFF-2026-09-07-qwen-largebatch-p1-fix.md`
Continues: `docs/handoffs/HANDOFF-2026-09-07-qwen-largebatch-fullchunk-stability.md` (sessão 1)

> Estado atual (sessão de continuação): **estabilidade promovida; throughput
> ainda reprovado/em revisão**. O diagnóstico e os gates finais estão nas
> §§10–11; as seções anteriores preservam o snapshot histórico, inclusive a
> leitura de throughput que a perícia posterior invalidou.

## 0. Veredito da sessão anterior: BLOCKED (histórico)

P1 dividiu-se em **dois bugs distintos**:

- **Bug A — VM fault silencioso no batch 2048: CAUSA RAIZ PROVADA e CORRIGIDA.**
  Free-durante-record no overflow da lista retired (limite fixo 64) + ~2000
  regrows do scratch top-k por batch-2048 → BDA pendente em CB aberto →
  GPUVM write permission fault determinístico. Prova: VA da vítima
  (`0x800d37d40000`) **idêntico** ao VA liberado pelo overflow na mesma run.
  Fix validado: **zero faults em ~15 batches-2048 pós-fix** (antes: 100%).
- **Bug B — hang (ring timeout, sem fault) em continuação @pos2048 após
  batch-2048 mono: NÃO corrigido, mecanismo desconhecido.** Estreitado a:
  predecessor batch mono-CB com ≳322k dispatches (1024 ou 2048 linhas) +
  continuação qualquer @pos≥2048 trava; predecessor ≤161k-disp (512) ou
  batch-1 segmentado → continuação funciona. ~20 runs pós-fix convergem.
  Exige 1–2 runs (D6/D4 abaixo) + revalidação.

Por isso: **seg4 NÃO promovido**. Nada de TP-EP / DeepSeek / WMMA / seg1
(todos intocados/congelados, como exigido).

## 1. Bug A — root cause (provado)

### 1.1 Mecanismo
`ds4_gpu_indexer_topk_tensor` (só chamado pelo select QSA, `n_tokens=1`
por token) regrow o scratch `g_topk_scratch` a **cada token**
(`need = 8·n_kv` estritamente crescente): ~2048 regrows por batch-2048
na camada QSA-3 (primeira QSA). Cada regrow = `retire(old)` + `alloc(new)`.
A lista retired tinha teto fixo `DS4_VK_RETIRED_MAX=64`; do 65º em diante
caía no ramo `wait + ds4_gpu_tensor_free(t)` **no meio da gravação**
(CB aberto, sem submit). O wait é no-op (nada submetido ainda) e o free
destrói buffer cujos BDAs já estão gravados no CB aberto → write
selvagem com VA determinístico (mesma sequência alloc/free toda run).

### 1.2 Prova (7 linhas convergentes)
1. VA da vítima == VA liberado pelo overflow **na mesma run, 64 bits
   exatos**: `retire_overflow ... va=0xffff800d37d40000` ×1983 no log vs
   dmesg `0x0000800d37d40000` (run seg1 anterior) e VA `0x800d38780000`
   == span 0x4000 do end-map. (`/tmp/p1_ovf.log`, dmesg).
2. Single-2048 mono **falta em silêncio**: exit 0, 28.18 tok/s, MAS dmesg
   mostra o fault durante o batch (`/tmp/p1_single2048.*`, dmesg t=37710).
   O sinal da timeline dispara mesmo com a wave morta → wait OK → tudo
   "passa". **Todos os "single-2048 limpos" anteriores estavam falhando
   em silêncio.** Veredito de estabilidade SOMENTE via dmesg, nunca exit code.
3. Skip-QSA (0x08) → limpo (sem chamadas topk → sem regrows).
   Skip-GDN/MoE/PLE → ainda falta (topk continua).
4. `P1_LAYERS=3` (sem QSA) limpo; `P1_LAYERS=4` (inclui 1ª QSA) falta.
5. Contador: `retired_drain count=2047` pós-fix confirma o volume.
6. Mono e seg4 falham pré-fix (boundaries não drenam retired) — consistente.
7. Produção (128) sobrevive por sorte de reuso de VA (mesmo caminho de
   overflow! 128 regrows/batch > 64). **Produção pré-fix tinha o mesmo
   hazard latente** — o fix a protege também.

### 1.3 O fix (mínimo, só-lifetime, semântica intacta) — `ds4_vulkan.c`
- `g_retired` virou array **ilimitado** (realloc; em OOM de host: leak +
  log, nunca free — GPU safety > KBs de host).
- Ramo `wait+free` do overflow **deletado**: retire nunca libera/nunca espera.
- Todos os `ds4_gpu_tensor_free` de crescimento mid-record viraram
  `ds4_vk_retire_tensor`: MoE counts/offsets/entries/entry_of/down_slots
  (5 sítios ~4710–4854), GDN core/qkdot (~6170/6179), argmax ×2
  (~6759/6823), rms_fold (~6653), flash_scratch (~6873).
  (Topk/router/flash_kv_f16/rows já usavam retire.)
- `ds4_vk_retired_drain()` adicionado ao `ds4_gpu_synchronize` (2 ramos) e
  ao `ds4_gpu_cleanup` (+ `free(g_retired)`).
- Intencionalmente NÃO mexidos (DeepSeek congelado): `g_moe_rl_*` DS4F
  (~9677–9702) e `g_attn_mask_scratch` dsv4 (~10827) — mesmo padrão, ficam
  como risco conhecido fora do escopo.
- Locais: `ds4_vulkan.c:604` (comentário P1 FIX), retire ~626,
  drain ~640, synchronize ~2462/2469, cleanup ~878.

### 1.4 Validação inicialmente registrada (interpretação posteriormente invalidada)
- Os CSVs de `p1_fix1` e `p1_seg4single` registraram `27.37` e `27.56
  tok/s`, respectivamente, e foram originalmente tratados como “zero
  faults” porque o processo terminou com `rc=0`.
- A perícia posterior do journal do kernel mostrou que esse critério era
  insuficiente: o run exato de `p1_seg4single` terminou às 22:35:43, depois
  de um `amdgpu ... page fault` às 22:34:50 e com `ring gfx timeout`/reset no
  mesmo instante de término. Portanto, **27.56 não é uma medição válida**.
  O `p1_single2048` de `28.18` tem a mesma sequência: page fault às 22:20:45
  e timeout/reset às 22:21:35.
- `p1_fix1` contém `retired_drain count=2047`, evidência de que o lifetime
  fix foi exercitado, mas o CSV `27.37` também não é autoridade de
  performance: a sessão antiga tem timeouts de GPU nas execuções vizinhas e
  não há vínculo independente de PID/timestamp que prove aquele resultado
  como uma execução completa. A validação confiável do fix é a estabilidade
  pós-reboot documentada nas §§10–11, não o número de tok/s antigo.
- Pré-fix esses mesmos runs falhavam 4/4 (VA 0x7b7/0x380/0x2b6c). A correção
  abaixo elimina o free prematuro; ela não autoriza reaproveitar o throughput
  produzido pelo workload que já havia falhado.

## 2. Bug B — hang em continuação (ABERTO, estreitado)

### 2.1 Fenômeno (tudo pós-fix, dmesg-limpo, hang=ring gfx timeout sem fault)
Matriz decisiva (batch-1 × batch-2, prompt 2051 = 2048+3 salvo nota):

| batch-1 | batch-2 | resultado |
|---|---|---|
| mono-2048 | mono full/empty/HC-only/L3-prefix/suffix/tail-skip | **HANG** sempre (p1_fix2051, p1_r1–r6, p1_lay24/12/6/3post, p1_suf3, p1_monoseg) |
| mono-2048 | seg-nosync / seg+SYNC+waits / pool-reset / all-barriers=0 | **HANG** (waits NÃO salvam) |
| seg4-2048 | mono (3 rows) | **WORK** 2051/2051, "We" (p1_segnosync) |
| seg4/seg2-2048 | seg+SYNC | **WORK** (p1_sync, p1_empty2sync) |
| mono-1024 ×2 | 3@2048 | **HANG**, sem fault (T5 `/tmp/p1_t5.*`) |
| mono-512 ×4 | 3@2048 | **WORK** 2051/2051, "We", zero faults (T4 `/tmp/p1_t4.*`) |
| (nenhum) lone-3 | — | **WORK** (p1_lone3) |

Regra que cobre TUDO: **hang ⟺ (predecessor mono-CB com ≳322k dispatches
i.e. ≥1024 linhas) E (continuação @pos≥2048)**. Tamanho da continuação
irrelevante (3 e 149 travam). 512-mono (∼161k disp) é seguro. Produção
(128) é segura.

### 2.2 O que foi ELIMINADO (com prova)
- Conteúdo/values do batch-2: E2-batch-2 (só embed+HC, sem tail) trava;
  lone-3 idêntico funciona. Tail (R2 0x20) inocente. GDN/MoE/QSA/PLE
  (R3–R6 0x01/0x06/0x08/0x10) inocentes como *necessários*.
- Overlap host↔GPU: mono não tem overlap e trava.
- Waits/drains/pending: F1 (waits) trava; drains verificados pós-wait.
- Nobarrier races: tudo `=0` e trava (p1_nobar).
- Pool de comandos: `RESET_POOL` dispara 2× e trava (p1_poolreset).
- Timeline: monótona (GATE_TRACE 27→34), sem host-signal no fluxo Qwen,
  TS query pool gated-off, short-circuit correto.
- Slicer de batches: trivialmente correto (`prompt->v+i`, `n_tokens`).
- Queda de CB no meio: `cb_has_work` setado por todos os dispatch paths.

### 2.3 Interpretação atual (hipótese de trabalho, NÃO provada)
CB monolítico gigante (644k disp / ~100MB+ CS num submit) deixa a fila
CP/anel em estado que trava o próximo submit — silencioso (sem fault,
wait do batch-1 OK, timing normal 62–64s). 322k também trava; 161k não;
12×54k não. Candidato: bug RADV CP/anel/IB-chain após CS gigante, ou
residência/evicção de BO. **Alternativa ainda viva**: divergência de
VALORES batch-1 mono vs seg (race? — mas nobarrier=0 trava igual...).
Experimentos D1–D4 abaixo decidem.

### 2.4 Restrição importante do harness (lição aprendida)
`P1_BISECT`/`P1_LAYERS` pré-pos-gate afetavam TODOS os batches (inclusive
batch-1) — runs E2, LAYERS=3/4 pré-fix estão **invalidados** como evidência
de batch-2 (batch-1 não era full). Só valem runs com gate `pos>0`
(implementado: `p1_cont`, `g_p1_qsa_sub_armed`, `p1_start_layer`).
`QWEN_BATCH_ABORT` vaza do `#undef` no early-return 0x20 (benigno; limpar
na promoção).

## 3. Inventário do código (sessão atual; árvore já estava dirty antes)

`ds4.c`:
- Allowlist: `SEGMENT_ALL`, `P1_BISECT/LAYERS/LAYERS_START/QSA_SUB`,
  `SEGMENT_SYNC/POSMIN`, `RESET_POOL`, `ALLOC_TAG` (~52976–52992).
- `g_p1_qsa_sub/armed/init` (~61392) + guarda select (~61782).
- `extern ds4_vk_pending_depth/reset_cmd_pool` (~62593).
- `seg_init(pos)` + bloco POSMIN (~62675), boundary SYNC (~62702).
- `RESET_POOL` no início do eval_batch (~62864).
- VA_MAP start/end (~62847, ~63145).
- Parse BISECT/LAYERS(+pos-gate)/LAYERS_START (~62917), loop
  `p1_start_layer→p1_n_layer`, skips 0x01/0x02/0x04/0x08/0x10/0x20/0x40
  (HC nos 4 pontos), early-return 0x20 (~63083).
`ds4_vulkan.c`: FIX (§1.3) + `alloc_tag` (~616) + 8 call-sites + drain
  no synchronize/cleanup.
`vulkan/vk_setup.{c,h}`: `ds4_vk_reset_cmd_pool` (~849 / :114).
REMOVER antes da promoção (só-diagnóstico): POSMIN/SYNC/ALL/P1_*/RESET_POOL/
  ALLOC_TAG/VA_MAP-end; reverter assinatura seg_init; MANTER: fix,
  SEGMENTED/TOKENS/VERBOSE.

## 4. Env knobs (referência rápida)
- `FULLCHUNK=1|512|1024|2048` + `FULLCHUNK_CHUNK=N` — tamanho do batch.
- `SEGMENTED=4` (+`TOKENS`, `VERBOSE`) — veículo de promoção.
- `P1_BISECT=0x01|02|04|08|10|20|40` (GDN|rMoE|sMoE|QSA|PLE|tail|HC),
  `P1_LAYERS=N`, `P1_LAYERS_START=N`, `P1_QSA_SUB=select` — só batches pos>0.
- `SEGMENT_ALL=1` (ignora guarda 128), `SEGMENT_POSMIN=N`,
  `SEGMENT_SYNC=1` (wait por boundary), `RESET_POOL=1`, `ALLOC_TAG=1`,
  `VA_MAP=1|end`, `DS4_VK_TIME_SUBMIT=1`, `DS4_TP_GATE_TRACE=1`.
- Build: `make vulkan -j16` (~2–4 min incremental ds4.c).
- Modelo: `~/ai_models/Qwen3.8-Flash-Next/...00001-of-00003.gguf` (3 shards).
  Prompts: `/tmp/parity_prompt2049.txt` (2051 tok), `/tmp/parity_prompt2k.txt`
  (2197), `/tmp/prefill_prompt.txt` (bench), `/tmp/p2040.txt` (2046 1-batch).
- Veredito de fault: `N0=$(dmesg|grep -c "page fault")` antes/depois
  (NUNCA exit code — fault silencioso!). Hang = `ring gfx timeout` + exit 1.
- Custo: ~4–6 min/run (load 73GB + prefill 2048).

## 5. Logs-chave em /tmp
Bug A: `p1_repro.*` (fault original VA 0x7b7), `p1_ovf.*` (1983 overflows +
  VA match — A PROVA), `p1_single2048.*` (fault silencioso exit-0),
  `p1_vamap*.`, `p1_bisect_{moe,gdn,qsa,qsa2,ple}.*`, `p1_lay3/4.*`,
  `p1_fix1.*` e `p1_seg4single.*` (CSV antigo de 27.37/27.56,
  **throughput posteriormente invalidado; ver §11**).
Bug B: `p1_fix2051.*` (hang mono), `p1_segnosync.*` (seg4→mono WORK),
  `p1_2197post.*` (149 rows hang), `p1_fc1024.*` (hang sem fault),
  `p1_sync.*` (seg+sync WORK), `p1_monoseg.*`, `p1_f1.*`, `p1_r1..r6.*`,
  `p1_lay{6,12,24}.*`, `p1_lay3post.*`, `p1_suf3.*`, `p1_empty2{,sync}.*`,
  `p1_nobar.*`, `p1_poolreset.*`, `p1_timesubmit.*` (wait batch-1 = 64s),
  `p1_gatetrace.*` (sinais 27→34 monótonos), `p1_lone3.*` (WORK),
  `p1_t4.*` (FC512+2051 WORK), `p1_t5.*` (FC1024+2051 HANG batch-3),
  `p1_lay4post.*`, `dump2046_mono.json` (VACUOSO — zeros, path fused).

## 6. Gates de promoção (snapshot histórico; superseded pela §10)
- [x] Bug A corrigido + validado (zero faults, ~15 batches-2048).
- [ ] Ganho de 27–28 tok/s validado — **invalidado pela perícia do kernel;
  os runs rápidos tinham page fault/reset silencioso (ver §11)**.
- [ ] 5-run intercalado pós-fix (números antigos são pré-fix).
- [ ] Paridade logits/greedy pós-fix (dumps 600-tok são pré-fix; dump-2046
  vazio — resolver path fused ou usar -n 8 greedy @≤2048).
- [ ] Bug B resolvido (bloqueador: trava todo prompt >2048 em mono).
- [ ] Validação multi-batch seg4 (2051/2197/4096, TODO — seg4 nunca foi
  validado multi-batch! p1_segnosync usou batch-2 mono).
- [ ] Smoke DeepSeek pós-fix (`ds4flash.gguf` symlink existe).
- [ ] Strip do harness P1-only.
- [ ] Decode regression (coberto incidentalmente pelos -n 1 "We").

## 7. Próximos passos ordenados (histórico; executados na continuação)
1. **D6**: `P1_QSA_SUB=select` pos-gated em batch-2 (3 rows @2048,
   mono-batch-1): se WORK → select/topk do batch-2 trava (n_kv=2049!,
   `n_blocks=513`, last-block 1 elem); ler `vk_qwen_qsa_select.comp` +
   merge bounds p/ esse edge. Se HANG → select inocente no batch-2.
2. **D4**: seg4 + 4096 (2048+2048 ambos seg): se WORK → seg4 validado p/
   o caso real (e Bug B é mono-only → promoção seg4 viável com mono
   quarentenado). Se HANG → Bug B atinge seg também em 2048+2048.
3. **D3**: seg4 + 2197 (batch-2 149 rows seg): fecha validação seg4
   multi-batch de tamanho médio.
4. **D1**: produção cap128 + 2197 pós-fix (sanity; esperado WORK).
5. Se D6 apontar select/topk @n_kv>2048: auditar `vk_topk_block/merge`
   para `n_comp=2049, top_k=2049` (padding do último bloco, `len0/len1`
   clipping vs `ne0`, merge `nm`, scratch `need` vs bounds) e o kernel
   `attention_indexed_online_gqa2` com `n_selected=2049`.
6. Re-5-run + paridade pós-fix → promoção seg4 (default) + mono
   quarentenado + strip harness + handoff final PROMOTED.
7. NÃO fazer (congelado): seg1, TP-EP/RDMA, WMMA, kernels MoE novos,
   paths DeepSeek (fora `attn_mask`/DS4F-moe já isolados).

## 8. Retomada (quickstart histórico pós-reboot)

- Logs de evidência: `/tmp` é tmpfs (apagado no reboot). Os 58 arquivos
  decisivos foram copiados para `/home/terminator/ds4-p1-logs/` (disco,
  6.6MB). Referências a `/tmp/p1_*` neste doc correspondem a nomes
  idênticos lá. dmesg NÃO sobrevive ao reboot — usar sempre delta
  antes/depois (`N0=$(dmesg|grep -c "page fault")`).
- Árvore: binário `./ds4` está atualizado com o fonte (último build pós
  `SEGMENT_POSMIN`+`P1_LAYERS_START`+HC-0x40). Se houver dúvida:
  `make vulkan -j16` (~2–4 min). `git status` mostra a árvore dirty
  (pré-existente + mudanças desta sessão; o fix está em `ds4_vulkan.c`,
  harness em `ds4.c`/`vulkan/vk_setup.*` — ver §3).
- GPU: 780M recupera sozinha (ring reset OK em todos os hangs); nenhum
  reboot foi necessário. Modelo em
  `~/ai_models/Qwen3.8-Flash-Next/...00001-of-00003.gguf`.
- ATENÇÃO: `/tmp/*.txt` de prompts TAMBÉM somem no reboot — usar as
  cópias em `ds4-p1-logs/` (`parity_prompt2049/2k/600/1100.txt`,
  `prefill_prompt.txt`, `p2040.txt`, `p3.txt`); apontar `--prompt-file`
  para lá (ou recopiar p/ /tmp). `M=` abaixo = modelo Qwen3.8 §4.
- Primeiros runs de amanhã (cada ~4–6 min):
  1. D6: `FULLCHUNK=1 CHUNK=2048 P1_QSA_SUB=select ./ds4 -m $M \
     --prompt-file ds4-p1-logs/parity_prompt2049.txt -n 1 --temp 0`
     (select-skip SÓ no batch-2, pos-gated; batch-1 full). WORK → culpa
     é select/topk do batch-2 @n_kv 2049–2051; HANG → inocente.
  2. D4: `SEGMENTED=4` (sem resto do harness) + prompt 4096
     (2048+2048, ambos seg) — prompt ainda NÃO existe: concatenar
     `parity_prompt2049.txt` + `parity_prompt2k.txt`, aparar e conferir
     com `--dump-tokens | grep -c .` (rápido, sem GPU) até total ≤4096.
  3. D3: `SEGMENTED=4` + 2197 (batch-2 149 rows, seg ativo).

## 9. Notas de risco abertas no snapshot anterior
- Paridade CPU×GPU em prefill-2048 nunca foi feita (só GPU×GPU e formas
  pequenas); após Bug B, revalidar numerics em 2048 é obrigatório —
  outputs de batch-1 mono podem ter corrupção silenciosa pré-fix.
- `ds4_gpu_synchronize` agora drena retired: correto (pós-wait), mas é
  mudança em path compartilhado — smoke DeepSeek cobre.
- Retire ilimitado: teto por batch ≈ regrows (2048 × ~16KB ≈ 16MB
  transitório, liberado no fim do batch). Sem leak (drain em
  end/sync/cleanup cobrem todos os fluxos Qwen).
- dmesg é ring: usar sempre delta antes/depois; contador atual ~55-57.
- Box: 16 CPU, 91GB RAM, 780M; load ~7 observado (outros usuários?);
  cada run ~4-6 min; GPU reseta sozinha (ring reset OK, sem reboot).

## 10. Continuação (2026-09-07, sessão atual) — estabilidade promovida; desempenho reprovado

Esta seção supersede os veredictos provisórios `BLOCKED` das seções 0, 6 e
7 **somente quanto à estabilidade/correção do lifetime**. O histórico dos
experimentos permanece acima; a interpretação antiga de throughput é
explicitamente corrigida na §11.

### 10.1 O incidente e o diagnóstico

- O evento de vídeo foi um `ring gfx_0.0.0 timeout` às 10:23:52, seguido de
  coredump e `ring reset succeeded`. Ele coincide com a continuação após um
  CB Qwen mono gigante (Bug B): o aplicativo podia terminar, mas a GPU ficava
  presa no próximo submit.
- Às 10:54:10 apareceram dois `*ERROR* Not enough memory for command
  submission!`, junto com a limpeza de VM de Xorg/xfwm4. Não houve OOM killer
  nem novo page fault; o padrão é pressão transitória de TTM/GTT durante a
  substituição imediata de um processo que acabara de manter uma arena grande.
- O teardown agora espera `vkDeviceWaitIdle()` antes de destruir os últimos
  objetos Vulkan. Depois disso, nenhum dos dez runs intercalados nem os
  estresses de 2.197 e 4.290 tokens gerou novo timeout, page fault ou ENOMEM.
- O amdgpu ainda imprime `VM memory stats ... is non-zero when fini` ao sair.
  Isso também aparece em todos os runs antigos (inclusive `ds4-bench`) e,
  isoladamente, é a mensagem de contabilidade tardia do driver: nos runs
  atuais GTT/VRAM voltam ao nível basal e não há erro de execução associado.

### 10.2 Estado promovido do código

- `ds4_vulkan.c`: scratch antigo nunca é liberado enquanto o CB que contém
  seus BDA estiver aberto; a lista de retired é ilimitada e só drena após
  wait confirmado (`ds4_vk_retired_drain`). Isso elimina o GPUVM fault
  silencioso do overflow de 64 entradas.
- `ds4.c`: para Qwen single-node com batch físico acima de 128, a
  segmentação de quatro camadas é o default. Cada fronteira faz submit sem
  wait e reabre um CB; o batch lógico, os tensores e a ordem de dependências
  permanecem intactos. `<=128` mantém o caminho de produção original.
- O mono grande continua disponível somente como escape explícito de
  diagnóstico (`DS4_QWEN_LARGE_BATCH_SEGMENTED=0`); não é o caminho promovido.
  Os knobs e reset de command-pool exclusivos da bisecção P1 foram removidos.
- `vulkan/vk_setup.c`: shutdown com `vkDeviceWaitIdle` antes da destruição
  de timeline/cache/pool/device reduz a janela de dupla residência entre
  processos.

### 10.3 Gates concluídos

| gate | resultado pós-fix/promoção |
|---|---|
| build | `make vulkan -j16` passou; `git diff --check` limpo nos arquivos tocados |
| estabilidade | 5 pares base/seg4 intercalados: 10/10 `rc=0`, deltas de page fault/ring timeout/submit ENOMEM todos zero |
| batch 2.048 | 12 CBs, `644133` dispatches e `570021` barriers; `rc=0`, zero deltas |
| produção cap128 + 2.197 | `rc=0`, greedy `We`, zero deltas (`p1_d1_cap128_2197.log`) |
| seg4 + 2.197 | ambos os batches segmentados, `rc=0`, greedy `We`, zero deltas (`p1_d3_seg4_2197.log`) |
| seg4 + 4.149 | duas continuações de 2.048, `rc=0`, greedy `We`, zero deltas (`p1_d4_seg4_4096.log`) |
| seg4 + 4.290 real | batches `2048 + 2048 + 194`, 12 CBs em cada, processamento `4290/4290`, `rc=0`, deltas `0/0/0` (`/tmp/ds4-p1-postpromo-4290.log`) |
| smoke DeepSeek | `ds4flash.gguf`, `rc=0`, sem page fault/ring timeout/submit ENOMEM novo |
| GPU greedy | cap128 e batch segmentado produziram exatamente a mesma sequência curta (`! We’ve noticed that you haven’t`); dumps Vulkan concluídos sem fault |
| paridade Vulkan isolada | gate Qwen Q8_0 `320→10240`: 20 checks, 0 falhas, após relink final do harness |
| throughput válido | **reprovado**: os números antigos de 27–28 tok/s vieram de runs com page fault/reset; os runs pós-fix limpos medem ~13.8–14.0 tok/s |
| saúde do armazenamento | **bloqueador secundário**: BTRFS registrou `corruption_errs=174`, incluindo os shards Qwen atuais; reparar/verificar antes de nova autoridade de performance |

A suíte Vulkan completa não foi executada: o guard pós-incidente a bloqueou
deliberadamente (`rc=2`) antes dos checks, conforme `AUDIT §24.4`; o gate
isolado acima é o modo seguro suportado para esta máquina.

O comparativo `--cpu` versus Vulkan continua numericamente diferente para o
modelo Q2 (o primeiro/segundo logit está muito próximo e a quantização/fusão
dos caminhos é diferente). Isso é uma divergência de referência CPU×GPU já
existente, não uma mudança desta correção P1: nenhum caminho CPU foi tocado.
O contrato promovido é o executor GPU Vulkan; a equivalência relevante para
esta promoção — GPU cap128/segmentado e continuidades multi-batch — está
estável.

### 10.4 Veredicto operacional (estabilidade)

**PROMOVIDA a estabilidade do caminho padrão; desempenho ainda não
promovido.** O lote grande Qwen não usa mais o CB mono que travava o RADV,
o scratch não é liberado prematuramente, e o caso de 4.290 tokens
atravessando duas fronteiras foi executado até o fim. Não há evidência de
crash de vídeo, page fault novo ou OOM funcional nos runs pós-fix. Isso prova
que o código está estável; não prova o ganho de throughput de 27–28 tok/s.

## 11. Correção crítica do throughput — o ganho de ~100% era um fault silencioso

Esta seção corrige a conclusão de throughput do handoff anterior
`HANDOFF-2026-09-07-qwen-largebatch-fullchunk-stability.md` (em especial as
afirmações das §§1, 17 e 18 daquele documento). O ganho de `14.05 → 27.52
tok/s` não desapareceu de uma implementação correta: **ele nunca foi uma
medição válida de execução completa**.

### 11.1 A evidência que invalida os 27–28 tok/s

- `p1_single2048.csv` registrou `28.18 tok/s`, mas o journal do kernel mostra
  `amdgpu ... page fault` às 22:20:45 e `ring gfx_0.0.0 timeout` com
  coredump/reset às 22:21:35, exatamente no fim do run.
- `p1_seg4single.csv` registrou `27.56 tok/s`; esse run terminou às 22:35:43,
  depois de outro `amdgpu ... page fault` às 22:34:50 e com timeout/reset no
  mesmo instante de término.
- `p1_ovf.log` registra literalmente `retire_overflow ... freeing ...
  (open-CB references to this VA dangle!)` até `#1983`; o page fault/reset
  ocorre logo depois. Isso é a reprodução direta do bug de lifetime, não
  uma oscilação de clock ou uma diferença de prompt.
- O mesmo padrão aparece em outras execuções antigas. O CSV e `rc=0` não
  eram um detector de sucesso: o fault podia deixar a timeline/sincronização
  parecer concluída enquanto o ring havia abortado/resetado trabalho. O
  benchmark então dividia os tokens pelo tempo de um workload incompleto,
  criando o throughput artificialmente alto.

### 11.2 Por que o fix “removeu” o ganho

O overflow de `g_retired` liberava o scratch top-k enquanto o command buffer
estava aberto e ainda continha os BDAs desse scratch. O GPUVM podia falhar ao
escrever na VA já liberada. O fix passou a manter esses buffers até um wait
confirmado (`retired_drain`), portanto a GPU precisa executar todas as
operações e o relógio passa a medir o trabalho real. O efeito observado —
`27–28` antes, `13–14` depois — é a troca de uma medição de trabalho abortado
por uma medição estável de trabalho completo; não é uma regressão comprovada
de um kernel correto.

### 11.3 Medição válida atual

Os cinco pares A/B intercalados pós-fix foram limpos no kernel e terminaram
com `rc=0`:

| caminho | prefill médio | desvio | resultado |
|---|---:|---:|---|
| base/cap128 | **14.000 tok/s** | 0.026 | estável |
| seg4 | **13.824 tok/s** | 0.039 | estável, ~1.26% abaixo da base |

Base e seg4 executaram o mesmo trabalho físico (`644133` dispatches e
`570021` barriers por batch de 2.048); seg4 usou 12 CBs e o batch de 4.290
processou `2048 + 2048 + 194` até `4290/4290`. Logo, segmentação é hoje o
veículo de estabilidade/continuação, não uma otimização de throughput.

Conclusão para uso real: **não assumir 27–28 tok/s**. Para este caminho e
este workload, a expectativa medida e defensável é aproximadamente **13–14
tok/s** (cerca de 14 tok/s no batch de 2.048). O gate de desempenho fica
reprovado até existir uma nova otimização segura, medida com o kernel limpo
e com verificação de faults/timeouts durante e depois de cada run.

### 11.4 Bloqueador secundário de ambiente

Durante a continuação, o BTRFS de `/home` também registrou corrupção nos
shards Qwen atuais: `corruption_errs` passou de `171` no mount para `174`,
com falhas de checksum nos inodes dos shards 2 e 3. Isso é um alerta sério
de armazenamento e impede tratar medições futuras como autoridade antes de
recopiar/verificar os shards e repetir o benchmark em armazenamento limpo.
Não é a explicação dos antigos 27–28 tok/s — os page faults/reset desses runs
já estão comprovados no boot anterior —, mas é um risco independente para
correção, estabilidade e desempenho atual.

### 11.5 Gates finais

- [x] Lifetime do scratch corrigido e estabilidade pós-fix demonstrada.
- [x] Runs atuais sem page fault, ring timeout ou ENOMEM novo.
- [ ] Throughput real de 27–28 tok/s — **não validado; antiga evidência
  invalidada**.
- [ ] Saúde do armazenamento — **BTRFS ainda com `corruption_errs=174`**.
- [ ] Nova otimização de desempenho segura, após reparar/verificar o modelo.
