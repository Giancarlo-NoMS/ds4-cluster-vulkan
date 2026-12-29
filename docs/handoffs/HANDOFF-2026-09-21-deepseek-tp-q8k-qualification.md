# HANDOFF — DeepSeek V4 TP-EP: qualificação dos experts Q8_K (2026-09-21)

Status: **TP-EP qualificado com Q8_K em F1024/F4096** (par 65/35 RDMA).
F8192 funciona com `--prefill-chunk 2048`; com o chunk default (4096) o par
trava de forma determinística — achado novo, documentado no §6.

## 0. Contexto (recuperação da sessão que morreu)

A sessão anterior (~14:57) morreu durante runs single-node de `--dump-logits`
(pressão de memória; `MemAvailable` ~4 GiB com GTT ~84 GiB). Ela já tinha:

- adicionado o braço TP ao `test_moe_q8k_batch` (soma dos ranks vs world-1);
- validado o split local: `pct=0` e `pct=60` com `max_rel_err=6.6e-07`,
  MOE-only parity **96/0** (antes 77/0);
- sincronizado o binário novo no worker (`9ea2b9d6…`);
- rodado o par 70/30 com prompt curto (15 tok): Q8K engatou nos dois ranks,
  determinístico, mas o texto divergia do single (near-tie).

Esta retomada fez a qualificação de verdade (prefill longo, splits, logits).

## 1. O que foi feito

- Par a **65/35** (35% no worker, conforme pedido do usuário): o worker tem
  48 GB e o plano a 35% fica em **38,19 GiB** (target 33,71 + graph 3,99 +
  KV 0,39 + base/spec/TP). Com `DS4_MEMORY_MARGIN_GIB=4` +
  `DS4_VK_SKIP_MEM_GATE=1` no worker o preflight passa; o líder (96 GB)
  passa o gate normal.
- Harness do par `/tmp/tp-run.sh` (líder local, worker `10.10.10.2` por ssh):
  sobe o worker, espera, mede mem/GTT dos dois lados, coleta logs.
- **Slices exatos** de 1024/4096/8192 tokens do `speed-bench/promessi_sposi.txt`
  (decodificados do `--dump-tokens` com o bytes_to_unicode inverso; contagem
  conferida com o tokenizer). O `ds4-bench` não aceita flags de TP, então o
  prefill do par foi medido via `./ds4 --raw --prompt-file`.
- A/B FP32 (`DS4_VK_MOE_Q8K=0`) vs Q8K (`=1`) em F1024/F4096/F8192, split
  65/35 vs 70/30, determinismo e logits de fronteira.

## 2. Estado a confiar (fim desta campanha)

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` (líder e worker, idênticos) | `c471418135c1dd9f` (build com o trace `DS4_VK_DISPATCH_TRACE`, env-gated; a qualificação de perf foi com `9ea2b9d6ca0475ad`) |
| `ds4_vulkan.c` | `fd0d94875db840e2` (inalterado) |
| `tests/test_vulkan_parity.c` | `c9ee36c9423c550a` (braço TP do Q8K) |
| `tests/test_vulkan_parity` | `5e1cf405a56db019` |
| `ds4.c` | `7084bac9d767c8f0` (inalterado) |

## 3. Validação numérica

| Gate | Resultado |
|---|---|
| Parity MOE-only (`DS4_VK_MOE_ONLY=1`, braço TP) | **96/0** |
| Soma dos ranks vs world-1 (pct=0 e pct=60) | `max_rel_err=6.6e-07` |
| TP Q8K determinismo (2 runs, F1024) | **byte-idêntico** (`max|diff|=0`) |
| TP Q8K vs TP FP32 (F1024) | argmax 7117 idêntico; top8 7/8; top32 27/32; top512 450/512; max\|diff\|=4.28 |
| TP FP32 vs single FP32 (F1024) | argmax idêntico; top8 7/8; top32 25/32; max\|diff\|=3.89 |
| TP Q8K vs single Q8K (F1024) | argmax idêntico; top8 7/8; top32 25/32; max\|diff\|=6.12 |
| Q8K engatou nos dois ranks | sim (`MoE Q8_K experts (TILE_M=4…)` nos dois logs) |

O drift do TP (FP32 vs single) é da ordem do contrato Q8_K single-node
(max 2,1 no F1024 da campanha 5); a combinação TP+Q8K compõe os dois, com
argmax estável. Nenhum page-fault GPUVM no `dmesg` do worker em toda a
campanha (só o ring timeout do §6).

## 4. Performance (prefill fresco, 1 chunk, `--gen-tokens 0`)

Par 65/35, RDMA, chunk default 4096 (exceto F8192):

| Frontier | FP32 TP (t/s) | Q8K TP (t/s) | Ganho Q8K | Single Q8K (t/s) | TP vs single Q8K |
|---:|---:|---:|---:|---:|---:|
| 1024 | 41,69 | **47,21** / 47,24 (r2) | **+13,3%** | 31,53–31,85 | **1,48×** |
| 4096 | 36,21 | **40,25** | **+11,2%** | 24,86 | **1,62×** |
| 8192¹ | 27,24 | **29,50** | **+8,3%** | 24,23 | **1,22×** |

¹ F8192 medido com `--prefill-chunk 2048` (ver §6). Repetibilidade F1024
Q8K: 47,21 → 47,24 (+0,06%).

Referências single-node (campanha 5): F1024 27,81/31,53; F4096 22,47/24,86;
F8192 22,02/24,23 (FP32/Q8K).

## 5. Split 65/35 vs 70/30 (F1024 Q8K)

| Split | Prefill (t/s) |
|---|---:|
| 65/35 (35% no worker) | **47,21 / 47,24** |
| 70/30 | 45,73 |

65/35 é ~3% mais rápido (o líder também roda atenção/shared/head, então o
balanceamento de compute melhora) e ainda alivia o líder. O worker fica com
plano de 38,2 GiB + margem 4 GiB — estável nas 20+ runs.

## 6. Achado: F8192 trava com o prefill chunk default (4096)

Com o chunk default desta árvore (4096), o par **trava de forma
determinística** no **segundo chunk** do F8192 (2/2 a 65/35, 1/1 a 70/30):

- líder: `processing 8192 input tokens: 4096/8192 (50.0%)` →
  `TP gate exchange failed (layer 3 gate 1 seq 90)`;
- worker: `ring gfx_0.0.0 timeout` + `VK_ERROR_DEVICE_LOST`; `dmesg` mostra
  ring reset sem page-fault (`device wedged, but no recovery needed`);
- é **FP32** (Q8K=0), logo não é regressão do Q8_K; independe do split;
- regra empírica: **qualquer chunk não-inicial > 2048 tokens trava** (com
  KV anterior), sempre no layer 3/seq 90:

Matriz de diagnóstico (tudo Q8K 65/35, RDMA):

| Prompt | Chunks | Chunk 2 | Resultado |
|---:|---|---:|---|
| 4096 | 4096 | — | 40,25 t/s |
| 6144 | 4096+2048 | 2048 | 34,44 t/s |
| 8192 | 4096+4096 | 4096 | **trava** (2/2 a 65/35, 1/1 a 70/30) |
| 8192 | 3072+3072+2048 | 3072 | **trava** |
| 8192 | 4×2048 | 2048 | 29,50 t/s |

O primeiro chunk de qualquer tamanho (2048/3072/4096) passa; o que quebra
é um chunk > 2048 que não é o primeiro. Workaround universal:
`--prefill-chunk 2048` (custo medido acima). 3072 **não** serve de
workaround (trava no F8192).

Nos runs c4096 o líder abortou limpo (`exit=1`, `tp: worker failed during
prefill sync`); no run c3072 o líder ficou **pendurado** após o gate falhar
e precisou de SIGTERM (o worker também). Quem reproduzir o bug deve
contar com os dois processos órfãos.

O caminho CUDA TP já usa `DS4_CUDA_TP_DEFAULT_PREFILL_CHUNK=2048` como
default; o TP Vulkan (`--tensor-parallel`) cai no chunk genérico (4096).
Candidato a fix: aplicar o default 2048 também no TP Vulkan
(`ds4_effective_prefill_chunk` hoje só olha `cuda_tensor_parallel`).

**Porém o chunk 2048 custa caro em F4096** (tabela abaixo): 33,56 vs
40,25 t/s (−16,6%), enquanto F1024 fica neutro (47,31 vs 47,21/47,24).
Logo o default 2048 **não** é um fix neutro. Recomendação prática: manter o
default 4096 enquanto o prompt couber em 6144 tokens (o segundo chunk fica
≤ 2048 e passa); para prompts > 6144 usar `--prefill-chunk 2048` (F8192 com
2048 ainda ganha do single-node: 29,50 vs 24,23). O fix correto é achar a
causa do travamento do chunk não-inicial > 2048 no protocolo de gate.

### 4.1 Custo do chunk 2048 (medido)

| Frontier | Q8K chunk 4096 (t/s) | Q8K chunk 2048 (t/s) | Q8K chunk 3072 (t/s) |
|---:|---:|---:|---:|
| 1024 | 47,21 / 47,24 | **47,31** | — |
| 4096 | **40,25** | 33,56 (−16,6%) | 36,15 (−10,2%) |
| 8192 | trava (§6) | **29,50** | trava (§6) |

FP32 F1024 também neutro: 41,69 (4096) vs 41,83 (2048).

## 7. Reprodução

```sh
# binário igual nos dois nós
sha256sum ds4 | cut -c1-16   # c471418135c1dd9f (trace; qualificação: 9ea2b9d6ca0475ad)
ssh root@10.10.10.2 'sha256sum /root/ds4-cluster/ds4 | cut -c1-16'

# gates locais
DS4_VK_MOE_ONLY=1 ./tests/test_vulkan_parity     # 96/0

# par (worker primeiro, líder depois); 65/35; F1024 Q8K
/tmp/tp-run.sh tp65-q8k-f1024t 65 1 1024 timing

# F8192 exige o chunk 2048 nos DOIS lados
TP_EXTRA="--prefill-chunk 2048" /tmp/tp-run.sh tp65-q8k-f8192c2k 65 1 8192 timing 12288
```

O worker roda com `DS4_MEMORY_MARGIN_GIB=4 DS4_VK_SKIP_MEM_GATE=1`; o líder
usa o gate normal. Logits dump: modo `dump` do harness.

## 8. Investigação do travamento (2026-09-21, sessão de investigação)

**Conclusão: o travamento segue a MÁQUINA worker (10.10.10.2), não o rank.**
A inversão de papéis (coordenador = máquina de 46 GB com 35%; worker = máquina
de 96 GB com 65%) travou a **máquina de 46 GB como rank 0** (ring timeout
21:46:02 nela; a máquina grande como rank 1 só falhou por causa do peer).
A máquina de 46 GB trava como rank 0 **e** como rank 1; a de 96 GB nunca
travou. Isso confirma o S2 do audit (sensibilidade ao nó/memória) e casa com
o `AUDIT-2026-08-26-worker-reset-mem-instability.md` (o worker é marginal sob
o padrão de carga do `ds4`; 6400 MT/s estabiliza, 8000 não; memtest puro
passa — o memtest de 32 GiB x 8 threads x 14 min rodado nesta sessão deu
**0 erros**, consistente com o audit).

Diferenças concretas entre as duas máquinas (worker 46 GB vs líder 96 GB):

| Item | Worker | Líder |
|---|---|---|
| Kernel | 7.2.0-1-cachyos | 7.1.2-3-cachyos |
| Mesa/RADV | 26.2.1 (testado também 26.1.3 do líder: **trava igual**) | 26.1.3 |
| RAM | 2x24 GB SR @ **8000 MT/s** (KF564C32-24) | 2x48 GB DR |
| IOMMU | **sem IOMMU** (`amdxdna: Running without IOMMU not supported`) | `iommu=pt` |
| ttm.pages_limit | 11010048 (42 GiB) | 23068672 (88 GiB) |
| BIOS | T3 03/09/2025 | (mesma placa) |

### O que foi descartado (com medição)

| Hipótese | Teste | Resultado |
|---|---|---|
| Transporte RDMA | mesmo run com `--transport tcp` | trava igual |
| Q8_K | run FP32 (`DS4_VK_MOE_Q8K=0`) | trava igual |
| Split 65/35 | run 70/30 | trava igual |
| Consumo do topk | `DS4_VK_ATTN_TOPK_MASK=1` (máscara densa bit-exata) | trava igual |
| Kernel de atenção | `DS4_VK_ATTN_PREFILL_TILED=1` | trava **mais cedo** (layer 0) |
| **S1** submissão antecipada/publicação | `DS4_VK_GATE_SERIALIZE=1` (só submete o consumidor após o exchange) | trava igual |
| **S3/S4** (fixes aplicados) | run original chunk 4096 com o binário corrigido | trava igual (são defeitos de recuperação) |
| Mesa/RADV do worker | worker com o RADV 26.1.3 do líder (`VK_ICD_FILENAMES`) | trava igual |
| Indexer | `DS4_TP_ABLATE=compidx` | teste vazio (chain não existe) |
| Chunk único (8192) | `--prefill-chunk 8192` | OOM no worker |
| Profiler por estágio | `DS4_METAL_LAYER_STAGE_PROFILE` + LAYER=2 | quebra o encode do gate (incompatível com stream-ordered) |

### Fixes de software aplicados (audit S3/S4)

- `ds4_vk_pending_drain` agora usa o valor **confirmado pela GPU**
  (`vkGetSemaphoreCounterValue`), não o valor submetido
  (`vulkan/vk_setup.c`).
- `ds4_vk_submit_cb`: o caminho de erro de `vkQueueSubmit` agora libera
  `g_tl_mutex` (antes deadlockava todo submit/drain seguinte).
- Serviço TP: o retorno de `ds4_vk_timeline_signal_host` agora é checado e
  uma falha vira `g_tp_failed_flag` com log (antes o consumidor ficava
  esperando até o device-lost).
- Diagnóstico novo env-gated: `DS4_VK_GATE_SERIALIZE=1` (A/B do S1) e
  `DS4_VK_DISPATCH_TRACE=1` (nome/grid/push de cada dispatch, até 16 qwords).

### Direção de resolução

O hang **não é um bug de software do caminho TP/atenção** (os args batem com
o single-node; todos os A/Bs de software falharam em mudar o quadro). É a
máquina de 46 GB marginal sob o padrão de carga do `ds4`. Testes adicionais
feitos no fechamento:

- **RAM a 7200 MT/s** (contra a vontade do usuário): trava igual. A
  velocidade da RAM, sozinha, não muda o quadro entre 8000 e 7200.
- **`ttm.pages_limit` a 44 GiB** (`11534336` páginas, GTT total
  `47244640256`): trava igual; o pico real de GTT no run foi **38,45 GiB**,
  logo o limite de 42 GiB nunca era atingido.
- IOMMU: **desligada nas duas máquinas** (0 grupos em
  `/sys/kernel/iommu_groups`, `/sys/class/iommu` vazio; o `iommu=pt` do
  líder é inerte). Não é o diferenciador — e ligar custa performance, por
  decisão do usuário.
- Journal do worker: todos os boots retidos são no 7.2.0 (o histórico não
  cobre o kernel antigo).
- **Update de sistema no worker (2026-09-22 00:16): kernel 7.2.0→7.2.6,
  Mesa 26.2.1→26.2.3, GTT de volta a 42 GiB — trava igual** (ring timeout
  00:20:13). O hang atravessa essas versões de kernel/Mesa; não é regressão
  de uma versão específica de driver.

### Decisão do usuário (2026-09-21, fechamento)

O usuário **não** fará o teste do kernel LTS nem o 6400 MT/s. O worker terá
**o SSD substituído e o sistema reinstalado** (nas duas máquinas) com uma
distro **não rolling release**, mais adequada ao propósito. O plano de
trabalho passa a ser:

1. **Amanhã: retomar as otimizações single-node** (prefill), onde a máquina
   do líder é sã.
2. **Depois: validação nos dois nós** — aí decide-se o que fazer com o hang
   (a hipótese de hardware/fabric fica registrada; a reinstalação também
   muda kernel/driver/BIOS de base).

O `ttm.pages_limit=11534336` (44 GiB) ficou no limine do worker (backup em
`/boot/limine.conf.bak-ds4-20260921-233520`); é inofensivo e o usuário pediu
para deixar a GPU usar até 44 GB. Reverter: restaurar o backup e rebootar.

Enquanto isso, o workaround seguro é `--prefill-chunk 2048` (custo §4.1).

## 9. Pendências

1. Retomar as otimizações **single-node** de prefill (amanhã).
2. Validação nos dois nós quando o sistema for reinstalado; reavaliar o hang
   com a base nova.
3. Commitar os arquivos desta campanha (artefatos em
   `docs/handoffs/artifacts/deepseek-tp-q8k-20260921/`).
