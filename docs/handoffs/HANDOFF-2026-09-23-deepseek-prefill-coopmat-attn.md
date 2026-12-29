# HANDOFF — DeepSeek V4 prefill: atenção coopmat (WMMA) — qualificada e PROMOVIDA

Data: 2026-09-23 (-03).  Cobre o item §4.3/§4.3-bis do
`PROMPT-2026-09-23-deepseek-prefill-final.md` (o §2 do
`HANDOFF-2026-09-23-deepseek-prefill-final.md` deixou o veredito
"PROMISSOR, não integrado" com o teto de 11,6× medido no M16).

**PROMOVIDA single-node (§8); gate mantido no TP (§9 e §10)**: default ON
single-node com kill switch `DS4_VK_ATTN_PREFILL_CM=0`; no par o coopmat
fica OFF (`DS4_VK_ATTN_PREFILL_CM_TP=1` força) porque com os drivers
alinhados o ganho E2E no par é ~0.  Binário final: `ds4` =
`33da9ae97685804b`, `ds4-bench` = `2d0f01bb8af0e2bf`, `ds4_vulkan.c` =
`9aa558d6ccce02cc`, `vk_attn_prefill_cm.comp` = `b3fdfadd178b45fc`.
Qwen não foi tocado.

## 1. Veredito

O protótipo coopmat roda o **shape real** (n_q=2048, 64 heads, hd=512,
128 raw + 512 comprimidas, causal + visibilidade + sink) em **94,1 ms**
contra **~780 ms** do kernel tiled de produção no mesmo dispatch, com a
configuração **real do Vulkan** (cache comprimido f32): **8,2×**.  A
conversão f32→f16 do comprimido (uma vez por camada) está **dentro** dos
95 ms (0,11 ms isolado).  Com todas as
variantes de features (janela, cauda, top-k, cmask) o ganho fica entre
**7,6×** (top-k) e **11,7×** (cmask); o caso "real" é 8,2×.

Correctness contra a produção e contra uma referência CPU: `rms` 5,8e-06,
`max_abs` 4,1e-05, zero não-finitos; o erro é dominado pelo arredondamento
f16 de P (intrínseco do WMMA) e não por bug de máscara/ordem.

Pelo gate do prompt (<1,5× descartar; 1,5–2× investigar; ≥2× candidato
forte): **candidato forte** — integrado atrás de flag, medido, validado e
**promovido single-node** (§8), com ganho E2E de +33% (F1024) e +15–18%
(F4096 c2048).

### 1.1 O achado que muda a conta: o cache comprimido de produção é f32

`DS4_GPU_ATTN_COMP_CACHE_F16` é **0** no Vulkan (só 1 no Apple/Metal —
`ds4.c:18037`, revertido por corrupção de texto em contexto longo).  Ou
seja, o kernel de produção lê as 512 chaves comprimidas como f32 e aplica
`f16r()` **por elemento** (16 conversões por lane por linha, K e V).  Isso
domina o kernel: o mesmo tiled no shape real custa **779 ms com comp f32**
e **333 ms com comp f16** (o modo do microbench antigo).

O protótipo não pode ler f32 no WMMA, então converte uma vez por camada
(512×512 f32→f16 = 1,5 MB de tráfego, 0,11 ms isolado) e depois lê f16.  Como a
conversão usa o mesmo arredondamento RNE do `f16r`, a matemática é a
mesma.  As duas linhas de base são reportadas abaixo; a **válida para
produção é a f32**.  (O M16 antigo media 318/324 ms porque usava comp f16
no microbench — não era a config de produção.)

## 2. Hardware path (pedido explícito: confirmar o WMMA antes de redesenhar)

### 2.1 M16 (`vk_mb_attn_gemm.comp`, o kernel do teto de 27,5 ms)

SPIR-V: `OpTypeCooperativeMatrixKHR` f16 16×16×16 scope Subgroup
(UseA=0/UseB=1/Acc=2); `coopMatLoad` RowMajor (A), ColumnMajor e RowMajor
(B); `coopMatMulAdd`.  RADV/ACO gfx1103 emite **`V_WMMA_F32_16X16X16_F16`**
(encoding `cc404000…`), 4 por iteração de k (um por bloco de 16 linhas de
A), nada de `V_MFMA`/FFMA/dot2.

| item | M16 |
|---|---|
| instrução | `V_WMMA_F32_16X16X16_F16` |
| wave | Wave32 (`api_subgroup_size: 32`; `v_dual_mov_b32`, `s_delay_alu`) |
| VGPR | **80** (v0–v79), 0 spills, SGPR 108 |
| LDS | **0 bytes** — `coopMatLoad/Store` baixam para load/store global direto no fragment; nenhum `ds_*`, nenhum `s_barrier` |
| Scratch | 0 |
| ocupação | 1024 VGPRs/SIMD (wave32) ÷ 80 = 12 waves/SIMD teóricos; LDS não limita |

Layouts de fragmento (decodificados da ISA e batendo com o store):
- **A** (16×16 f16): lane `l` carrega a linha `l&15` inteira (16 f16
  consecutivos = 32 B = 2×`global_load_b128`); lanes 16–31 replicam 0–15.
- **B** (16×16 f16): lane `l` carrega a *coluna* `l&15` (16 f16 ao longo de
  k).  O padrão de memória depende do layout:
  - ColumnMajor (K `[n][k]`): lane `l` lê a linha `l&15` de K, 16 f16
    contíguos (2×b128) + **repack de 8 movs** (`v_dual_mov_b32`) para a
    ordem do fragment.
  - RowMajor (V `[k][n]`): **16 `global_load_d16_b16`/`d16_hi_b16`
    espalhados + 16 `v_mov_b16_e32`** de repack (o pior padrão de todo o
    kernel).
- **C** (16×16 f32): lane `l` guarda a coluna `l&15`, linhas
  `(l>>4)+2k` (k=0..7) — 8 f32; o store ColumnMajor confirma.

Conversões inesperadas: nenhuma no caminho do WMMA (sem `v_cvt` no loop);
o único "repack" é o acima.  Não foi introduzido nenhum intrinsic/asm
manual — o coopmat já emite a instrução certa.

### 2.2 Protótipo (`vk_attn_prefill_cm.comp`)

| item | protótipo |
|---|---|
| instrução | 48× `V_WMMA_F32_16X16X16_F16` (8 QK pass1 + 8 QK pass2 + 8 PV, unroll×2) |
| wave | Wave32, workgroup 128 (4 waves) |
| VGPR | **256** (0 spills) |
| LDS | **26624 B** (q_tile 16 KB + s_tile 2×4 KB + p_tile 2×0.5 KB + row_inv/raw_union) |
| Scratch | 0 |
| ocupação | VGPR: 1024/256 = 4 waves/SIMD; **LDS: 64 KB/CU ÷ 26,6 KB = 2 WGs/CU → 2 waves/SIMD** (limitante) |
| outras | `ds_load_b64` p/ A de Q/P (4 por fragmento), `ds_load_b32` p/ partials, 128 `d16` globais por bloco na PV |

O gargalo medido é **latência/ocupação**, não trabalho nem banda:
- trocar o B da PV de RowMajor (16 d16) para ColumnMajor (2 b128, matemática
  errada, só padrão de carga) ganha **6%**;
- **remover a passada 1 inteira** (max) **não muda o tempo** (94,4 ms);
- banda efetiva ~169 GB/s (o M16 chega a ~460 GB/s no mesmo tipo de carga).

## 3. Arquitetura do protótipo

1 WG = 4 waves × 32 = 128 lanes = **16 queries × 1 head**; a wave `w` é dona
da fatia de 128 dims `[w*128,(w+1)*128)` tanto do QK^T quanto da saída PV.
O = 16×128 f32 = 8 fragmentos (64 VGPR/wave); o score parcial de cada wave
é somado via LDS (`s_tile`), então nenhuma wave precisa de mais que 8
acumuladores.

**Softmax em duas passadas** (mesma escolha do
`vk_qwen_attention_wmma_dense.comp`): passada 1 calcula o max da linha
(incluindo o sink); passada 2 recalcula os scores, aplica
`exp(s*scale - m)` e acumula P·V.  Isso elimina a reescala online de O —
que é justamente o que um acumulador coopmat não permite fazer (fragmento
não tem acesso a elemento).  Sem isso, o O de 16×512 f32 (256 VGPR) não
cabe em uma wave.

Por bloco de 16 chaves: QK^T parcial (8 k-steps de 16 dims) → `coopMatStore`
para LDS → barreira → soma das 4 parciais + máscara + exp → P f16 para LDS
→ barreira → PV (A=P do LDS, B=V global RowMajor) acumulando em `cm_o[8]`.
`s_tile`/`p_tile` são double-buffered (2 barreiras/bloco na passada 2,
1 na passada 1).  O flush final usa o `s_tile` como staging (16×16 f32 por
fragmento) para aplicar `1/l` por linha e gravar em `dst`.

Máscaras/semântica (idênticas ao `vk_attn_prefill_tiled.comp`): raw
`first_kpos+k` com causal + janela; comprimidas com
`vis=(qpos+1)/ratio` ou bias aditivo do cmask, ou lista de ids top-k;
sink virtual depois de todas as chaves; cauda de `n_q` tratada por
guarda de linha (o WG com menos de 16 queries válidas só não grava as
linhas extras).

**União das janelas raw**: antes do loop, as 16 linhas reduzem
(`subgroupMin/Max` + LDS) o intervalo raw visível; blocos fora da união
são pulados.  Sem isso o modo "sem raw" pagava 8 blocos fantasma
(76 → 94 ms).

### 3.1 Raw f16

`coopMatLoad` não converte: o raw precisa chegar f16.  O protótipo recebe
o raw já convertido (o harness usa `vk_qwen_f32_to_f16`, o mesmo
arredondamento RNE do `f16r` da produção) via o slot `comp32` do push
constant.  Custo de produção: 128×512 f32→f16 = 384 KB de tráfego por
camada/chunk (~1–2 µs), 64 camadas ≈ **0,06–0,13 ms por chunk** (~0,5%
do tempo de atenção) — precisa de um dispatch extra por camada (ou o
compressor já gravar f16).

## 4. Degraus qualificados (todos com CPU reference + tiled + denso)

Método: `tests/test_vk_microbench`, `DS4_MB_M17_ONLY=1`; mesmo dispatch e
mesmos dados para protótipo e produção; mediana de 5 execuções; log em
`docs/handoffs/artifacts/deepseek-prefill-coopmat-20260923/`.

| degrau | tiled f32 (ms) | tiled f16 (ms) | coopmat (ms) | ganho real | rms | nonfinite |
|---|---:|---:|---:|---:|---:|---:|
| QK+softmax+PV (512 comp, sem máscara) | 810,7 | 194,0 | **76,1** | **10,65×** | 5,5e-06 | 0 |
| + raw 128 + causal + visibilidade + sink | 780,0 | 333,7 | **94,8** | **8,23×** | 5,8e-06 | 0 |
| + janela 256 | 602,2 | 159,0 | **78,1** | **7,71×** | 6,7e-06 | 0 |
| + cauda n_q=2045 (13/16 linhas) | 779,7 | 333,8 | **94,4** | 8,26× | 5,8e-06 | 0 |
| + top-k indexado (256 ids de 512) | 997,8 | 354,6 | **132,0** | **7,56×** | 6,4e-06 | 0 |
| + cmask aditivo | 1094,0 | 468,2 | **93,5** | **11,71×** | 5,2e-06 | 0 |

(`tiled f32` = config real do Vulkan, `DS4_MB_M17_COMP_F32=1`; `tiled f16`
= o modo do microbench antigo.  O denso fica ainda mais lento: 955,6 ms no
caso real.  O tempo do coopmat inclui a conversão f32→f16 do comprimido a
cada iteração.)

CPU reference (8 linhas do último tile, f16 RNE + f32): `tiled_err` ~3e-08
(confirma que o setup e a referência estão certos), `cm_err` ~1e-05
(rounding f16 de P + ordem de acumulação).  `tiled vs denso` = 0 exato em
todos os modos.

## 5. Correctness

- Sem bit-exatidão artificial: o protótipo acumula em ordem diferente
  (WMMA) e arredonda P para f16 (exigência do WMMA f16×f16).  O erro
  medido é pequeno e caracterizado (rms 5,8e-06 em saídas de |max|~0,16;
  a referência tem ~0,02–0,05 de magnitude típica).
- Sem NaN/Inf em nenhum modo (contagem explícita no harness).
- As máscaras são exatas por construção: chave mascarada vira `-1.7e38` e
  `exp(-1.7e38 - m)=0`, P=0 → contribuição nula na PV; linha totalmente
  mascarada dá `l=0` → `row_inv=0` → saída 0 (mesmo comportamento da
  produção).
- Logits/argmax/trajetória greedy: **não medidos nesta sessão** (exigem a
  integração atrás de flag + dump F1024/F4096 — ver §7).

## 6. Variantes rejeitadas / becos (para não repetir)

1. **Passada única com reescala online de O**: impossível em fragmento
   coopmat (sem acesso a elemento); exigiria O em LDS (32 KB → 1 WG/CU) ou
   round-trip por global.  Rejeitada por construção; a passada dupla é o
   preço.
2. **Passada 1 por subconjunto/limite superior**: um max aproximado muda a
   semântica e pode estourar `exp`; descartada por segurança.
3. **PV com V^T (O^T = V^T·P^T)**: exigiria um buffer transposto em global
   (~655 KB/layer, ~0,17 ms/chunk — barato) e trocaria 16 d16+16 mov por
   2 b128+8 mov.  Medido o teto com um B ColumnMajor equivalente: **só 6%**
   → não compensa o plumbing agora (fica como otimização de segunda ordem).
4. **Reduzir LDS para 3 WGs/CU**: com `s_tile` f32 single-buffer + `p_tile`
   single o total fica em 22 048 B e o limite de 3 WGs/CU é 21 845 B —
   falta ~200 B.  As saídas seriam parciais f16 (perda de precisão nos
   logits) e +2 barreiras/bloco; não foi perseguido.
5. **Top-k por união empacotada**: analisado, não implementado.  Com
   seleções aleatórias (o pior caso) a união de 16 queries × 256 ids de
   512 é praticamente o conjunto todo — o packing não amortiza.  O caminho
   adotado (processar todas as `n_comp` com máscara de pertinência por
   cursor monotônico) faz 2× o trabalho da produção (512 vs 256 chaves por
   query) e ainda ganha 2,68×.  A união só vale se as seleções de queries
   vizinhas forem muito correlacionadas — medir com dados reais antes.
6. **WG de 1 wave / 8 waves, split 2-way de hd, 32 queries/WG**: todos
   esbarram no orçamento de LDS (q_tile 16 KB fixo) ou de VGPR (O); nenhum
   chegou a ser implementado.

## 7. Projeção E2E (antes da medição)

Projeção (superada pela medição de §8.2): F1024 +26%, F4096 +70–90%.
O F1024 entregou +33,7% e o F4096 c2048 +15,3% — o F4096 ficou abaixo da
projeção porque o wall é dominado por MoE/outros kernels e a atenção é
~16% do tempo por camada (medido: 242 ms de ganho por camada em 1,77 s).

**Estado**: integrada e promovida single-node (§8); o gate do TP não foi
tocado.  **Próximo passo único**: revalidar a atenção coopmat no par TP-EP
quando o worker for reinstalado (decisão do usuário de 2026-09-21) —
remover o gate `!ds4_vk_tp_world_is_two()` do caminho coopmat só depois de
rodar F1024/F4096 no par sem ring reset; até lá o par segue no
tiled/denso.

### Requisitos de integração (levantados no protótipo)

- **Raw f16**: dispatch de conversão por camada (o slot `comp32` do PC é
  onde o protótipo recebe o buffer convertido).  Alternativa: o compressor
  já gravar o raw em f16.
- **Padding de 16 chaves** em `raw16` e `comp` (o último bloco lê até 15
  chaves além de `n_kv`/`n_comp`); o harness já aloca `(n+16)` linhas.
  Em produção: garantir `comp_cap >= n_comp + 16` (ou tratar a cauda).
- **Ring** (`raw_cap`/`raw_start`) não implementado: só o caminho prefill
  (`ring=false`, `n_q >= 16`) é coberto.  Manter o seletor com a mesma
  condição do tiled (`n_q >= 16 && head_dim == 512`) e deixar o denso para
  o decode/ubatch com ring.
- **top-k**: a lista de ids por query precisa estar em ordem ascendente
  (o cursor monotônico assume isso; é o que a produção já garante).  Ids
  negativos/fora de faixa são pulados.
- **Precisão**: P em f16 e acumulação WMMA; não é bit-exato.  Gate
  sugerido: `rms <= 1e-4` no dump de logits + argmax/top-8 estáveis +
  trajetória greedy 16/16 (o protótipo mede rms 5,8e-06 no shape real).
- **Cache comprimido f32**: a conversão por camada precisa cobrir as
  `n_comp` linhas do comp cache **e** o span raw visível; o custo somado
  (raw 384 KB + comp 768 KB por camada no shape real) é ~0,1 ms/chunk.
  Alternativa de médio prazo: reativar o cache f16 no Vulkan (o F2 foi
  revertido por corrupção em contexto longo — não é caminho para agora).

## 8. Integração e promoção (2026-09-23, mesma sessão)

`ds4_vk_attn_prefill_common` ganhou o caminho coopmat opt-in
(`DS4_VK_ATTN_PREFILL_CM`), depois promovido a default single-node:
- converte raw (sempre f32) e comprimido (f32 no Vulkan) para f16 em
  scratch próprio (`ds4_gpu_qwen_f32_to_packed_rows_tensor`, mesmo RNE do
  `f16r`), com retire/grow seguro;
- passa `comp` = f16 comp e `comp32` = f16 raw (o slot `comp32` do push
  constant de 108 B é reusado pelo protótipo);
- **gateada fora do TP** (`!ds4_vk_tp_world_is_two()`), mesma cautela do
  coopmat Q8 que travou o par em 2026-09-22 — o gate do TP não foi tocado;
- kill switch `DS4_VK_ATTN_PREFILL_CM=0` (default ON).

Gate de promoção: parity **2002/0** com o default (o teste do skip passou a
fixar `DS4_VK_ATTN_PREFILL_CM=0`, porque o skip replica a matemática do
tiled e não a do coopmat).

### 8.1 A corrida que o gate de determinismo pegou (corrigida)

O caminho coopmat era **não-determinístico run-a-run** (dumps diferentes com
os mesmos dados; o baseline tiled é bit-exato).  Bisseção:
- isolamento (conversões + alocação, kernel tiled) → bit-idêntico ao
  baseline ⇒ plumbing limpo;
- `DS4_VK_ATTN_PREFILL_CM_LIMIT=1` (só a 1ª chamada no coopmat) → já
  divergia ⇒ a corrida estava na 1ª chamada (layer 0, raw-only);
- checksums in-stream (`ds4_gpu_checksum_f32_tensor`, sem readback) do Q,
  do raw f32 e do scratch raw16 → **bit-idênticos em 3 runs** ⇒ as entradas
  eram determinísticas e o problema era intra-WG.

**Causa**: não havia barreira entre o fim da passada 1 (última leitura de
`s_tile[b]`) e o início da passada 2 (primeiro `coopMatStore` em
`s_tile[0]`).  Com `nblk` **ímpar** os dois batem no mesmo buffer: uma wave
podia sobrescrever o parcial que outra ainda estava lendo → max da linha
levemente errado → cascata no roteamento MoE (o modelo é knife-edge).
O microbench M17 não pegava porque nos modos testados `nblk` era par
(comp-only 32, full 40) ou a união raw era vazia (janela) — no F1024 real
a união deixa `nblk` ímpar em vários tiles.

**Fix**: `memoryBarrierShared(); barrier();` entre as passadas.  Depois:
3/3 dumps idênticos (`e8dcef3a31f661b8…`), e o custo é ruído
(94,1 ms vs 94,8 ms no M17).

### 8.2 E2E single-node (binário final, medido)

| config | kill switch (=0, tiled) | default (coopmat) | ganho |
|---|---:|---:|---:|
| F1024 prefill | 44,78–44,88 t/s | **59,67–59,85 t/s** | **+33%** |
| F4096 chunk 2048 | 35,94 t/s | **41,45–42,53 t/s** | **+15–18%** |

(binário final `06d0bb9408252bf2`: F1024 59,67 vs 44,88; F4096 c2048 42,53
vs 35,94.  A variação de ~±1% é do roteamento MoE, que depende do caminho
numérico; por isso a faixa.)

Determinismo: 2 dumps default F1024 idênticos (`e8dcef3a…`); kill switch
reproduz o baseline bit-exato (`ce626fbfd489558fccdc3986c539906d`).
Correctness E2E: F1024 argmax idêntico, top8 7/8, drift médio 0,63;
F4096 c2048 argmax idêntico, top8 7/8, drift médio 0,39 (mesma classe do
Q8K-vs-FP32 aceito, 0,39); **trajetória greedy 16 tokens temp 0: 16/16
idênticos**; zero não-finitos.  Perfil de memória: pico de GTT inalterado
(F1024 80,9 GiB; F4096 c2048 81,7 GiB com o Xorg vivo).

## 9. Validação no par TP-EP (2026-09-23, mesma sessão)

O caminho coopmat estava gateado fora do TP (`!ds4_vk_tp_world_is_two()`)
por cautela (o coopmat Q8 travou o par em 2026-09-22).  Validação no par
(líder local + worker `10.10.10.2`, RDMA, split 65/35, ctx 8192):
`tp-cm-run.sh` em `artifacts/deepseek-prefill-coopmat-20260923/` (mesmo
esqueleto do harness da qualificação Q8K).

| config | tiled (gate off) | coopmat | ganho | ring resets |
|---|---:|---:|---:|---:|
| F1024 (1016 tok) | 41,53 t/s | **50,15 t/s** | **+20,8%** | 0/0 |
| F4096 chunk 2048 (4014 tok) | 29,88 t/s | **33,98 t/s** | **+13,7%** | 0/0 |

- **Nenhum hang**: 6/6 runs com o coopmat ativo nos dois ranks (4 de dump +
  2 de timing), `ring gfx_0.0.0 timeout` delta = 0 no líder e no worker.
  Os dois ranks registraram o kernel (`COOPMAT lines: 1/1`).
- Correctness: F1024 top8 7/8 (drift médio 0,48); F4096 c2048 top8 **8/8**
  (drift médio 0,26) — dentro da classe aceita.
- **Gate removido**: default ON também no TP, com kill switch dedicado
  `DS4_VK_ATTN_PREFILL_CM_TP=0` (além do `DS4_VK_ATTN_PREFILL_CM=0`
  global).  Parity 2002/0 com o novo default.

**Ressalva importante (drivers desalinhados)**: o worker está com **Mesa
26.2.3** e o líder com **26.1.3** (o worker foi reinstalado/atualizado
depois da campanha de 2026-09-21, que exigia RADV idêntico nos dois nós).
Por isso os absolutos do par (41,53/29,88) ficam ~25% abaixo dos baselines
históricos (55,09/37,59 com 26.1.3 nos dois).  O A/B do coopmat é válido
(mesmo par, mesma sessão), mas **alinhar os drivers e repetir F1024/F4096
antes de tratar o TP como totalmente qualificado**.

## 10. Pós-atualização da máquina (Mesa 26.2.3) — TP volta ao gate

> **Retificação por auditoria em 2026-09-23:** as conclusões causais TP
> desta seção estão superadas. `tp-mesa-*` executou COOPMAT nos dois braços,
> inclusive `off`; `app-tp-*` executou sem COOPMAT nos dois. O harness omitiu
> Q8_K, presente no single e na referência histórica qualificada. Portanto,
> essas tabelas não demonstram ganho zero, regressão de driver de ~11% nem
> comparação single/par com as mesmas otimizações. Os dados antigos e a
> decisão do gate são preservados abaixo como histórico. Ver
> [auditoria, §§3–7](../audits/AUDIT-2026-09-23-deepseek-prefill-pos-implementacao.md).
> O A/B de §9 alternou atenção de fato, com experts FP32 e drivers mistos;
> sua validade para TP Q8_K atual continua pendente.

A máquina líder foi atualizada em 2026-09-23 16:13 e rebootada às 16:17:
**mesa/vulkan-radeon 26.1.3 → 26.2.3**, kernel 7.1.2 → **7.2.7** (o worker
já estava em 26.2.3 / kernel 7.2.6).  **Drivers agora alinhados** (Mesa
26.2.3 nos dois; kernels a um patch de diferença).

**TTM não mudou com a atualização**: `/etc/default/limine` intacto
(sem `.pacnew`), `ttm.pages_limit=23068672` (88 GiB) no líder e
`11010048` (42 GiB) no worker.  MemTotal = 91,94 GiB ⇒ a GPU tem 88 GiB e
sobram 3,94 GiB para o SO — exatamente o "92 de 96" pedido (não foi
preciso mexer; 92 GiB literais passariam do MemTotal).

Efeitos medidos do driver novo:
- ISA do kernel coopmat **inalterada**: 48× `V_WMMA_F32_16X16X16_F16`,
  256 VGPR, 26624 B LDS, 0 spills; rms do M17 idêntico (5,826e-06).
- M17: coopmat **96,1 ms vs tiled 839,5 ms = 8,74×** (o tiled ficou ~7%
  mais lento que com 26.1.3).
- Single-node: ~3% mais lento nos dois caminhos; **os dumps mudam com o
  driver** (tiled `ce626fbf…` → `6dcb6e88…`, coopmat `e8dcef3a…` →
  `74e0df22…`; drift tiled-26.1.3 vs tiled-26.2.3 = rms 0,75, top8 7/8).
  Novos baselines registrados; determinismo re-verificado (2/2 idênticos).
- Par TP: ~11% mais lento que o histórico 26.1.3 (F1024 tiled 48,9 vs
  55,09 t/s) — regressão de driver, não do kernel coopmat.

**Re-validação do TP com drivers alinhados**: o ganho do coopmat no par
**some** (o "+20,8%" anterior era artefato do desalinhamento — o tiled
ficava desproporcionalmente lento e o coopmat mascarava):

| TP F1024 | tiled | coopmat |
|---|---:|---:|
| r1 | 48,89 | 48,92 |
| r2 | 47,19 | 45,26 |
| r3 | 48,81 | 48,86 |

F4096 c2048: 32,81 (tiled) vs 32,84 (coopmat).  Tudo dentro do ruído de
±2–4%, e o mesmo binário ganha **+34,5% single-node** — ou seja, o wall do
par é limitado por outro estágio (gates/experts), não pela atenção.
Zero ring resets em todos os runs (o hang não aparece), mas **sem ganho
E2E o gate volta**: default OFF no par, `DS4_VK_ATTN_PREFILL_CM_TP=1`
força para experimentos.  Single-node segue promovido.

Números single-node com 26.2.3: F1024 **43,40 → 58,38 t/s (+34,5%)**;
F4096 c2048 42,88 t/s (coopmat).

**Comparação apples-to-apples single vs par (mesmo prompt 1016 tok, mesmo
ctx 2048, mesma ferramenta `ds4 --raw`)**: com o coopmat (default) o
**single-node ganha do par** (44,35 vs 42,18 t/s = 0,95×); com o tiled o
par ganha (42,10 vs 35,11 = **1,20×**).  Ou seja: o par **não** regrediu em
relação ao single (a vantagem relativa de 1,20× é a mesma dos 1,23×
históricos) — o que virou o ranking foi a assimetria do coopmat (+26%
single, ~0% no par).  Com o default promovido, o par deixou de ser a
opção mais rápida nesta máquina (ctx 8192: par 48,9 vs single 58,3 no
bench ctx 1025).

**Ring timeout no F4096 c2048 single-node — PRÉ-EXISTENTE, não é do
coopmat.**  Os runs F4096 c2048 (pico 81,7 GiB de GTT) disparam um
`ring gfx_0.0.0 timeout` no líder (o driver recupera: "Ring reset
succeeded", "device wedged, but no recovery needed"), com o wall e o dump
normais.  Reproduzido 2/2 com o coopmat **e 2/2 com o tiled** (kill
switch), e os timestamps dos postruns mostram o mesmo reset em runs das
13:17/13:19/14:53/14:55/14:58/15:14 (antes da atualização de driver) — é
do envelope de memória do config, não do kernel novo.  F1024 (80,9 GiB)
não dispara.  Fica registrado como item de sistema (o config c2048 está no
limite do TTL de 88 GiB); o guard da fila não olha ring reset, só
GTT/mem.

## 11. Arquivos

Produção (integração + promoção):
- `vulkan/shaders/vk_attn_prefill_cm.comp` — kernel coopmat (SHA-256 16:
  `b3fdfadd178b45fc`).
- `ds4_vulkan.c` — caminho coopmat em `ds4_vk_attn_prefill_common`
  (conversão + scratch + selector + kill switch), include, warm-up.
- `tests/test_vulkan_parity.c` — `test_attn_skip` fixa
  `DS4_VK_ATTN_PREFILL_CM=0` (o skip replica a matemática do tiled, não a
  do coopmat).
- `Makefile` — dependências dos `.spv.h` no objeto do microbench.

Microbench/protótipo:
- `tests/test_vk_microbench.c` — bloco M17 (helpers `mb_f32_to_f16`,
  `mb_fill_rand_*`, label `mb_m17`, envs `DS4_MB_M17_ONLY`,
  `DS4_MB_M17_COMP_ONLY`, `DS4_MB_M17_WINDOW`, `DS4_MB_M17_NQ`,
  `DS4_MB_M17_NKV`, `DS4_MB_M17_NC`, `DS4_MB_M17_POS0`,
  `DS4_MB_M17_FIRST_KPOS`, `DS4_MB_M17_RATIO`, `DS4_MB_M17_TOPK`,
  `DS4_MB_M17_CMASK`, `DS4_MB_M17_COMP_F32`).

Artefatos: `docs/handoffs/artifacts/deepseek-prefill-coopmat-20260923/`
(`SUMMARY.txt`, `m17-*.log`, `m16-aco-isa.txt`, `m17-disasm.txt`).

Reproduzir:
```sh
make -j16 tests/test_vk_microbench
MESA_SHADER_CACHE_DISABLE=true DS4_MB_M17_ONLY=1 tests/test_vk_microbench
# variantes: DS4_MB_M17_WINDOW=256 | DS4_MB_M17_NQ=2045 |
#            DS4_MB_M17_TOPK=1 | DS4_MB_M17_CMASK=1 | DS4_MB_M17_COMP_ONLY=1
# ISA/stats: RADV_DEBUG=shaders,shaderstats (com o cache de pipeline apagado)
```
