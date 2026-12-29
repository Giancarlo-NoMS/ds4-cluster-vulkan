# HANDOFF — Recuperação da sessão 2026-08-18 (prefill/eficiência) pós-crash da sessão de vídeo

> **Por que este arquivo existe:** a sessão anterior (audit `18-prefill-eficiencias`)
> fez P0 + implementou P1 e **um run de teste derrubou a sessão de vídeo às 16:33:59**
> (`amdgpu: Not enough memory for command submission!`). A máquina NÃO reiniciou
> (uptime intacto desde 13:25) — só o display/GPU caiu e o lightdm re-logou às 16:36:41.
> Este arquivo é o estado recuperado para que qualquer crash futuro não perca o trabalho.
> **ATUALIZADO 2026-08-18 ~18:00: SEGUNDO crash de vídeo 17:16:01 (mesma assinatura)
> durante o A/B real do P2 rowlist; trabalho P2 fase 1+2 recuperado, finalizado e
> commitado — ver §1b e §5.**
> **FIM DE SESSÃO 2026-08-18 (encerramento ~22:40): status completo em §0 — P1/P2/P4
> fechados, P3 revertido com evidência, P5 aberto. Máquina sã, tree commitado.**

---

## 0. Estado final da sessão 2026-08-18 (QUEM VOLTAR, COMEÇE AQUI)

**Resumo do prefill/eficiência:**
- **P1** (matmul f16 tiled): FECHADO — prefill 14.13→15.50 t/s (+9.7%), parity 1800/0.
- **P2** (ROWLISTS v2, gather+pair+sum6 v2a): FECHADO — prefill 15.50→16.79 t/s
  (+8.3%), parity 1827/0 (recovery pós-crash; bug offsets[256] + NR0=16).
- **P4** (Sparse-Attention early-exit): FECHADO — `DS4_VK_ATTN_SKIP_TAU`, parity 1844/0,
  skip-rate real 41%; sem ganho a 376 tok (attrs=21% aí), ganho pendente em ctx longo.
- **P3** (k-split denso no par): FUNDAÇÃO fechada (kernels Q8_0 batch + tiled kslice,
  parity 1.16e-7/1.22e-7); **stage 2 (ksplit do engine) REVERTIDO com evidência** —
  comparação `hc_ffn_post` por camada no par (65/35, c=32768) mostrou bug real
  (swiglu sobre parciais de gate/up é não-linear; rel até 2.37e-1) e o par baseline
  já está em ~1.6× (perto do teto) — sem ganho. Kernels kslice mantidos como
  primitive genérico (out-split de denso LINEAR como attn/q/k/v).
- **P5** (Comp-KV f16 no Linux): **ABERTO** — solo, ganha com ctx grande.

**Estado da máquina no encerramento:** free ~86 GiB, dmesg quieto desde 21:24
(último fault/ring-reset = o caso f16-kslice que foi revertido/removido), 0 processos
ds4, `vm.compact_unevictable_allowed=0`. Regra §1 vigente: 1 run pesado por vez.

**Commits (HEAD `ed9878e`):** `b650842` P1 · `5c257d3`/`442d5e7` P2 · `decf116` P4 ·
`08f86b9`/`75dde6e`/`d460070` P3-fundacao+kernels · `ed9878e` P3-revert+
handoff. Working tree limpo (só `log/worker*.log` de runtime, não commitados).

**Próximos passos sugeridos (ordem):** (1) P5 Comp-KV f16 — solo, fechamento natural;
(2) A/B do P4 em ctx longo (prompt ~32k) para medir o ganho real do skip;
(3) P2-v3 (fusão MoE por expert com staging/LDS) se quiser mais prefill solo;
(4) P3-sério só se o worker for a 96 GB (re-montar par 50/50 + out-split linear).

---

## 1b. O SEGUNDO crash (17:12–17:16, do A/B real do P2) — e sua causa

- **Linha do tempo:** trabalho P2 em andamento (shaders 16:57/17:09, `ds4_vulkan.c`
  17:10, parity 17:11 — tudo NÃO commitado). O run real `/tmp/p2_solo_rowlist.log`
  (env `DS4_VK_MOE_ROWLISTS=1`, n_tok=376) **terminou o prefill 22.31 t/s** e depois:
  `dmesg` 17:12:09 → **page fault gfxhub** no ds4 pid 44233 (`in page starting at
  address 0x0000801549c49000`) + 17:13:10 → **ring timeout + ring reset** (com sucesso) +
  17:16:01 → `Not enough memory for command submission!` ×2 + `VM memory stats non-zero`
  para Xorg(35452)/xfwm4(35997) NO MESMO instante + 17:16:19 ds4(44623)
  → **X :0 caiu outra vez** (login recuperado por volta de 17:45). Máquina de pé
  (uptime ininterrupto desde 13:25; dmesg limpo desde 17:16; `free -g` 86/88 GiB;
  `compact_unevictable_allowed=0`).
- **Interpretação (a confirmar quando o par/1 run pesado for repetido):** o page
  fault 17:12:09 é o padrão de **GPUVM fault de endereço** (possível bug spurious do
  rowlist no modelo real — o parity sintético cobre 1024/512/512-dim, não 4096-dim;
  NÃO reproduzido em ​​nenhum teste seguro). O ring reset 13:10 **recuperou**; o crash
  de display 17:16 é a **MESMA causa raiz §1**: 2ª arena em demanda antes da TTM
  drenar (pid 44623 entrou com a anterior ainda no fim) ⇒ exaustão CS ⇒ display caiu.
  **Regra §1 REAFIRMADA: 1 run pesado por vez + `free -g` ≥ 86-88 ANTES de cada um;
  esperar o page fault/ring reset e os `ds4` do dmesg sumirem antes do próximo.**

---

## 1. O crash (16:33:59, foco deste handoff)

- **Sintoma:** `dmesg -T` → `amdgpu 0000:0f:00.0: [drm] *ERROR* Not enough memory
  for command submission!` (×2, 16:33:59) + `VM memory stats ... non-zero when fini`
  para Xorg/xfwm4/ds4(35396) no MESMO instante → X `:0` caiu → lightdm greeter 16:34:01
  → login do usuário 16:36:41. **Máquina de pé** (uptime continua de 13:25).
- **Causa raiz provável:** o run `/tmp/p1_solo_tiled.log` (pid 35396) carregou a arena
  de **80.76 GiB** ~1 min após o run do par P0 (`/tmp/p0_pair_leader4.log` + `log/d/worker.log`,
  12 MB, terminou 16:06) — páginas TTM ainda drenando + Xorg + 2ª arena em demanda
  ⇒ exaustão de memória CS do amdgpu ⇒ derrubou o VM da GPU inteira (display junto).
  **É o cenário §1 das MACHINE SAFETY RULES do plan.md** (mesma assinatura de
  2026-08-14). Para repor o vk_mem gate: `MemAvailable >= model + 1 GiB` (81.8 GiB).
- **Saúde atual (pós-crash):** `free -g` → 88 GiB disponível; `compact_unevictable_allowed=0`;
  GTT 94 GB com ~50 MB usados; **0 processos ds4 em execução**; nenhum erro novo no dmesg
  desde 16:33:59. Seguro para 1 run pesado.

## 2. O que a sessão anterior fez (TUDO estava NÃO commitado — agora commitado neste handoff)

| Item | Estágio | Arquivos |
|---|---|---|
| F1–F5 do `AUDIT-2026-08-17-rdma-rc-vs-tcp-ineficiencias`: proto **v8**, fast-status **0-RTT**, RC **default** (`DS4_TP_RDMA_RC=0`/`DS4_TP_RDMA_UC=1` opt-out), sockets `MSG_DONTWAIT`, getenv/timeouts cacheados, byte ABORT (`DS4_TP_RDMA_ABORT=2`) | implementado | `ds4_tp.c` |
| Fix **decode gate-combine-wait** (vendorbugs 2a/2b): kick consome o grupo anterior, grupos size-1, defesas §6.2 (`unbounded-group`/`planned with no kick`) | implementado | `vulkan/vk_setup.c`; teste `tests/test_tp_decode_gates.c` (+ Makefile) |
| Fix **TP prefill row-split** `batch_q_half` (Linux `DS4_GPU_ATTN_COMP_CACHE_F16=0` ⇒ buffer não alocado ⇒ `ok=false` silencioso "raw KV batch store failed") | implementado | `ds4.c` |
| Cache de warm-up com nomes + cache de `GATE_TRACE/PROFILE` no service thread | implementado | `ds4_vulkan.c` |
| **P0** (medir o gap do par): solo 760M prefill **13.97** t/s; par 65/35 prefill **21.60** t/s (≈1.55× solo, NO TETO do modelo 20–22), 30k gates `sync=0`, 0 falhas reais | MEDIDO | logs: `/tmp/p0_solo_leader2.log`, `/tmp/p0_pair_leader4.log` (12 MB, líder), `log/d/worker.log` (12 MB, worker), `log/d/vmstat_350.log`; script `analysis/p0_pair_analyze.sh` |
| **P1** (I3): `vk_matvec_f16_tiled.comp` (2 rows × 32 tok, bit-exato vs baseline), dispatch sob `DS4_VK_F16_TILED` (default para n_tok≥32) | implementado + parity **1800/0 PASS** | `ds4_vulkan.c` (dispatch), `vulkan/shaders/vk_matvec_f16_tiled.comp` (+ `.spv`/`.spv.h`), `tests/test_vulkan_parity.c` |
| A/B real do P1 (`/tmp/p1_solo_tiled.log`, n_tok=376) | **interrompido pelo crash** | — |
| **P2 fase 1** (I1/I6): gather `vk_moe_gather_rowlist.comp` (count+scan+scatter, TP-EP filter no gather, entries u32x4 agrupadas por expert) + pair `vk_moe_pair_swiglu_ot3_rowlist.comp` consumindo a lista (grid `(row_groups, n_pairs)`, sem dead-WG, sem load de selected/weights) — **bit-exact**; atrás de `DS4_VK_MOE_ROWLISTS=1` | implementado + parity **1811/0 PASS** (18/08 17:11) | shaders novos + `ds4_vulkan.c` + `tests/test_vulkan_parity.c` |
| **P2 fase 2** (§6.3 v2a): sum6 rowlist `vk_moe_sum6_rowlist.comp` (partial por entry → `down_slots` + combine determinístico por token em ordem de slot via `entry_of`; down 5.8 → ~0.6 GB/camada) + **FIX bug `offsets[256]`** (o write loop `t <= n_owned` nunca rodava com 256 threads — thread 256 não existe; fase-1 passou por sorte com memória não inicializada; agora a thread 255 publica o total). Gate fase-2 **1e-2** (documentado: o pior elemento é artefato de cancelamento p/ |ref|<1 onde o rowlist fica **mais perto do oráculo fp64** que o baseline — ver comentário no teste) | implementado + parity **1811/0 PASS** (18/08 ~18:00) | `vk_moe_sum6_rowlist.comp` (+spv) + gather estendido com `entry_of` + `ds4_vulkan.c` + `tests/test_vulkan_parity.c` |
| Run real do P2 (`/tmp/p2_solo_rowlist.log`, n_tok=376, `DS4_VK_MOE_ROWLISTS=1`): prefill **22.31 t/s** (vs 15.50 baseline P1); estágios rowlist: pair **31.77 ms** total, sum6 **3902 ms** (ainda o velho); gather 86×4.24 µs | **terminou mas derrubou o vídeo 17:16** (ver §1b) | `/tmp/p2_solo_rowlist.log` (não commitado; evidência crua) |
| **Perf v2b (grid row-group-fastest + NR0=16, 32 rows/WG, arrays 16)**: a análise do histograma revelou que o **x re-read por (entry,row_group) erao gargalo do par** (9.2 GB/layer — audit OT-5.2) e o mid no sum6 (9.2 GB/layer). NR0=16 corta ambos 4×. O transpose para x=entry-fastest NÃO ajudou (L2 2 MB < working set 7 MB/expert ⇒ o dedup entre tokens não materializa em nenhuma ordem de grid) e piorou o sum6 (perda da localidade seqüencial do down) — revertido. **FIX bug dos arrays**: NR0=16 exige `sumg/sumu/sumf[16]` (arrays [4] = escrita fora dos limites → UB → mid lixo → cascata nos testes seguintes). | A/B real fechado (ver §4c) | shaders (NR0=16) + `ds4_vulkan.c` (grids) |
| **P4 (I5/§6.4): Sparse-Attention early-exit** — `vk_attn_prefill_skip.comp` (fotos por bloco de 32 em registros por-lane + skip se `bmax < M − tau` + replay em ordem; skips uniformes), env `DS4_VK_ATTN_SKIP_TAU`, contador `{blocks,skipped}` + `skip_stat_get/reset` em `ds4_gpu.h`; cleanup imprime skip-rate. tau=0 bit-exact POR CONSTRUÇÃO. **BUGBOM**: inserir `skip_stat` no MEIO do struct C do push-constant deslocou o prefixo de 108 B que os kernels baseline/tiled leem — `n_q` virou endereço ⇒ baseline escrevia zeros, page fault 0x0, mapping-error e device-lost no ubatch (o mesmo que derrubou o parity pré-fork). FIX: campos anexados após `scale` (offset 112/120). | parity **1844/0**; A/B real: skip-rate **41%** (> gate 20%); prefill 15.14 vs 15.50 (sem ganho a 376 tok — atenção é só 21% aí; ganho esperado em ctx longo c=32768) | `vk_attn_prefill_skip.comp`(+spv) + `ds4_gpu.h` + `ds4_vulkan.c` + `tests/test_vulkan_parity.c` |
| **P3 fundacao (I2)**: k-split batch do denso — `ds4_gpu_matmul_q8_0_kslice_batch_tensor` + `ds4_gpu_matmul_f16_kslice_batch_tensor` (contracao split): out[n_tok][out_dim], cada rank le so k_cnt colunas de W (pesos /2 no par), combine do gate soma os parciais. Shaders + `x_stride`/janela f16; path do decode intacto. | parity test_kslice: Q8_0 batch n_tok=17 rel **1.16e-7 OK**, f16 batch rel **0.0 OK**; decode still green; parity completa 1844/0 + suite segura OK | `vk_matvec_q8_0_kslice(+x_stride).comp`, `vk_matvec_f16_kslice.comp` (+spv) + `ds4_vulkan.c` + `ds4_gpu.h` + `tests/test_kslice.c` |
| **P3 stage 2 (REVERTIDO 2026-08-18, com evidencia)**: o ksplit da shared expert foi implementado e VALIDADO NO PAR (65/35, c=32768, prompt 350, seed 42, dumps hc_ffn_post por camada) — e a comparacao numerica mostrou **BUG REAL**: hc_ffn_post ksplit vs baseline-par diverge **10-24% nas camadas iniciais** (camada 1: rel 2.37e-1), NAO 1e-7 de drift. **Causa raiz**: o ksplit aplica swiglu sobre os PARCIAIS de gate/up (metade da contracao por rank) — SwiGLU é NAO linear (`silu(parcial)≠silu(full)`), e sem um exchange dos parciais de gate/up ANTES do swiglu (que eu nao fiz), shared_mid/shared_out ficam errados. Alem disso: (a) o par baseline JA dá 25.3 t/s ≈ 1.6× do solo 15.5 — perto do teto ~1.7-1.8× do modelo, entao o P3 nao tem gordura; (b) ksplit medido 22.8 (scalar) → 24.7 (tiled) vs 25.3 baseline = **sem ganho**; (c) mesmo corrigido, o exchange extra de gate/up + o overhead comeria o beneficio de ler metade dos pesos de uma shared de ~12 MB/camada. **Decisao**: REVERTER o ksplit do engine (default-off mas errado = footgun); manter os kernels kslice (Q8_0 batch + tiled, validados rel 1.16e-7/1.22e-7) como primitive generico futuro. | evidencias: dumps /tmp/dump_ksplit vs /tmp/dump_base; logs leader_ksplit{,_tiled}.log + leader_base{,_dump}.log; comparacao via python (max rel por camada) | revert no ds4.c |
| **REVERT f16 kslice**: o shader `vk_matvec_f16_kslice` do stage 1b causou page faults GPU + ring timeout/reset consistentes no test_kslice (20:56+; isolado ao desligar o caso). Não enviado ao repo (kernel que trava GPU após 2 crashes de vídeo hoje). A shared expert do engine é Q8_0 — o stage 2 já usa o Q8_0 kslice; f16 era extra não-bloqueante. | test_kslice limpo (Q8_0 batch rel 1.16e-7, decode ok) | removido |

**Prompts de benchmark:** `/tmp/prompt_350.txt` (≈376 tok, usado em P0/P1) e
`/tmp/prompt_350_oneline.txt` (versão 1 linha do msm prompt). Não estão no repo.

## 3. Estado do working tree (antes do commit deste handoff)

Último commit: `d8c108c` (17/08 20:58). Tudo da sessão 18/08 estava solto:
modificados `ds4_tp.c`, `ds4_vulkan.c`, `vulkan/vk_setup.c`, `ds4.c`, `Makefile`,
`tests/test_vulkan_parity.c`; novos `vulkan/shaders/vk_matvec_f16_tiled.comp(+spv)`,
`tests/test_tp_decode_gates(.c)`, `analysis/p0_pair_analyze.sh`; reorg de docs para
`docs/`; binários de teste rastreados rebuilt (16:32–33). **Este handoff existe para
garantir que nada disso se perca.**

**Estado pós-17:16 (segunda sessão / recuperação):** commits `b650842`+`e58dd88`+...
(P1 fechado); o trabalho P2 (fase 1+2, §2) foi recuperado do working tree solto,
**finalizado e revalidado nesta sessão de recuperação** (parity 1811/0 + suíte segura
toda verde: layer_pack 97/97, gpu_args, tp_arrival_slots, tp_decode_gates,
tp_rdma_bulk, vk_tp, kslice). Tudo commitado: shaders novos
`vk_moe_gather_rowlist.comp`, `vk_moe_pair_swiglu_ot3_rowlist.comp`,
`vk_moe_sum6_rowlist.comp` (+ .spv/.spv.h) e mudanças em `ds4_vulkan.c` +
`tests/test_vulkan_parity.c`. `log/worker*.log` (runtime) NÃO entram no commit.

## 4. Comandos de teste (solo, um run por vez — regra §1)

```bash
# Solo A/B do P1 (f16 tiled). RODAR 1 DE CADA VEZ, free -g >= 86-88 ANTES de cada um:
# baseline:
DS4_VK_F16_TILED=0 nohup ./ds4 --cuda -m ds4flash.gguf -p "$(cat /tmp/prompt_350.txt)" -n 8 --seed 42 -c 32768 > /tmp/p1_solo_base.log 2>&1 &
# tiled (default, sem env):
nohup ./ds4 --cuda -m ds4flash.gguf -p "$(cat /tmp/prompt_350.txt)" -n 8 --seed 42 -c 32768 > /tmp/p1_solo_tiled2.log 2>&1 &
# MEDIR: grep 'prefill:' no log + bloco 'vk ts histogram' do prefill (matvec_f16_spv
# x N deve somar bem menos no tiled; compare o total do estágio f16).

# Solo do P2 (ROWLISTS v2, fase 1+2; env liga gather+pair+sum6 v2a):
nohup ./ds4 --cuda -m ds4flash.gguf -p "$(cat /tmp/prompt_350.txt)" -n 8 --seed 42 -c 32768 > /tmp/p2_solo_rowlist2.log 2>&1 &
# MEDIR: 'prefill:' + histograma — pair_swiglu_ot3_rowlist + sum6_rowlist devem
# dominar o MoE (sum6_rowlist_spv x N somando ~300 ms ou menos vs 3902 ms do velho).
# OBSERVA O DMESG: qualquer 'page fault gfxhub' no ds4 = bug a investigar (17:12).
```

P0 par (quando o par for re-montado): líder foreground + worker no 10.10.10.2 com
log em `~/worker.log`; `DS4_TP_GATE_TRACE=1` + `DS4_VK_TS=1` nos dois; depois
`analysis/p0_pair_analyze.sh leader.log worker.log`.

## 4b. P1 FECHADO (A/B real, mesmo binário — evidência commitada)

`log/evidence-p1-f16-tiled-2026-08-18/` (RESULT.md + p1_solo_tiled2.log + p1_solo_base2.log):

| | baseline `F16_TILED=0` | tiled (default) | Δ |
|---|---|---|---|
| prefill t/s (376 tok) | 14.13 | 15.50 | **+9.7%** |
| estágio `matvec_f16` | 3454.66 ms | 859.8 ms | **−75.1%** |

Parity pós-mudança: **1827/0** (fase 1+2, shape simples + real + TP 60/40).
A/B rodado sem crash (1 run por vez + wait TTM + dmesg limpio).

## 4c. P2 A/B real FECHADO (mesmo binário, 376 tok, seed 42, c=32768)

| | baseline (env=0) | rowlist (env=1) | Δ |
|---|---|---|---|
| prefill t/s | 15.50 | **16.79** | **+8.3%** |
| MoE pair (43 l) | 7435 ms | 6364 ms | −14.4% |
| MoE sum6 (43 l) | 3905 ms | 3114 ms | −20.2% |
| gather pre-pass | — | 0.4 ms | — |
| geração | 8.47 t/s | 8.45 t/s | — |
| continuacao (1a palavra) | "new" | "cargo" | **drift fp documentado** (out rel 1.6e-4 < gate 2e-3, amplificado pelas 43 camadas + KV fp8; mid SEMPRE bit-exato; politica local-golden do plan.md) |

Logs: `/tmp/p2_solo_base.log` (env=0) e `/tmp/p2_solo_rowlist4.log` (env=1).

**Análise de perf (por que +8.3% e nao os +15-25% estimados):** o tráfego
MoE real medido (SIGILO: 96 GB/s): baseline pair 173 ms/layer ≈ x re-read
9.2 GB + gate/up 9.7 GB (sem dedup); rowlist v2a com NR0=16: pair 148 ms/layer
(x 2.3 GB + gate/up 9.7 GB), sum6 72 ms/layer (mid 2.3 GB + down 6.2 GB). O
dedup de gate/up/down **nao materializa**: o working set do expert (7.08 MB)
nao cabe no L2 (2 MB) e a troca x-em-16 KB por workgroup polui a cache entre
hits duplicados — em NENHUMA ordem de grid (testei x=row_group e x=entry). O
ganho real veio da reducao do x/mid re-read (NR0 4→16). **v3 (roadmap):**
fusao por expert com staging em LDS (trava no L2 2 MB/LDS 32 KB do 780M —
precisa tiling bidirecional) ou processar o bloco de rows do expert 1× por
workgroup. O run 17:12 "22.31 t/s" era ARTEFATO do bug offsets[256]
(early-out ~vazio, sem validação de saída); o "cargo" vs "new" confirma que
o run 17:12 tambem divergia (provável saída lixo).

**Nota de segurança:** o run 18:20:32 registrou UM "Not enough memory for
command submission!" na teardown/drena da arena, SEM derrubar o display
(1 run, sem 2ª arena em demanda) — a regra §1 segura o display; a assinatura
isolada na teardown é inofensiva.

## 5. Próximos passos (ordem do audit `18-prefill-eficiencias` §7)

1. ~~**P1**: fechar o A/B real~~ — **FECHADO 2026-08-18** (`log/evidence-p1-f16-tiled-2026-08-18/`).
2. **P2: ROWLISTS v2 expert-major** — **fase 1 (gather+pair), fase 2 (sum6 v2a)
   e A/B real FECHADOS** (commit `5c257d3` + `f` deste handoff): parity
   **1827/0** (incl. shape real 4096/2048/4096 + TP 60/40), prefill **+8.3%**
   (15.50 → 16.79 t/s). O ganho estimado +15-25% nao materializou (ver §4c:
   L2 2 MB vs expert 7 MB ⇒ dedup entre tokens nao rola; o ganho real veio do
   x/mid re-read com NR0=16). **v3 (se quiser mais):** fusao por expert com
   staging LDS/tiling bidirecional — analise em §4c.
3. **P3** k-split do denso no prefill TP (I2) — **fundação (Q8_0 batch + tiled
   kslice kernels, parity 1.16e-7/1.22e-7) FECHADA**; **stage 2 (ksplit no
   engine) REVERTIDO** com evidência (ver §2 P3 row): a comparação numérica
   no par mostrou bug real (swiglu sobre parciais de gate/up é não linear;
   hc_ffn_post difere 10-24%) e o par já está em ~1.6× (perto do teto) — o
   ksplit não compensa. Kernels kslice ficam como primitive para aplicações
   lineares futuras (o out-split do denso de atenção, q/k/v, é linear e
   poderia usá-los se o pair subir de 96 GB).
4. **P4** Sparse-Attention early-exit (`DS4_VK_ATTN_SKIP_TAU`) — **FECHADO 2026-08-18**
   (commit `P4`: parity 1844/0, A/B real skip-rate 41% > gate, bit-exact tau=0).
   Sem ganho a 376 tok (atenção = 21%); **ganho pendente de medir em ctx longo**
   com prompt grande (~32k tok) — o skip real deve cortar `attn_prefill` quando
   ele dominar o prefill.
5. **P5** Comp-KV f16 no Linux (`ds4.c:14963`).

## 6. Pendências curtas

- `dmidecode -t memory` p/ confirmar DDR5-8000 vs 7200 (audit P0-j) — afeta o roofline.
- `log/d/` (runtime) e `log/worker.log` (runtime) NÃO são para commitar; `log/d/` já foi
  adicionado ao `.gitignore`.
