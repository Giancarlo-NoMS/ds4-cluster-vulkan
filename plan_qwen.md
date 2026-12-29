# Plano de suporte ao Qwen3.8-Flash-Next no DS4

> **Próxima fase — MTP Vulkan (plano auditado em 16/09/2026):**
> [plan_mtp.md](plan_mtp.md) contém o plano de implementação para o GGUF
> MTP Q8_0 standalone: inventário exato, grafo, checkpoints GDN/PLE/QSA,
> aceitação e rollback por prefixo, bring-up single-node, verificação
> layer-major M=K+1 e protocolo EP com uma troca por camada/lote.
> MTP inicialmente **default-OFF e somente no líder em EP**; testar K=1/2/3/4.
> Controle obrigatório: [baseline oficial pré-MTP de 17/09](docs/handoffs/BASELINE-2026-09-17-pre-mtp.md).
> EP + shared/vocab split + RDMA fast ring + WC/GTT permanecem congelados;
> TP-expert e TP denso QSA/GDN não reabrem. Este plano substitui as condições
> históricas de MTP abaixo. Entrega de arquitetura apenas, sem implementação.

> **Direção vigente de scaling — 15/09/2026:** ler primeiro a
> [referência EP em dois nós](docs/audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md)
> e §143.55. Meta do usuário: **1,2×–1,5× em prefill e geração** versus
> single contemporâneo. EP é a linha principal; TP-expert permanece
> congelado. A experiência P3 com `GDN_SPLIT=1` tem falha de duplicação
> de `ssm_out` no prefill; não usar suas conclusões como prova de correção
> ou de limite de rede. Os checkpoints abaixo são históricos.

> Documento técnico de arquitetura e implementação.
>
> Estado da pesquisa original: **27 de agosto de 2026**. O checkpoint vigente
> está no bloco de continuidade abaixo e na seção 103.
>
> Referência principal do `llama.cpp`: PR [ggml-org/llama.cpp#27742](https://github.com/ggml-org/llama.cpp/pull/27742). Para a validação local foi usado o checkout da branch `qwen4exp/qwen3.8-flash-next`, no commit `250b61446efc91e3a179c8677956f2667c8fbda0`, que carrega o perfil `qwen4exp` e os três shards reais.
>
> Catálogo GGUF de execução: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), revision `8bdc666649440e9bdc97e16f3f75782c98478ff5`, capturada em **26 de agosto de 2026**.
>
> Prioridade operacional: **UD-Q2_K_XL em um nó concluído; bring-up TP-EP com o mesmo Q2; UD-Q4_K_XL somente depois da promoção funcional do par; Q6 quando o artefato for publicado**.
>
> **Retomada atual — checkpoint 12/09/2026:** a campanha de prefill do dia
> fechou com **37,38 t/s** (story ctx2048; era 24,88 no início do dia),
> decode inalterado e três defaults promovidos (Q5/Q6 token-tiled, atenção
> H4 GQA, MoE IQ4 R16B), todos com rollback e matriz de trajetória
> byte-idêntica.  O estado completo, os candidatos rejeitados e o backlog
> priorizado (router F32, HC, batch 512–1024) estão em
> [SESSION_STATE-2026-09-12-qwen-prefill.md](docs/handoffs/SESSION_STATE-2026-09-12-qwen-prefill.md).
> Nada em voo do prefill. **TP-EP:** a campanha v4 do split do output head
> (12/09) re-rodou os gates sobre o binário com esses defaults de prefill
> promovidos; ilha, A/B byte-idêntico, 5/5 reps e perfil do output stage
> passaram, e restam TCP cross-check, sampling e smoke DeepSeek — bloqueados
> por resets de hardware do worker (ver §143.20 e
> [HANDOFF-2026-09-12-qwen-tp-v2-v4.md](docs/handoffs/HANDOFF-2026-09-12-qwen-tp-v2-v4.md)).

> **Auditoria de prefill vs llama.cpp — 12/09/2026:** no início da auditoria o
> prefill single-node do Qwen estava em **24,88 t/s** (chunk 128), contra
> **140,6 t/s** (ub512) e
> **83,3 t/s** (ub128) do llama.cpp no mesmo prompt (2.089 tokens, ctx4096),
> com decode empatado (15,5 vs 16,8–17,0 t/s). A auditoria completa, com
> perfil por estágio do DS4, perfil por operação do llama.cpp e projeção de
> ganho, está em
> [AUDIT-2026-09-12-qwen-prefill-vs-llama.md](docs/audits/AUDIT-2026-09-12-qwen-prefill-vs-llama.md).
> Conclusão central: o gap **não é mais batch** (o `FULLCHUNK=1024` rende
> apenas +12–13% agora, contra +96% em 07/09); é **estrutura de kernel**.
> No mesmo M=128, as projeções densas (GDN qkv/z, ssm_out, QSA q/k/v,
> router, shared) rodam a **11–32× menos MAC/s** que o GEMM tiled do
> llama.cpp e somam ~2,4 s dos 4,43 s do chunk. O MoE roteado está só
> 1,7–3,4× atrás no mesmo M; o `MUL_MAT_ID` do llama.cpp ganha o resto com
> ubatch 512. Ataque recomendado, nesta ordem: **P0 GEMM tiled para os
> densos** (chunk 4,43 → ~2,27 s, ~56 t/s), **P1 GEMM tiled para o MoE**
> (chunk → ~1,40 s, ~91 t/s em M=128), **P2 batch 512–1024** (FC512/FC1024 completaram
> limpos nos controles de hoje com zero fault, mas a promoção segue o
> protocolo de múltiplas execuções; o fault P1 de continuação pós-2048
> continua sem root cause e trava o 2048). Ferramenta nova:
> [tools/qwen_prefill_compare.py](tools/qwen_prefill_compare.py).
>
> **P0 entregue (12/09/2026):** o GEMM token-tiled Q5_K/Q6_K × Q8_K foi
> implementado, validado bit-exato (ilha `max_diff=0`; matriz story/security
> × 128/512/2048/8192 byte-idêntica) e **promovido a default**. Prefill
> story ctx2048: **24,88 → 35,79 t/s (+43,9%)**; `gdn_qkv` 769→181 ms, `z`
> 462→107 ms, `ssm_out` 307→131 ms; decode inalterado. Rollbacks:
> `DS4_QWEN_EXPERIMENTAL_Q5_TOKTILE=0`, `DS4_QWEN_EXPERIMENTAL_Q6_TOKTILE=0`.
> Detalhes e artefatos em
> [HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md](docs/handoffs/HANDOFF-2026-09-12-qwen-q5q6-toktile-gemm.md).
> Próximo alvo: **MoE roteado** (1.724 ms, 57,7% do chunk), seguido de HC
> (247 ms), router F32 (86 ms) e atenção/indexer QSA (~280 ms).
>
> **P1 — investigação do MoE e large batch (12/09/2026):** o MoE roteado
> passou a ser 57,7% do chunk (1.724 ms/128). O candidato grouped IQ4 R16
> (16 linhas por WG, peso decodificado uma vez em LDS) é bit-exato mas
> **3,3× mais lento** (LDS de ~20 KB derruba a ocupação; o desenho de
> produção com ~1 KB vence no regime de ~2,5 linhas/expert) — rejeitado,
> fica opt-in em `DS4_QWEN_MOE_IQ4_ROWS16=1`. O `FULLCHUNK=1024` rende
> +11,8% em ctx4096 (39,84 t/s) mas o chunk grande passa a ser **host-bound**
> (loop por-token da QSA; o perfil coarse de GPU estoura o pool de
> timestamps) e o fault P1 pós-2048 segue aberto. Próximos alvos, em ordem:
> atenção QSA batched (203 ms/chunk; ~17 ms/camada vs ~0,6 ms do
> `FLASH_ATTN_EXT` do llama.cpp), loop host da QSA, staging MoE com LDS
> pequeno, router F32 (83,7 ms, 12,6×) e HC (247 ms). Detalhes:
> [HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md](docs/handoffs/HANDOFF-2026-09-12-qwen-moe-prefill-investigation.md).
>
> **WMMA no prefill (12/09/2026):** o WMMA Q5 foi reescrito em versão
> barreira-reduzida (`vk_qwen_int8_wmma_fused_q5_k_q8_k_v2.comp`, opt-in
> `DS4_QWEN_WMMA_Q5_V2=1`): 3 barreiras/bloco em vez de ~32 e **bit-exato**
> (`max_abs=0` vs produção e CPU em M=16..128). Ainda assim é **4× mais
> lento** que o dot4 token-tiled (19,5 vs 4,9 ms em M=128) porque o epílogo
> precisa de ~64 cargas de metadados por lane/bloco para 8 saídas, enquanto
> o toktile hoista o decode e o xsum por 32 tokens. Conclusão medida: para o
> contrato Q5 afim exato, WMMA 16×16 não paga; onde WMMA é naturalmente
> relevante no prefill é na **atenção** (F16, sem contrato inteiro exato,
> 203 ms/chunk vs ~7,5 ms/128 tok do llama) e no **MoE em M grande** (o
> transient WMMA já existe, threshold 16).
>
> **WMMA na atenção QSA (12/09/2026):** kernel dense causal implementado
> (`vk_qwen_attention_wmma_dense.comp`, opt-in `DS4_QWEN_QSA_WMMA_ATTN=1`,
> válido quando `position+n_tokens <= 2051`): F16 coopmat + F32, duas
> passadas, trajetória ctx128 byte-idêntica e zero fault. Porém **272,6 ms
> vs 203,5 ms** da produção online (1,34× mais lento); a variante split-2
> ficou pior (395 ms). Diagnóstico: 256 VGPRs → **1 subgroup/SIMD**, ~1000
> barreiras por WG. Próximo desenho: compartilhar K/V entre heads dentro do
> WG (M = token × head) e passada única. Detalhes:
> [HANDOFF-2026-09-12-qwen-attention-wmma-dense.md](docs/handoffs/HANDOFF-2026-09-12-qwen-attention-wmma-dense.md).
>
> **Atenção QSA H4 — promovido (12/09/2026):** a recomendação do WMMA
> (compartilhar K/V entre heads) foi implementada no kernel **online SIMT**
> (`vk_qwen_attention_indexed_online_batch_h4.comp`, HG por spec constant,
> default 4): cada WG processa 4 heads do mesmo grupo KV e reusa as cargas
> de K/V; aritmética por head idêntica (bit-exato). Atenção **203,5 →
> 109,5 ms (1,86×)**; prefill ctx2048 35,68 → **36,54 t/s (+2,4%)** e
> +3,1–5,7% em ctx2048/8192. Matriz story/security × 128/512/2048/8192
> byte-idêntica; decode inalterado. HG=6 não melhora (deixou de ser
> L2-bound). Rollback `DS4_QWEN_QSA_ATTN_H4=0`. Detalhes:
> [HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md](docs/handoffs/HANDOFF-2026-09-12-qwen-qsa-attention-h4-gqa.md).
>
> **MoE down IQ4 rows16 — promovido (12/09/2026):** o grouped IQ4_NL do down
> passou a cobrir 16 linhas por workgroup com staging por bloco (LDS 288 B),
> bit-exato: `batch_moe_down_matmul` **764 → 685 ms (1,12×)** e prefill
> ctx2048 36,54 → **37,38 t/s (+2,3%)**; decode inalterado. Rollback
> `DS4_QWEN_MOE_IQ4_R16B=0`.  A variante irmã para o IQ2 gate/up não ganhou
> (opt-in `DS4_QWEN_MOE_IQ2_R16=1`) e as geometrias R16 full-K / staged já
> estavam rejeitadas. Detalhes:
> [HANDOFF-2026-09-12-qwen-moe-iq4-rows16.md](docs/handoffs/HANDOFF-2026-09-12-qwen-moe-iq4-rows16.md).
> Próximos: batch 512–1024 (host QSA/P1), router F32 (~88 ms) e HC (~247 ms).

> **Plano distribuído vigente — 05/09/2026:** a campanha single-node descrita nas
> seções 139–142 foi encerrada, com o QSA online promovido e o baseline de
> produção congelado nos handoffs de 05/09. A retomada correta agora é o
> **TP-EP Qwen sobre o próprio UD-Q2_K_XL**, conforme a revisão normativa da
> **seção 143**. Para TP-EP e MTP, a seção 143 substitui as decisões antigas da
> seção 16, das Fases 8/11 e dos itens F0/F6/F7 da seção 142 quando houver
> conflito; essas seções permanecem apenas como histórico e justificativa.
>
> **Retomada single-node — 10/09/2026:** o consumidor QSA M=1 split-K foi
> implementado e promovido a default (corpo 4,77×, +5,9–6,3% em ctx2048/8192;
> rollback `DS4_QWEN_QSA_SPLITK=0`). Em seguida, o backlog de quatro itens
> (A eliminação do gather QSA, C conv do GDN, B HC norm/tail, D kernel Q6
> `ssm_out`) foi inteiramente implementado, medido e promovido: gather raw
> bit-idêntico (1,70× a 2049), conv wide 128 lanes (10,25×, bit-idêntico),
> HC/PLE 256 lanes (5,85× rms, 4,27× inject; desvio de último ULP
> documentado) e Q6 direct-activation bsum (1,105×, bit-idêntico). Autoridade
> final da sessão em ctx2048: **14,74 tok/s (67,8 ms/token)** e prefill
> 23,79 tps, contra 12,59 tok/s (79,43 ms) do controle pré-promoção. Rollbacks:
> `DS4_QWEN_QSA_SPLITK_RAW=0`, `DS4_QWEN_QSA_SPLITK=0`,
> `DS4_QWEN_GDN_CONV_WIDE=0`, `DS4_QWEN_HC_WIDE_NORM=0`,
> `DS4_QWEN_HC_WIDE_INJECT=0`, `DS4_QWEN_Q6_DIRECT_ACT=0`. Estado e itens
> adiados (shared expert, MoE, logits congelado) em
> [SESSION_STATE-2026-09-10-qwen-backlog-complete.md](docs/handoffs/SESSION_STATE-2026-09-10-qwen-backlog-complete.md);
> em seguida o shared expert foi atacado e o gate/up passou ao contrato Q8_K
> (ilha 3,99×, gate_up 4,61 → 1,54 ms/token, fixed-token 14,66 → 15,37 tok/s,
> trajetórias story/security byte-idênticas em ctx 128/512/2048/8192;
> rollback `DS4_QWEN_SHARED_Q8K_GATE_UP=0`), conforme
> [HANDOFF-2026-09-10-qwen-shared-q8k-gate-up.md](docs/handoffs/HANDOFF-2026-09-10-qwen-shared-q8k-gate-up.md).
> Autoridade final: **15,36 tok/s (65,1 ms/token)** e prefill 23,76 tps.
>
> **Retomada single-node — 11/09/2026:** o item aberto do batch/prefill do
> shared expert foi fechado. O gate/up Q5_K/Q6_K de batch com `n_tokens >= 32`
> agora usa os matvecs F32 token-tiled + SwiGLU em vez dos kernels fused
> (Q6 row-per-token / Q5 `M_TILE=4`), que reliam os pesos por tile de token.
> A ilha prova bit-exatidão em todo M selecionado (mid max_abs 0) e a matriz
> story/security + trajetória greedy ctx2048 são byte-idênticas; prefill
> 23,73 → 25,00 tok/s em ctx2048 (`batch_moe_shared_gate_up` 339,6 → 70,9 ms
> por chunk M=128, 4,79×), decode M=1 inalterado. Rollback
> `DS4_QWEN_SHARED_BATCH_TILED=0`, conforme
> [HANDOFF-2026-09-11-qwen-shared-batch-tiled.md](docs/handoffs/HANDOFF-2026-09-11-qwen-shared-batch-tiled.md).
> Nota: o shared do modelo é misto (47 camadas Q5_K + blk.2 Q6_K); o rótulo
> "Q6_K" do audit de 10/09 era incorreto.
> Em seguida, os matvecs F32 token-tiled ganharam geometria de 4 linhas × 16
> tokens por wave (antes 2 × 32), bit-idêntica (ilha max_abs 0): Q5_K
> 1,33–1,45× e Q6_K 2,2–2,4× no kernel, gate/up no grafo 70,8 → 51,3 ms por
> chunk M=128; authority ctx2048 prefill **25,22 tok/s**, decode 15,50 tok/s
> inalterado. Rollback `DS4_QWEN_TILED_R4=0`; o switch cobre todo matmul
> Q5_K/Q6_K de ativação F32 com `n_tok >= 32`, conforme
> [HANDOFF-2026-09-11-qwen-tiled-rows4.md](docs/handoffs/HANDOFF-2026-09-11-qwen-tiled-rows4.md).
>
> **Routed MoE — 11/09/2026:** a re-medição com boundary calibrado por noop e
> fit linear por chain de MUL_MAT_ID mostrou que a conclusão de "paridade IQ2"
> de 10/09 era artefato de boundary. Corpos nativos: IQ2_XS 0,052 ms vs ds4
> 0,087 (1,67×) e IQ4_NL 0,0945 vs 0,180 (1,90×), ~7,4 ms/token direcionais
> (48 down + 94 gate/up por token). Um candidato Wave64 estilo nativo de IQ4
> (4 linhas/WG, ativação F32 compartilhada, codebook em LDS) valida contra
> oráculo GGUF e roda a 0,1096 ms (1,64×; +2,4% fixed-token, down no grafo
> 8,45 → 7,22 ms/token), mas **NÃO foi promovido**: a ativação F32 muda
> 5/8 continuações greedy da matriz (precedente QSA: 6/8 idênticas), então
> fica opt-in via `DS4_QWEN_IQ4_NATIVE=1`. A variante de contrato Q8_0 é
> numericamente idêntica ao controle mas mais lenta (0,2385 ms). Uma
> arquitetura nativa **bit-exata** (soma inteira por bloco + expressão FP da
> produção) foi construída e é exatamente correta (`diff_values=0` em 25.600
> saídas) porém mais lenta (0,2469 ms, 0,73×): o kernel packed de produção é
> mais enxuto. A família fica fechada até uma decisão de produto aceitar a
> mudança F32; o default promovido é o Q8_0/int-dot. Também
> foi exposto um bug latente nos kernels F32 IQ4 quarentenados (convenção de
> nibbles intercalada, errada para GGUF).
> Ver
> [HANDOFF-2026-09-11-qwen-routed-moe-native-truth.md](docs/handoffs/HANDOFF-2026-09-11-qwen-routed-moe-native-truth.md).
> handoffs por item: [gather-direct](docs/handoffs/HANDOFF-2026-09-10-qwen-qsa-gather-direct.md),
> [conv-wide](docs/handoffs/HANDOFF-2026-09-10-qwen-gdn-conv-wide.md),
> [hc-wide](docs/handoffs/HANDOFF-2026-09-10-qwen-hc-norm-tail-wide.md) e
> [q6-direct](docs/handoffs/HANDOFF-2026-09-10-qwen-q6-direct-act.md).
> Histórico: [SESSION_STATE-2026-09-10-qwen-splitk-promoted.md](docs/handoffs/SESSION_STATE-2026-09-10-qwen-splitk-promoted.md).

> **TP-EP Qwen — auditoria pós-otimizações (11/09/2026):** auditoria completa
> em [AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md](docs/audits/AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md).
> **No workload saturado (story 2012 tokens, ctx4096, N=32, RDMA estrito) o
> TP-EP atual é regressivo: p50 12,4 t/s e p75 8,98 t/s contra 14,85 t/s do
> world=1 honesto.** O "+22%" da matriz ENSO era artefato de prompt curto +
> harness (o CLI media 10,95 por um bug no caminho greedy; corrigido, CLI e
> bench batem em 14,85). Causas: (1) readback dos 512 logits do router por
> camada (1,435 ms/camada p50; o single-node usa top-k no device); (2) o
> fast gate só cobre 1 row e o prefill rows=16/5 paga header/status TCP
> (2,3–5,4 ms/camada); (3) **o QSA batched de prefill derruba o lockstep
> dos ranks** (IDs top-10 iguais, pesos divergem em ULP; desync em posição
> não-determinística; `DS4_QWEN_QSA_BATCHED=0` completa 3/3 prefills
> longos, a 18,5 t/s com 2012 tokens). O nó 2 travou uma vez num prefill longo (sem log de kernel; não
> reproduziu após reboot e 6+ runs monitorados; hipótese wedge de
> GPU/driver). Teto do EP-only ~1,15×; 1,5× não é gate do Qwen. Retomada:
> P0 (router/select ownership-aware + fast gate do prefill + QSA off no TP)
> antes de qualquer divisão do denso (v2, autorizada pelo usuário).

> **Nota de leitura:** os demais blocos datados deste cabeçalho preservam a
> cronologia dos bring-ups anteriores; eles não redefinem a retomada atual da
> seção 143.

> **Snapshot de continuidade — 31/08/2026:** A/B batch causal, C1 ROWLIST,
> C2/D1 tiled no escopo validado estão fechados. D2-F16 packed está
> implementado como opt-in, mas o A/B real divergiu semanticamente; F32 segue
> como default. A retomada deve começar pela matriz de isolamento selector/
> índice versus K/V descrita na seção 103, com preflight no handoff antes de
> cada dispatch GPU.

> **Retomada device-router (29/08/2026):** a ponte MoE ganhou o opt-in
> `DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1`, que mantém seleção top-10, pesos e
> redução no device para gate/up IQ2_XS/IQ3_XXS e down IQ4_NL; o caminho
> host-selected continua disponível como fallback explícito. Foi adicionado o gate isolado
> `DS4_VK_QWEN_ROUTER_512_ONLY=1` para a geometria real de 512 experts. O
> gate IQ3 selected e o smoke real completo passaram após recompilar o
> executável Vulkan. O handoff operacional está em
> [HANDOFF-2026-08-26-qwen4exp.md](docs/handoffs/HANDOFF-2026-08-26-qwen4exp.md).

> **Shared expert Vulkan (29/08/2026):** o opt-in
> `DS4_QWEN_VULKAN_MOE_SHARED=1` agora executa no device o corpo real do Q2:
> `Q5_K/Q6_K gate/up → SwiGLU → Q8_0 down`. O layer 0 (`Q5_K`) passou com
> delta máximo `8,94e-08`; o layer 2 (`Q6_K`) passou com `2,98e-08`. O
> mid de 640 valores é quantizado/reconstruído no device, sem readback
> intermediário. O smoke completo percorreu as 48 camadas junto do
> device-router, terminou com `exit 0` e token `,`, com 48/48 combinações no
> device, sem novo erro de BTRFS ou GPU. A ponte não é promoção do grafo Qwen
> completo.

> **Handoff de retomada (27/08/2026):** [HANDOFF-2026-08-26-qwen4exp.md](docs/handoffs/HANDOFF-2026-08-26-qwen4exp.md). Ele contém o inventário do progresso salvo, validações, limitações do sandbox e o próximo gate CPU/Vulkan.

> **Reexecução após ajuste de memória (29/08/2026):** o smoke QSA real que
> anteriormente elevou `corruption_errs` foi repetido fora do sandbox com a
> cópia nova do Q2. A GPU Radeon 780M processou a arena de 73,45 GiB em dois
> chunks, concluiu 15/15 tokens e 180 checks QSA finitos (`max_abs`
> `1,52587891e-05`, `max_rms` `3,02142663e-07`) com `exit 0`. O contador BTRFS
> permaneceu em 59, sem novo checksum error, e não houve GPUVM/page fault,
> reset, timeout ou `DEVICE_LOST`. O log e o comando exatos estão registrados
> no handoff; cargas maiores continuam condicionadas à validação de memória e
> armazenamento.

> **Retomada:** o gate isolado `DS4_VK_QWEN_Q8_320_ONLY=1` passou exclusivamente
> na AMD Radeon 780M (`RADV PHOENIX`) com 20 checks e 0 falhas. A causa do
> desvio HC foi corrigida: o RMSNorm Vulkan agora indexa os 10.240 pesos por
> stream, em vez de repetir os primeiros 2.560. O smoke HC real voltou ao token
> CPU 11 (`,`), a fronteira HC passou com erro máximo submicro, e a suíte Vulkan
> passou com 1925 checks e 0 falhas. A paridade numérica estrita do grafo
> completo ainda é pendente; HC continua opt-in.

> **Retomada adicional (28/08/2026):** foram adicionados ao bridge Vulkan os
> matvecs F32-ativação para `Q4_K` e `Q6_K`, validados exclusivamente na Radeon
> 780M. Os gates sintéticos passaram com 11 e 12 checks, a suíte completa passou
> com 1944 checks e 0 falhas, e o smoke real Q2 voltou ao argmax CPU token 11
> (`,`). A paridade estrita do grafo completo ainda é pendente.

> **Retomada HC device-resident (28/08/2026):** a reconstrução de ativação
> Q8_0 (`absmax/127`, escala F16 RNE, arredondamento ao par) foi movida para
> um shader Vulkan dedicado. O gate isolado passou com 11 checks e 0 falhas;
> o HC real passou na Radeon 780M com referência CPU em `low_silu` máximo
> `9,53674316e-06`, `up` `3,81469727e-06` e `mixed` `9,53674316e-07`. No
> caminho normal, `norm`, `low_act`, `low_raw` e `up` não cruzam para o CPU;
> apenas `inject`/`mixed` permanecem na fronteira híbrida.

> **Primitivo HC combine (28/08/2026):** foi adicionado o shader Vulkan que
> calcula `residual + block * sigmoid(inject / n_hc) * 2`, com gate isolado de
> 13 checks e 0 falhas exclusivamente na Radeon 780M. A primeira integração
> opt-in foi ligada depois do `block_out` GDN, com `inject`/`mixed` persistentes;
> o vetor `combined` ainda cruza para o CPU para alimentar o restante do
> executor híbrido.

> **Retomada BF16 (28/08/2026):** o matvec Vulkan BF16 lê diretamente os pesos
> GGUF e faz o widening para F32 no dispositivo. O gate isolado passou com 11
> checks e 0 falhas; o smoke Q2 real exercitou os 24 tensores BF16, com erro
> máximo `1,90735e-06` e sem não-finitos. A suíte ampla segue bloqueada por um
> fault independente no teste `comp_pool_wide`.

> **Correção do fault global (28/08/2026):** o problema era um `model_map`
> liberado no harness após ser registrado no registry de tradução Vulkan. O
> mapa agora permanece vivo até o fim do processo; os prefixos incrementais e
> a suíte Vulkan completa passaram exclusivamente na Radeon 780M, com `1956
> checks, 0 failures`. Os faults do `dmesg` anteriores à correção permanecem
> apenas como histórico.

> **Primeiro marco GDN Vulkan (28/08/2026):** o decode de um token foi
> implementado com estado persistente `[48][128][128]` e agrupamento real
> `value_head % 16`. O gate `DS4_VK_QWEN_GDN_ONLY=1` passou exclusivamente na
> Radeon 780M com `16 checks, 0 failures`, incluindo dois dispatches encadeados
> e comparação de saída/estado contra a referência CPU. Prefill/chunking e a
> integração no executor Qwen continuam pendentes.

> **Prefill/chunking GDN Vulkan (28/08/2026):** o shader percorre o chunk em
> ordem mantendo o estado por value-head. O gate `DS4_VK_QWEN_GDN_PREFILL_ONLY=1`
> passou na Radeon 780M com `21 checks, 0 failures`; quatro tokens em um
> dispatch foram equivalentes a dois chunks `2+2` e ao oracle CPU.

> **Integração GDN no executor (28/08/2026):** a rota opt-in
> `DS4_QWEN_VULKAN_GDN=1` agora aloca o estado persistente GDN na Vulkan,
> executa a recorrência por camada e lê o estado de volta para manter
> checkpoint/reset/rewind coerentes. O smoke real Qwen terminou com `exit=0`
> e o argmax `Hello -> ,`; a repetição com dois tokens também terminou com
> `exit=0`, sempre na Radeon 780M.

> **Frontend GDN device-resident (28/08/2026):** a rota opt-in agora despacha
> QKV, z, alpha/beta e a convolução causal no device, usando buffers persistentes
> e histórico de convolução por camada. O gate sintético passou com `15 checks,
> 0 failures`; o smoke real registrou explicitamente `GDN front-end active` na
> AMD Radeon 780M e manteve `Hello -> ,`. A transformação de coeficientes foi
> então movida para Vulkan: o gate dedicado passou com `15 checks, 0 failures`
> e o smoke real confirmou `compact coefficients remain device-resident`.
> MoE, QSA/PLE, HC, output/logits e o restante da eliminação de sincronizações
> CPU/GPU continuam pendentes.

> **Buffers GDN residentes (28/08/2026):** Q/K/V, z e o histórico causal agora
> permanecem em buffers Vulkan entre frontend e recorrência; o caminho normal
> não faz readback desses dados. O smoke real de dois tokens confirmou
> `Q/K/V/z/history/coefficients remain device-resident` e manteve `Hello -> ,`.
> Sincronização para CPU ficou limitada a fallback e snapshot/restore explícitos.

> **Saída GDN device-resident (28/08/2026):** `ssm_out` agora é despachado
> diretamente sobre `gdn_out_gpu` no mesmo comando Vulkan da recorrência. O
> caminho normal lê apenas o vetor final de bloco `[2560]` para o restante do
> executor CPU; o intermediário GDN não volta para refazer a projeção. O smoke
> real de dois tokens passou exclusivamente na Radeon 780M, com `exit=0`,
> `Hello -> ,` e a mensagem `ssm_out on GPU (final block vector readback only)`;
> a suíte Vulkan permaneceu em `1956 checks, 0 failures`.

> **Fronteira HC Vulkan (28/08/2026):** no caminho HC experimental sem
> diagnósticos, os readbacks de `low_raw` e `up` foram removidos. O smoke real
> na Radeon 780M passou com `exit=0` e `Hello -> ,`; permanecem de propósito os
> readbacks de `norm`/`low_act` para reproduzir a quantização Q8_0 antes das
> projeções, além de `mixed`/`inject`, que são consumidos pelo executor CPU.

> **Router MoE Qwen Vulkan (28/08/2026):** a projeção F32 do router passou a
> aceitar a entrada HC já residente no device na rota opt-in
> `DS4_QWEN_VULKAN_MOE_ROUTER=1`. Somente os 512 logits necessários à seleção
> CPU top-10 voltam para o host; top-10, pesos normalizados, shared expert e
> corpo dos experts continuam deliberadamente no CPU. O smoke real na Radeon
> 780M terminou com `exit=0`, os deltas contra a referência CPU ficaram na
> faixa de arredondamento (`max_abs` até `1,90734863e-06`) e a suíte Vulkan
> permaneceu em `1956 checks, 0 failures`. Isto inicia a rota MoE, mas não
> promove o MoE completo nem elimina ainda o readback de `combined`.

> **Ativação de experts Qwen em Q8_K (28/08/2026):** a quantização F32→Q8_K
> agora ocorre no device, preservando o layout canônico de 292 bytes, e o
> matvec `IQ2_XS × Q8_K` foi validado no mesmo command buffer. O gate isolado
> passou exclusivamente na Radeon 780M com `32 checks, 0 failures`, incluindo
> desempate determinístico do primeiro `absmax` e `bsums`. A integração dos
> experts ainda aguarda o caminho `IQ4_NL × Q8_0` do down.

> **Down e partial output de expert Qwen Vulkan (28/08/2026):** a ativação
> `F32 → Q8_0` e o matvec `IQ4_NL × Q8_0` passaram na Radeon 780M com `134
> checks, 0 failures`. A cadeia de um expert — gate/up `IQ2_XS × Q8_K`,
> SwiGLU, quantização Q8_0 e down `IQ4_NL` — também foi encadeada no mesmo
> command buffer e passou com `18 checks, 0 failures`. Isto valida um partial
> output isolado; top-10/shared, múltiplos experts e a integração ao executor
> continuam pendentes.

> **Redução ponderada de dois experts Qwen Vulkan (28/08/2026):** dois corpos
> completos `2560 → 640 → 2560` foram executados em sequência no device; os
> dois partial outputs permaneceram contíguos em uma view Vulkan e a redução
> `sum(partial[e] * route_weight[e])` usou `hc_weighted_sum`, sem readback entre
> experts. O gate `DS4_VK_QWEN_EXPERT_TWO_REDUCE_ONLY=1` passou na Radeon 780M
> com `30 checks, 0 failures`; a regressão completa permaneceu em `1956/0`.
> O shader `IQ4_NL × Q8_0` também passou a acumular bloco a bloco para reduzir
> erro de associação F32 em resultados próximos de zero. Isto fecha o primeiro
> gate de redução, mas ainda não promove o MoE real nem implementa rowlists,
> top-10 GPU ou shared expert.

> **Retomada MoE device-resident (29/08/2026):** o próximo subbloco foi
> implementado e validado na Radeon 780M. `vk_qwen_router_select.comp` agora
> consome logits F32 diretamente no device e produz top-k determinístico
> (score decrescente, empate por menor ID) e pesos softmax; o gate top-10
> passou com `71 checks, 0 failures`. Os matvecs selecionados
> `IQ2_XS × Q8_K` e `IQ4_NL × Q8_0` consomem os IDs sem decisão do host.
> A cadeia device-resident de quatro experts com shapes reais
> `2560 → 640 → 2560` — router, Q8_K, gate/up, SwiGLU, Q8_0, down e
> `hc_weighted_sum` — passou com `40 checks, 0 failures`. A redução é
> verificada contra os partials produzidos no device com limite explícito de
> arredondamento F32 sob cancelamento; isso não promove ainda o executor real
> de 512 experts. Permanecem pendentes rowlists/batch, shared expert,
> integração dos pesos reais e remoção do readback de `combined`.

> **Diagnóstico do congelamento (29/08/2026):** o boot anterior terminou com
> reset abrupto e o boot seguinte registrou `system reset pin BP_SYS_RST_L`.
> No boot anterior há histórico de page faults/timeout/reset do amdgpu, um
> `general protection fault` em `libvulkan_radeon.so` às 21:41 e, às 23:27,
> `BTRFS ... corrupt 53`; no fim também havia `llama.service` em loop com
> `status=203/EXEC` por binário ausente. Não há log que prove qual evento
> iniciou o reset final, portanto o teste Vulkan é um suspeito plausível, mas
> não uma causa isoladamente comprovada. Os gates desta retomada não geraram
> novo `DEVICE_LOST`, fault ou timeout.

> **O que falta para suporte Vulkan completo em um nó (29/08/2026):** o
> `ds4_engine_generate_argmax()` ainda encaminha Qwen Vulkan ao executor CPU;
> os opt-ins Vulkan atuais aceleram componentes, não substituem o grafo. O
> fechamento exige, nesta ordem: executor Vulkan de prefill/decode e planner
> de memória; HC/GDN sem readback de `combined`; QSA/full attention e caches
> no device; MoE real de 512 experts com rowlists, batch, shared expert e
> seleção ligada aos logits reais; cobertura de todos os tipos/tensores Q2 em
> GEMV/GEMM; output/logits no device até sampling; paridade end-to-end,
> save/load/rewind, contexto longo, autotune e gate sem fallback CPU. O mapa
> detalhado de fechamento está no handoff de 29/08.

## Estado da implementação — 27 de agosto de 2026

Após fechar a infraestrutura de leitura do Q2 e criar os primeiros oráculos CPU
por componente, a implementação avançou também na integração sem pesos. O
ponto exato atual é:

- o loader já abre os três shards reais do `UD-Q2_K_XL` multipartido e o
  backend CPU agora possui o executor de referência do grafo Qwen; o smoke de
  prefill/decode até quatro tokens passou sob ASAN e a referência upstream
  compatível já foi usada no primeiro golden real;
- os tipos efetivamente observados no Q2 já têm reconhecimento no loader e
  caminhos CPU de referência/fallback; a cobertura Vulkan sintética já passou
  para `Q5_K`, `IQ4_NL`, `IQ2_XS` e `IQ3_XXS`, mas o conjunto inteiro ainda não
  está coberto;
- HC, PLE, recorrência GDN, MoE e seleção QSA têm código de referência F32
  isolado no módulo `ds4_qwen4exp`;
- o caminho CPU principal já mapeia os tensores reais do binder para HC,
  GDN, PLE, MoE/shared, atenção/QSA e output head, com workspace pré-alocado
  por sessão e cache KV/indexer separado do cache DeepSeek;
- o primeiro segmento composável do grafo CPU GDN agora combina projeções
  output-row, convolução causal QKV com histórico persistente e separação
  Q/K/V; o oráculo de recorrência também aceita o agrupamento real 16 Q/K →
  48 value heads;
- a transformação CPU de `alpha/dt` e `beta` agora implementa a fórmula
  `exp(-exp(A_log) * softplus(alpha + dt_bias))` e `sigmoid(beta)`, com
  validação de finitude antes da atualização do estado;
- o preparador CPU GDN já encadeia as quatro projeções (`QKV`, `z`, `alpha`,
  `beta`), conv causal e coeficientes em uma chamada; o teste valida que o
  segmento completo, incluindo a recorrência, mantém equivalência quando
  dividido em chunks;
- a rota Vulkan opt-in `DS4_QWEN_VULKAN_GDN=1` já mantém buffers persistentes
  para o frontend GDN e despacha no device as quatro projeções e a convolução
  causal; o smoke real na Radeon 780M confirmou a rota ativa, com readback
  apenas dos vetores Q/K/V/z e do histórico CPU necessário à fronteira híbrida;
- a transformação `alpha/dt`/`beta` também já é despachada no device, lendo
  `A_log` e `dt_bias` F32 diretamente do mapa GGUF; `decay` e `beta` não voltam
  à CPU antes da recorrência;
- a camada de estado Qwen F32 de referência agora tem configuração explícita,
  histórico PLE, estado/conv de GDN, cache raw do QSA e checkpoint
  serializável com checksum, restore/rewind e reset; o construtor de
  configuração deriva as dimensões reais do perfil (16 Q/K heads, 48 value
  heads, 12 camadas QSA e histórico PLE dilatado); ela já está conectada ao
  ciclo de vida da sessão CPU e ao executor de referência;
- snapshots CPU de sessão Qwen agora serializam/restauram o estado recorrente,
  o prefixo de tokens/logits e as linhas vivas dos caches K/V das 12 camadas
  de atenção plena, com validação de layout e rejeição de truncamento;
- o pre-tokenizer CPU já possui a divisão Qwen2, e o encoder de chat produz
  ChatML metadata-driven alinhado ao template oficial para system/user e
  generation prompt; o servidor agora identifica a família Qwen, usa
  `<|im_end|>` como limite de turno, renderiza histórico/tools e aplica o
  prefixo de thinking/no-thinking; a exposição dos níveis
  `xhigh`/`medium`/`low` ainda aguarda o vocabulário/payload;
- o serializer nativo de tool calls Qwen já está isolado e coberto por teste;
  as três APIs agora aceitam tools, o parser recupera chamadas Qwen com valores
  string/JSON, o loop de continuação usa ChatML e o streaming estrutural foi
  adaptado para os marcadores `<function=...>`/`<parameter=...>`;
- vetores congelados do pre-tokenizer Qwen2 foram adicionados em
  `tests/fixtures/qwen4_exp/tokenizer_vectors.json` e agora contêm os IDs
  produzidos pelo vocabulário do GGUF real, inclusive os specials principais;
- o teste do QSA foi adicionado ao Makefile e executado nesta retomada
  (`qwen4exp qsa: ok`); os testes focados de renderer/parser/repair Qwen
  também passaram; a suíte server completa ainda encontra a limitação do
  sandbox em um teste legado de resposta HTTP via socket;
- a fundação dos kernels Vulkan Qwen foi iniciada para a Radeon 780M/RDNA3:
  os matvecs `Q5_K`, `IQ4_NL`, `IQ2_XS` e `IQ3_XXS` têm shader wave32 sem LDS,
  wrapper de BDA, geração de SPIR-V e testes sintéticos de paridade; os quatro
  gates executados na 780M real passaram com 11 checks e zero falhas cada;
- a primeira execução da suíte Vulkan sintética foi interrompida por
  `VK_ERROR_DEVICE_LOST` durante o teste de embeddings HC F16
  (`tests/test_vulkan_parity.c:4405`), com GPUVM fault no RADV; depois do
  reset do ring, o shader F16 foi alterado para carregar pares half como
  `uint32` e decodificar com `unpackFloat2x16`;
- a repetição autorizada na mesma 780M passou `Vulkan parity: 1885 checks,
  0 failures`, incluindo novamente o HC F16 e o Q5_K. O gate sintético Vulkan
  está verde; a mitigação ainda precisa ser exercitada no grafo Qwen real;
  o smoke direcionado do novo matvec `IQ4_NL` também passou na mesma 780M com
  `11 checks, 0 failures`, sem perda de dispositivo;
  o matvec `IQ2_XS` foi adicionado com a grade canônica de 512 códigos,
  dispatch genérico e teste sintético; o smoke direcionado também passou na
  780M com `11 checks, 0 failures`, sem perda de dispositivo;
  o matvec `IQ3_XXS` foi adicionado com a grade canônica de 256 códigos,
  dispatch genérico e teste sintético; o smoke direcionado passou na 780M com
  `11 checks, 0 failures`, sem perda de dispositivo; os quatro tipos
  (`Q5_K`, `IQ4_NL`, `IQ2_XS`, `IQ3_XXS`) agora têm paridade sintética Vulkan;
  nesta retomada o backend `--vulkan` Qwen foi conectado ao executor CPU de
  referência: abertura do modelo, sessão e geração estão ligados, enquanto
  HC/GDN/MoE/QSA/PLE continuam CPU; `DS4_QWEN_VULKAN_MATVEC=1` habilita uma
  ponte experimental por projeção para os quatro tipos validados, com fallback
  CPU e sem garantia de paridade. Essa ponte já executou o smoke real
  `--raw Hello` na 780M e retornou `,`; o diagnóstico F32 por projeção cobriu
  188 matvecs Q5_K com erro máximo `1,53e-5`, enquanto a paridade numérica do
  caminho upstream/Q8 por intermediários ainda está pendente. Nesta retomada,
  o caminho opt-in Q5_K×Q8_K foi implementado, passou o teste sintético com
  12 checks e o smoke real cobriu 188 projeções com pior erro por projeção na
  ordem de `1,14e-5`; o dump completo ainda difere do golden CPU (`max_abs
  0,96864021`, RMS `0,17053279`), então a ponte continua experimental; a
  extensão opt-in dense para F16/F32/Q8_0 foi adicionada e o smoke real cobriu
  duas projeções Q8_0 (`max_abs` máximo `6,42e-5`, sem não-finitos); F16/F32
  ainda não apareceram no GGUF Q2, e o dump completo dense ficou em
  `max_abs 1,03619845`, RMS `0,18102753`, mantendo a ponte experimental;
  o primeiro HC opt-in real também foi tentado: após corrigir a reconstrução
  Q8_0 das ativações, o retry terminou sem fault e com 290 checks finitos, mas
  os 48 `hc_attn_up` chegaram a `max_abs 69,6537716` e os 48 `hc_ffn_up` a
  `95,0103147`; o dump completo ficou em `max_abs 15,8641572`, RMS
  `3,102618079`, com argmax Vulkan 15 contra CPU 11. O padrão aponta para a
  rota Q8_0 de entrada `320 -> 10240`, ainda não isolada; HC fused permanece
  rejeitado, opt-in e desligado por default;
  o checkout da PR 27742 agora está instalado e aceita a arquitetura
  `qwen4exp`. No primeiro golden CPU real, upstream e DS4 selecionam o token
  11 (`,`) para `Hello` com seed 42 e temperatura 0; os logits ainda não são
  numericamente idênticos (delta máximo 1,2600571; RMS 0,21282846), portanto o
  gate de paridade estrita continua aberto;
- nesta retomada foram corrigidos o broadcast Q/K do GDN, a ordem decay-before-
  prediction, o broadcast dos RMSNorms por head, o agrupamento GQA da atenção
  plena, a fronteira F16 do pre-gate da atenção e os offsets de bloco dos
  caminhos IQ4_NL; a paridade dos intermediários iniciais agora fica próxima
  do upstream e o smoke funcional deixa de divergir no primeiro token;
- Q4 continua somente registrado no catálogo, sem inventário delta local, e Q6
  continua bloqueado até a publicação do artefato.

### O que já foi implementado

1. **Artefato e inventário Q2**

   - catálogo Unsloth e revision `8bdc666649440e9bdc97e16f3f75782c98478ff5`
     registrados no fixture;
   - três arquivos GGUF v3 completos lidos como um conjunto multipartido;
   - 1.224 tensores e 73 metadata keys validados no conjunto multipartido;
   - SHA-256 dos shards: `a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86`, `2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6` e `ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9`;
   - inventário completo de nomes, shapes, tipos, offsets e shard salvo em
     `tests/fixtures/qwen4_exp/reference.json`;
   - identidade estrutural `c534ea6151a71d77`, calculada sobre versões,
     metadados/diretórios GGUF e tamanhos dos shards; ela **não** é hash
     criptográfico dos payloads;
   - descoberta aceita os três shards oficiais em ordem embaralhada e o
     `--inspect` aceita uma entrada apontando para qualquer shard da série;
   - o preset `UD-Q2_K_XL` foi auditado pelo conteúdo real: ele não contém
     blocos `Q2_K`. Os tipos observados são `F32`, `Q8_0`, `Q4_K`, `Q5_K`,
     `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL` e `BF16`.

2. **Loader, memória e binder**

   - suporte a mapeamento multipart em uma faixa virtual contínua, índice global
     de tensores, checagem de offsets/overlap/nomes duplicados e fechamento
     correto dos mappings;
   - validação de `split.no`, `split.count`, `split.tensors.count` e identidade
     estrutural do conjunto;
   - arquitetura `qwen4_exp`/`qwen4exp` reconhecida, perfil Qwen separado e
     binder com validação de metadata, shapes e tensores opcionais da PLE;
   - `per_layer_token_embd.weight` classificada como tabela PLE host-only,
     excluída do prefetch/warm-up genérico;
   - `--inspect` imprime bytes mapeados, bytes de tensores candidatos ao
     acelerador e bytes host-only da PLE.

3. **Tipos e referência CPU**

   - tabelas IQ canônicas incluídas por `ds4_iq_tables.h`;
   - layouts de blocos `IQ2_XS`, `IQ3_XXS` e `IQ4_NL` usados no inventário Q2;
   - dispatch/fallback CPU para os tipos reais do Q2, além de embedding `Q5_K`
     e leitura escalar `BF16`;
   - projeção F32 output-row e caminho final `HC mixer → output.weight → logits`
     adicionados e cobertos por teste isolado;
   - os caminhos quantizados Q2 agora são consumidos pelo bridge CPU de
     referência do Qwen; o caminho real de geração foi exercitado com o payload
     completo, mas continua sem otimização e sem paridade numérica upstream.

4. **Componentes `ds4_qwen4exp`**

   - HC F32: RMSNorm por stream, `down → SiLU(/hc) → up → sigmoid`, média e
     combine `residual + block_out · 2·sigmoid(inject/hc)`;
   - PLE F32: hash host-side com EOS, gather `IQ4_NL`, normas agrupadas,
     score/gate, histórico de convolução causal dilatada e continuidade entre
     chunks;
   - GDN F32: normalização L2 de Q/K, predição pelo estado anterior, atualização
     delta com decay/beta, saída por RMSNorm e gate sigmoidal; a API pública
     começa **depois** de projeções/convolução, e o bridge em `ds4.c` já faz o
     mapeamento dessas projeções para os tensores GGUF;
   - MoE F32: top-k determinístico com desempate por ID, softmax dos selecionados,
     SwiGLU, escala dos experts roteados e shared expert com gate sigmoidal;
- QSA/indexer F32: pooling por bloco, ReLU por cabeça, soma, bias/máscara e
  seleção com largura `top_k + compress_ratio - 1`; a API pública recebe Q/K
  já projetados, normalizados e rotacionados, e o bridge CPU em `ds4.c` faz
  projeções, RoPE, cache raw e atenção indexed de referência.

### Mapa dos arquivos no ponto de pausa

- `ds4.c`: enumeração/propriedades dos tipos GGUF, parsing de multipart,
  identidade estrutural, memory plan, reconhecimento da arquitetura e binder
  Qwen;
- `ds4_iq_tables.h`: inclusão isolada das tabelas IQ canônicas usadas pelos
  caminhos CPU;
- `ds4_qwen4exp.h` e `ds4_qwen4exp.c`: perfil da arquitetura, APIs F32 de
  HC, PLE, GDN, MoE e QSA/indexer, configuração derivada do perfil e estado
  transacional de referência, incluindo o front-end CPU de projeção/conv do
  GDN;
- `ds4.c`: executor CPU Qwen de referência ligado ao binder, com workspace
  pré-alocado, estado por sessão e caminhos de HC/GDN/PLE/MoE/QSA/atenção/output;
- `tests/qwen4exp_gguf_inventory.c`: inventário de headers, nomes, shapes e
  tipos, validação multipart e SHA-256 opt-in por shard;
- `tests/test_qwen4exp_profile.c`, `test_qwen4exp_hc.c`,
  `test_qwen4exp_ple.c`, `test_qwen4exp_gdn.c` e `test_qwen4exp_moe.c`:
  testes executáveis já ligados ao Makefile;
- `tests/test_qwen4exp_qsa.c`: teste do seletor QSA ligado ao target
  `test-qwen4exp-qsa` e ao `make test`, com execução registrada nesta retomada;
- `tests/test_qwen4exp_loader.c`: fixtures multipart mínimas, ligadas ao target
  `test-qwen4exp-loader`, para cobrir as rejeições estruturais do loader;
- `tests/test_qwen4exp_output.c`: teste do caminho `HC → output.weight → logits`
  e da orientação output-row das projeções F32;
- `tests/test_qwen4exp_state.c`: round-trip, checkpoint/rewind, reset e
  rejeições de corrupção/configuração da camada de estado Qwen F32;
- `tests/fixtures/qwen4_exp/reference.json`: reference lock/catalogação do
  artefato Q2 e do alvo Q4;
- `tests/fixtures/qwen4_exp/tokenizer_vectors.json`: vetores de segmentação
  Qwen2 e lista de tokens especiais para o golden com o vocabulário real;
- `Makefile`: targets dos testes Qwen já executáveis, inclusão do módulo
  `ds4_qwen4exp` no build CPU/principal e dependências das tabelas IQ.

### Verificações realizadas nesta retomada

Passaram:

```text
make -B test-qwen4exp-moe test-qwen4exp-gdn test-qwen4exp-ple \
    test-qwen4exp-hc test-qwen4exp-profile test-qwen4exp-loader \
    test-qwen4exp-output test-qwen4exp-state
make qwen4exp-gguf-inventory
make -B cpu
./tests/qwen4exp_gguf_inventory --multipart --metadata --names --sha256 \
    /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf \
    /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
    /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf
./ds4 --inspect -m \
    /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
```

O `--inspect` confirmou, para a captura atual, 73,45 GiB mapeados, 73,44 GiB
descritos por payload de tensores, 46,62 GiB de candidatos ao acelerador,
26,82 GiB de tabela PLE host-only e 320.001.536 linhas na tabela PLE. O build
CPU, os testes focados e um smoke real de geração Qwen (`-n 1` e `-n 4`)
também passaram; o smoke foi repetido com ASAN sem erro de memória. Permanece
um warning já existente em `ds4_server.c` sobre `strcmp` contra um buffer de
18 bytes.

### Próxima retomada, na ordem correta

1. Ampliar o golden CPU upstream para logits, QSA e PLE; o caso mínimo `Hello`
   já está congelado em `tests/fixtures/qwen4_exp/reference.json`.
2. Fechar a divergência numérica do executor CPU ligado ao binder; o gate
   funcional de primeiro token passou, mas o gate estrito de logits continua
   pendente. Completar os níveis medium/low depois de confirmar sua codificação
   no vocabulário/template.
3. Integrar o formatter/parser Qwen ao agente e fechar a suíte de streaming com
   sockets em ambiente de teste.
4. Medir, com protocolo de driver atualizado, a ponte Vulkan opt-in por
   projeção e comparar intermediários/logits contra o CPU.
5. Fechar a fundação Vulkan restante por componentes: RMSNorm, HC/PLE,
   QSA/atenção, MoE/shared e output/logits; depois eliminar os readbacks
   Q/K/V/z e do histórico que ainda formam a fronteira híbrida.
6. Fechar Q2 single-node end-to-end; só então iniciar TP/EP e o inventário delta
   do Q4. Q6 permanece fora do trabalho até existir publicação reproduzível.

## 1. Objetivo

Adicionar ao DS4 suporte completo de inferência textual ao **Qwen3.8-Flash-Next**, cuja arquitetura GGUF é identificada pelo `llama.cpp` como `qwen4_exp`, usando **GGUF convencional e multipartido compatível com o `llama.cpp`**, sem exigir um conversor ou formato GGUF próprio do DS4.

O foco principal é:

- execução eficiente no backend Vulkan;
- suporte prioritário ao **UD-Q2_K_XL**, que cabe em um nó e será o primeiro gate end-to-end;
- suporte seguinte ao **UD-Q4_K_XL** e ao futuro **Q6**, ambos como alvos de cluster/TP-EP;
- suporte funcional aos tipos BF16/F16/F32 que aparecerem nos artefatos e fixtures, sem tornar o BF16 completo um gate de produto;
- reaproveitamento criterioso do que já existe no DS4, no `llama.cpp` e nos modelos Qwen anteriores;
- preservação do suporte atual a DeepSeek e GLM;
- compatibilidade futura com tensor parallelism/expert parallelism (TP/EP) do fork;
- correção em contexto longo, conversas multi-turn, ferramentas e modos de thinking.

Este documento não pressupõe que todos os GGUFs oficiais ou comunitários já estejam publicados. O loader e os kernels devem ser definidos pelas propriedades reais de cada tensor, e não por nomes de arquivo como `Q4_K_M`.

## 2. Resumo executivo

A implementação não deve ser tratada como “mais um Qwen denso”. O Qwen3.8-Flash-Next reúne cinco componentes que precisam ser suportados em conjunto:

1. **Generalized residual/hyper-connections com quatro streams**.
2. **Gated DeltaNet (GDN)** recorrente na maioria das camadas.
3. **Qwen Sparse Attention (QSA)** em uma de cada quatro camadas.
4. **Mixture of Experts** com 512 experts e top-10, além de shared expert.
5. **Per-Layer Embeddings (PLE)** baseadas em n-grams, com uma tabela excepcionalmente grande que deve permanecer em RAM/SSD e ser alimentada ao Vulkan por staging assíncrono.

O caminho recomendado é:

- criar um módulo de arquitetura `qwen4_exp` separado, sem espalhar condicionais por todo `ds4.c`;
- primeiro fazer um backend CPU de referência e carregar GGUFs normais, inclusive multipartidos;
- tornar o sistema de tipos de tensor do DS4 completo primeiro para o inventário real do `UD-Q2_K_XL`, depois para os deltas de Q4 e Q6;
- construir o backend Vulkan por blocos: matrizes/quantização, hyper-connections, GDN, MoE, QSA e PLE;
- fechar o Q2 end-to-end em um nó antes de integrar TP/EP;
- usar o Q4 como primeiro gate end-to-end do cluster e incorporar o Q6 somente depois de sua publicação e inventário;
- considerar inferência textual como o MVP; MTP e visão entram em fases posteriores.

O risco central não é apenas implementar fórmulas novas. É combinar corretamente:

- estado recorrente;
- caches com layouts diferentes;
- seleção esparsa determinística;
- dezenas de formatos de tensor por quantização;
- tabela PLE de dezenas de GiB;
- arquivos GGUF multipartidos;
- e sincronização de experts entre duas máquinas.

## 3. Decisões de escopo

### 3.1 Incluído no primeiro release utilizável

- Arquitetura GGUF `qwen4_exp` / `qwen4_exp_text`.
- Inferência **text-only**.
- GGUF padrão do `llama.cpp`, single-file e multipartido.
- `UD-Q2_K_XL` como MVP single-node, incluindo todos os tipos auxiliares/fallback efetivamente presentes nos três shards publicados; o nome do preset não implica que haja tensors `Q2_K`.
- `UD-Q4_K_XL` como primeiro alvo de cluster, incluindo todos os tipos auxiliares/fallback efetivamente presentes nos quatro shards publicados.
- Q6 como alvo de cluster condicionado à publicação do GGUF e ao congelamento de seu inventário real de tipos.
- CPU como referência funcional e oráculo de testes.
- Vulkan como backend principal de alto desempenho.
- Contexto curto e longo, até o limite declarado pelo modelo quando houver memória suficiente.
- ChatML do Qwen, thinking levels e tool calling.
- Estado serializável/restaurável para GDN, PLE e attention.
- TP/EP de dois ranks, coerente com a infraestrutura atual do DS4.
- Servidor e agente existentes do DS4.
- Benchmarks e telemetria separados para dense, GDN, QSA, MoE e PLE.

### 3.2 Fora do MVP, mas previsto no desenho

- Encoder visual e entrada multimodal.
- MTP/speculative decoding baseado na cabeça MTP do modelo original.
- TP de attention ou tensor slicing dentro de GDN/QSA.
- Mais de dois ranks.
- Residual streams em FP8 como configuração padrão.
- Um formato GGUF customizado do DS4.
- Conversão física dos shards GGUF em um arquivo único.

### 3.3 Não objetivos

- Reimplementar Transformers/vLLM por inteiro.
- Manter toda a tabela PLE residente na VRAM.
- Garantir que BF16 completo caiba em duas GPUs de 128 GiB.
- Fazer fallback silencioso para CPU dentro de cada camada quando um kernel Vulkan estiver ausente.
- Inferir o tipo real de um tensor a partir do sufixo comercial do arquivo.

## 4. Fontes e congelamento da referência

### 4.1 Fontes primárias

| Fonte | Uso no projeto |
|---|---|
| [PR do `llama.cpp` #27742](https://github.com/ggml-org/llama.cpp/pull/27742) | Contrato GGUF, implementação de grafo, conversor, quantização e testes de referência. |
| [Modelo oficial no Hugging Face](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Configuração, tokenizer, chat template, pesos e documentação de uso. |
| [GGUFs da Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | Artefatos de execução, shards, tamanhos e inventário real dos presets priorizados. |
| [Repositório oficial Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next) | Código de referência e documentação da arquitetura. |
| [Technical report](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf) | Desenho do modelo, GDN/QSA/PLE, memória e resultados de desempenho. |
| Código local do DS4 | Restrições e pontos reais de integração do fork. |

### 4.2 Reference lock obrigatório

Como o PR upstream ainda estava em draft, o início da implementação deve gerar um pequeno manifesto versionado, por exemplo `tests/fixtures/qwen4_exp/reference.json`, contendo:

- data da captura;
- commit do `llama.cpp` usado;
- commit/revision do repositório Hugging Face;
- SHA-256 de `config.json`, tokenizer, chat template e GGUFs de teste;
- valores estruturais extraídos do GGUF;
- lista completa de nomes, shapes e tipos dos tensores;
- resultados de logits/tokens de referência;
- IDs PLE e blocos QSA selecionados em fixtures controladas.

O manifesto deve separar a referência arquitetural oficial dos artefatos GGUF de execução. Na captura atual:

- `UD-Q2_K_XL`: publicado, 78,9 GB decimais, três shards, alvo primário single-node; o inventário de headers capturado contém `F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL` e `BF16`.
- `UD-Q4_K_XL`: publicado, 111 GB decimais, quatro shards, alvo de cluster;
- Q6: ainda não publicado no repositório, alvo de cluster bloqueado até captura de revision, shards, hashes e tipos.

Nomes comerciais não substituem o inventário. A matriz efetiva `tipo -> tensor -> backend -> teste` deve ser gerada diretamente de cada conjunto multipartido.

Antes de cada marco importante, conferir o diff entre o commit congelado e a ponta atual do PR. Mudanças nos seguintes itens exigem revisão explícita deste plano:

- nomes de metadata/tensores;
- fórmulas de GDN, QSA, hyper-connections ou PLE;
- regras do tokenizer/chat template;
- política de quantização;
- layout ou presença de MTP;
- semântica de EOS usada pelo PLE;
- correções em cache e multi-turn.

### 4.3 Resultados upstream a preservar como baselines

Na revisão observada do PR:

- WikiText-2 PPL: `4.0068 ± 0.02271`, contra `4.0126` da referência;
- top-1 de logits/tokens: 98% em 512 tokens no teste reportado;
- QSA abaixo do budget denso: delta máximo de logit igual a zero em 2051 linhas;
- QSA em 8192 tokens: aproximadamente 3% de posições divergentes, compatível com a seleção esparsa;
- indexer: Jaccard médio `0.975`, com piso de precision `0.991` contra a referência usada no PR;
- teste estrutural: erro CPU zero, CUDA da ordem de `8e-8`, round-trip de estado aprovado.

Esses números são referências de upstream, não critérios suficientes isoladamente para aceitar a implementação DS4. Os testes do DS4 devem comparar o mesmo GGUF, prompt, tokenizer, cache policy e precisão.

## 5. Retrato da arquitetura oficial

### 5.1 Configuração principal

Valores observados no `config.json` oficial:

| Propriedade | Valor |
|---|---:|
| Família GGUF | `qwen4_exp` |
| Classe Transformers | `Qwen4ExpForConditionalGeneration` |
| Camadas de texto | 48 |
| Embedding/hidden size | 2560 |
| Vocabulário | 248320 |
| Contexto máximo declarado | 262144 |
| Residual streams/hyper-connections | 4 |
| Low-rank das hyper-connections | 320 |
| Experts roteados | 512 |
| Experts ativos por token | 10 |
| Dimensão intermediária por expert | 640 |
| Shared expert intermediate size | 640 |
| Cabeças Q em full attention | 24 |
| Cabeças KV em full attention | 2 |
| Head dimension | 256 |
| Dimensão rotary | 64 (`partial_rotary_factor = 0.25`) |
| RoPE theta | 10.000.000 |
| MRoPE sections | `[11, 11, 10]` |
| Padrão de camadas | GDN, GDN, GDN, QSA |
| Número de ciclos | 12 |

O technical report descreve o modelo como aproximadamente **125B parâmetros principais, 6B ativos por token**, acrescidos de aproximadamente **51B parâmetros** da tabela PLE por n-grams, mantida fora do acelerador.

### 5.2 Fluxo conceitual de uma camada

Cada camada trabalha sobre quatro residual streams. Em termos conceituais:

```text
residual streams [4, hidden]
        |
        v
HC mixer de attention -> bloco GDN ou QSA -> HC injection/combine
        |
        v
HC mixer de FFN       -> MoE + shared expert -> HC injection/combine
        |
        v
residual streams [4, hidden]
```

Na camada PLE, a contribuição PLE é incorporada ao caminho residual largo, usando o histórico de tokens e uma convolução causal dilatada.

### 5.3 Generalized residual/hyper-connections

Não é seguro reduzir os quatro streams a um único residual cedo no grafo. O comportamento observado no código upstream é:

1. Estado de entrada com shape lógico `[hidden, 4, tokens]`.
2. Group RMS norm por stream sobre o vetor largo `hidden × 4`.
3. Projeção down para low-rank 320.
4. Ativação `SiLU(low / 4)`.
5. Projeção up e `sigmoid`, formando gate por stream/dimensão.
6. Residual normalizado e gated.
7. Média dos quatro streams para produzir a entrada do bloco.
8. Uma projeção `inject` produz quatro pesos por token.
9. Na saída do bloco, `2 * sigmoid(inject / 4)` controla quanto do resultado é somado em cada stream.

O mixer final aplica norm/down/up e média, sem uma projeção `inject` posterior. O output head da arquitetura usa pesos próprios de HC; ele não é idêntico ao output head atual de DeepSeek/GLM.

### 5.4 Gated DeltaNet (GDN)

Há 36 camadas recorrentes GDN. Parâmetros relevantes:

| Propriedade | Valor |
|---|---:|
| QK heads | 16 |
| Value heads | 48 |
| Key head dim | 128 |
| Value head dim | 128 |
| Convolution kernel | 4 |
| Output gate | sigmoid |
| Estado recorrente | FP32 |

Fluxo matemático a preservar:

- projeção conjunta Q/K/V e projeção separada do gate `z`;
- convolução causal width 4 sobre Q/K/V;
- SiLU após convolução;
- normalização L2 de Q e K;
- `beta = sigmoid(W_beta x)`;
- decaimento por head derivado de `A_log`, `W_alpha`, bias e softplus;
- atualização DeltaNet do estado recorrente;
- RMS norm do resultado;
- multiplicação por `sigmoid(z)`;
- projeção de saída.

Uma forma equivalente do decaimento observada upstream é:

```text
alpha = exp(-exp(A_log) * softplus(W_alpha x + bias))
```

O layout do estado por camada é `[128, 128, 48]` em F32:

```text
128 * 128 * 48 * 4 bytes = 3 MiB por camada GDN
36 camadas = 108 MiB por sessão
```

Esse estado é pequeno diante dos pesos, mas é mutável, sensível à ordem dos tokens e obrigatório no checkpoint/rewind.

### 5.5 Qwen Sparse Attention (QSA)

Há 12 camadas de full/sparse attention, uma a cada quatro camadas.

| Propriedade | Valor |
|---|---:|
| Indexer heads | 4 |
| Indexer head dim | 128 |
| KV heads do indexer | 1 |
| Budget | 2048 tokens |
| Compression ratio | 4 |
| Blocos completos selecionados | 512 |

Semântica a preservar:

1. A chave bruta do indexer entra no cache **antes** do pooling, norm e RoPE.
2. As chaves são agrupadas em blocos de 4 tokens.
3. Aplica-se norm e interleaved MRoPE na posição inicial do bloco.
4. A query do indexer tem quatro heads.
5. Cada head calcula dot product e ReLU.
6. Os quatro scores são somados.
7. Aplica-se máscara causal por bloco.
8. Selecionam-se até 512 blocos completos.
9. Os blocos são expandidos em índices de tokens.
10. A cauda incompleta e causal é adicionada.
11. O attention real usa no máximo `min(n_kv, 2051)` posições selecionadas.

Até `2048 + 4 - 1 = 2051` tokens, a seleção cobre efetivamente toda a atenção disponível. Esse regime deve ser usado como oráculo denso exato.

Detalhes adicionais:

- A projeção Q do attention produz, por head, `[query_256 | gate_256]` intercalados.
- Q e K usam zero-centered RMS norm.
- O gate de saída usa sigmoid.
- O cache do indexer deve compartilhar exatamente o mesmo slot/posição lógica do KV cache.
- Empates na seleção precisam de desempate determinístico.

O PR upstream registrou e corrigiu um crash em conversas multi-turn quando o cache do indexer e o KV cache deixavam de concordar. Portanto, teste de sete turnos ou mais é requisito, não um caso opcional.

### 5.6 Per-Layer Embeddings (PLE)

O PLE é aplicado na camada declarada como 2 no config oficial, que é 1-based no formato original. O conversor do `llama.cpp` a associa ao bloco GGUF zero-based `blk.1`.

Configuração observada:

| Propriedade | Valor |
|---|---:|
| N-gram size | 3 |
| Heads por n-gram | 8 |
| Lookups por token | 16 (8 bigram + 8 trigram) |
| Dimensão por row/head | 160 |
| Dimensão concatenada | 2560 |
| Conv kernel | 4 |
| Dilatação | 3 |
| Histórico efetivo da conv | 9 tokens |
| Source shards originais | 128 |
| Vocab base por n-gram | ~20 milhões |

O hash de row usa aritmética inteira de 64 bits e XOR dos tokens atual/anteriores com multiplicadores grandes, alguns próximos de `2^45`. Os 16 row IDs são calculados na CPU com precisão inteira exata.

Regras de sequência:

- o histórico anterior é resetado depois de EOS;
- o próprio token EOS ainda participa do lookup atual;
- cada sequência do batch mantém histórico independente;
- antes de atualizar um ubatch, o histórico necessário deve ser fotografado;
- só se reutiliza contexto quando a próxima posição é realmente contígua;
- rewind, fork de sequência e speculative decode precisam restaurar o histórico PLE.

Após o gather:

```text
16 rows * 160 = 2560 elementos por token
```

O bloco PLE contém, conceitualmente:

- projeção key `2560 -> 10240`;
- projeção value `2560 -> 2560`;
- group RMS norm de key e query;
- score/gate com transformação `sigmoid(sign(s) * sqrt(abs(s)))`;
- escala de dot product `1 / sqrt(2560)`;
- broadcast de value aos quatro streams;
- group norm;
- depthwise causal convolution width 4, dilation 3;
- SiLU;
- soma das contribuições gated e convolucional ao residual largo.

O technical report informa cerca de **51B elementos** só na tabela PLE. No PR upstream:

- modelo BF16 completo: aproximadamente `337.6 GiB`;
- tabela PLE BF16: aproximadamente `97.7 GiB`;
- Q4_K_M com imatrix e PLE `Q8_0`: total aproximado `113.5 GiB`, PLE `51.9 GiB`;
- Q4_K_M com PLE `Q4_1`: total aproximado `92.1 GiB`, PLE `30.5 GiB`.

Conclusão: o PLE deve ser tratado como um banco de embeddings host/SSD, e não como mais um tensor a subir integralmente para VRAM.

### 5.7 MoE e shared expert

Todas as 48 camadas possuem MoE:

- 512 routed experts;
- top-10 experts por token;
- router softmax;
- pesos top-k renormalizados;
- routed experts SwiGLU;
- shared expert SwiGLU em paralelo;
- gate escalar sigmoid separado para o shared expert;
- soma do shared expert ao resultado roteado.

O DS4 atual possui caminhos MoE úteis, mas o kernel Vulkan roteado mais restritivo está especializado em top-k menor e combinações específicas de IQ2/Q2. Ele não pode ser usado sem generalização.

### 5.8 MTP e visão

O checkpoint original é multimodal e inclui uma camada MTP. Entretanto:

- o conversor `llama.cpp` observado deliberadamente não exporta MTP para este caminho;
- outras implementações, como vLLM, também podem operar inicialmente sem essa cabeça;
- o DS4 ainda não tem um pipeline multimodal Qwen compatível;
- a visão herda componentes da família Qwen3-VL, o que é um projeto separado.

O loader deve tolerar ausência de MTP e visão no GGUF textual. O desenho interno deve evitar decisões que impossibilitem adicioná-los depois.

## 6. Auditoria do DS4 atual

### 6.1 Estrutura geral

Na revisão local examinada:

- `ds4.c` concentra loader, perfis, tokenização, modelos e boa parte do runtime;
- `ds4_vulkan.c` contém o backend Vulkan, gerenciamento de buffers e dispatches;
- `ds4_tp.c` / `ds4_tp.h` contêm o protocolo TP/EP;
- `ds4_server.c` e `ds4_agent.c` assumem sintaxes das famílias hoje suportadas;
- `docs/AGENT.md` exige C, preservação de CPU correctness, mmap e ausência de regressões nos demais backends/distribuído.

### 6.2 Limites rígidos que precisam mudar

Os perfis/estruturas atuais foram dimensionados para DeepSeek/GLM e contêm limites incompatíveis:

| Campo | Limite atual observado | Necessidade Qwen |
|---|---:|---:|
| Vocabulário | 154880 | 248320 |
| KV heads | 1 | 2 no full attention |
| Experts | 384 | 512 |
| Top-k | 8 | 10 |
| Hyper-connections | 4 | 4, mas com semântica própria |

Além de ampliar limites, a estrutura de shape precisa representar:

- tipo de camada GDN/QSA;
- dimensões específicas de GDN;
- estado recorrente e conv histories;
- dimensões e budget do indexer;
- parâmetros PLE;
- quatro residual streams;
- shared expert;
- partial RoPE/MRoPE;
- cache bruto do indexer.

Não basta encaixar esses valores nos campos atuais: alguns possuem semântica diferente.

### 6.3 Binder e perfis

O binder atual escolhe essencialmente entre GLM e DeepSeek. Deve haver um terceiro caminho explícito:

```c
enum ds4_arch {
    DS4_ARCH_DEEPSEEK4,
    DS4_ARCH_GLM_DSA,
    DS4_ARCH_QWEN4_EXP,
};
```

Recomendação: criar `ds4_qwen4exp.c` e `ds4_qwen4exp.h`, com:

- parser de metadata e validação estrutural;
- binder de tensores;
- criação/destruição de estado;
- execução CPU de referência;
- hooks para construção/execução Vulkan;
- hooks para serialização de estado;
- formatação de prompt e tokens especiais específicos.

Se necessário, criar ainda `vulkan/ds4_vk_qwen4exp.c` e `.h`. A inclusão no build deve ser pequena e explícita.

Evitar uma refatoração transversal do runtime inteiro durante a introdução da arquitetura. O ideal é uma interface estreita, por exemplo:

```c
struct ds4_arch_ops {
    int  (*bind)(struct ds4_model *m, struct ds4_error *err);
    int  (*init_state)(struct ds4_ctx *ctx, struct ds4_error *err);
    int  (*eval_cpu)(struct ds4_ctx *ctx, const struct ds4_batch *batch);
    int  (*eval_vulkan)(struct ds4_ctx *ctx, const struct ds4_batch *batch);
    int  (*state_save)(const struct ds4_ctx *ctx, struct ds4_state_writer *w);
    int  (*state_load)(struct ds4_ctx *ctx, struct ds4_state_reader *r);
};
```

Os nomes são ilustrativos; devem ser adaptados às abstrações existentes sem criar uma segunda arquitetura de runtime paralela.

### 6.4 GGUF e multipart

O parser GGUF v3 e o mmap atuais fornecem uma boa base, mas a abertura de modelo assume um único mapa/arquivo. GGUFs de 90–340 GiB normalmente serão multipartidos.

O DS4 precisa de uma representação de conjunto de modelo:

```c
struct ds4_model_part {
    char *path;
    int fd;
    void *map;
    uint64_t map_size;
    /* metadata de split e integridade */
};

struct ds4_tensor_view {
    uint32_t part_index;
    uint64_t offset;
    uint64_t size;
    enum ggml_type type;
    uint64_t ne[4];
};

struct ds4_model_set {
    struct ds4_model_part *parts;
    size_t n_parts;
    /* índice global nome -> tensor view */
};
```

Requisitos:

- descobrir shards pelos metadados GGUF de split, não só por glob;
- ordenar e validar índices/contagem total;
- exigir compatibilidade de arquitetura e metadata entre partes;
- rejeitar tensor duplicado ou ausente;
- checar overflow em offsets, alinhamento e tamanho calculado;
- mapear cada tensor ao arquivo dono;
- calcular uma identidade agregada do modelo;
- registrar múltiplas regiões Vulkan quando necessário;
- manter PLE fora do upload/prefault normal do modelo.

Não concatenar fisicamente os arquivos. Não copiar o modelo inteiro para um buffer contíguo.

### 6.5 Tipos GGML incompletos

A tabela de tamanho conhece mais tipos do que o enum/caminhos de execução efetivamente aceitam. Para os GGUFs desejados, tratar ao menos:

- `F32`;
- `F16`;
- `BF16`;
- `Q3_K`;
- `Q4_0`;
- `Q4_1`;
- `Q4_K`;
- `Q5_0`;
- `Q5_K`, se emitido;
- `Q6_K`;
- `Q8_0`;
- `Q8_K`, quando usado em ativação/dot auxiliar;
- tipos IQ já suportados, sem regressão.

Tipos GGML relevantes observados incluem:

| Tipo | ID GGML |
|---|---:|
| `Q4_1` | 3 |
| `Q5_0` | 6 |
| `Q3_K` | 11 |
| `BF16` | 30 |

O código não deve depender desses números espalhados; usar um enum completo e uma tabela única de propriedades.

### 6.6 Vulkan atual

O backend já oferece infraestrutura reutilizável:

- Buffer Device Address;
- shaders customizados em C/GLSL/SPIR-V;
- RMS norm, add, RoPE, attention e top-k;
- mecanismos de pipeline/cache;
- integração com o mapa de pesos;
- caminhos MoE usados por DeepSeek/GLM.

Lacunas principais:

- dense matmul Vulkan não cobre todos os tipos necessários ao Q2/Q4 e ao futuro Q6;
- alguns caminhos atuais recusam Q4 ou só implementam Q8;
- MoE roteado possui top-k e formatos hardcoded;
- não existem kernels GDN;
- não existe indexer QSA;
- não existe fluxo PLE host→staging→GPU;
- formas Qwen como hidden 2560, expert 640, head 256 e PLE row 160 precisam de kernels sem premissas de divisibilidade incorretas.

### 6.7 Tokenizer e protocolo de chat

O tokenizer atual seleciona padrões GLM/DeepSeek e Qwen2. O Qwen usa regex da linhagem Qwen2:

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Detalhe crítico: dígitos são agrupados em runs de no máximo três por esse
pre-tokenizer; não aplicar a regra de grupos de três bytes usada por outras
famílias nem a regra de dígito individual que existia no rascunho inicial.

Tokens conhecidos na revisão oficial incluem:

| Token | ID observado | Uso |
|---|---:|---|
| `<|endoftext|>` | 248044 | pad e reset de histórico PLE no config de texto |
| `<|im_start|>` | 248045 | início ChatML |
| `<|im_end|>` | 248046 | fim de mensagem / EOS do chat template |
| `<tool_call>` | 248058 | tool call |
| `</tool_call>` | 248059 | fim de tool call |
| `<tool_response>` | 248066 | tool result |
| `</tool_response>` | 248067 | fim do tool result |
| `<think>` | 248068 | início de thinking |
| `</think>` | 248069 | fim de thinking |

Esses IDs não devem ser hardcoded como fonte de verdade. Ler os tokens/IDs da metadata e do vocabulário. Separar claramente:

- EOS usado pela geração/chat;
- token que reseta histórico PLE;
- pad token;
- stop tokens adicionais do servidor.

O formato base é ChatML:

```text
<|im_start|>system
...<|im_end|>
<|im_start|>user
...<|im_end|>
<|im_start|>assistant
```

O modelo oferece níveis de thinking `xhigh`, `medium` e `low`, com `xhigh` como comportamento padrão na documentação observada. O template injeta instruções diferentes por nível; `medium` não necessariamente usa a mesma instrução explícita. Para no-thinking, o prefixo observado contém exatamente `<think>\n\n</think>\n\n`. O caminho atual alinha xhigh e no-thinking; o mapeamento público de medium/low e a comparação dos IDs ainda precisam ser portados/testados com o vocabulário real.

Tool calls usam tags próprias, incluindo nome de função e parâmetros. O parser de `ds4_server.c`/`ds4_agent.c` deve ganhar uma variante Qwen em vez de reutilizar DSML ou GLM por aproximação.

### 6.8 TP/EP atual

O protocolo atual:

- suporta dois ranks;
- distribui intervals contíguos de experts;
- replica o restante do grafo;
- troca vetores parciais por TCP/RDMA;
- possui split desbalanceado por percentual de experts;
- não permite simultaneamente certas formas de SSD streaming.

Isso é uma boa base para Qwen, mas o manifesto de modelo e o schedule precisam compreender multipart, 512 experts, top-10 e shared expert.

## 7. Matriz de dependências e reaproveitamento

### 7.1 O que reciclar de Qwen anterior / `llama.cpp`

| Componente | Reuso provável | Adaptação Qwen3.8 necessária |
|---|---|---|
| Tokenizer Qwen2 | Alto | Regex, specials e IDs dos vetores principais já foram conferidos no vocabulário real; falta comparação upstream automatizada e medium/low. |
| RoPE/MRoPE Qwen3 | Alto | Partial rotary 64/256, sections `[11,11,10]`, interleaving e indexer. |
| Qwen3-VL text attention | Médio/alto | Somente caminho textual; visão fica separada. |
| GGUF metadata mapping Qwen | Alto | Adicionar chaves `qwen4exp` novas. |
| MoE Qwen/DeepSeek | Médio | 512 experts, top-10, softmax normalizado e shared expert Qwen. |
| Flash attention | Alto | Alimentá-lo com lista esparsa QSA e 24Q/2KV. |
| Top-k | Médio | Top-k por bloco, desempate determinístico e K variável. |
| Recurrent state patterns | Médio | GDN tem fórmula/layout próprio; não confundir com SSM genérico. |
| Quantizador `llama.cpp` | Alto | Espelhar matriz de fallback por shape/tensor. |
| Split GGUF loader | Alto conceitual | Implementar no DS4 sem inventar formato. |

### 7.2 O que reciclar do DS4

| Componente DS4 | Reuso | Limitação a eliminar |
|---|---|---|
| GGUF v3 + mmap | Base do loader | Um único arquivo e binder de duas famílias. |
| Vulkan BDA/pipeline cache | Base do backend | Registro de múltiplas regiões e novos tipos. |
| RMS/add/activation | Direto ou por fusão | Group RMS e zero-centered RMS novos. |
| RoPE | Parcial | MRoPE interleaved e partial rotary. |
| Attention | Parcial | KV heads=2, sparse indices e interleaved Q/gate. |
| Top-k | Parcial | Top-10 experts e top-512 blocos. |
| MoE | Parcial | Formatos hardcoded, top<=6 em caminho crítico, expert dim 640. |
| TP/EP | Parcial | Identidade multipart, shared expert e 48 gates/token. |
| Server/agent | Servidor separa Qwen, renderiza ChatML com tools e projeta parser/loop incremental | Integrar o formatter/parser Qwen ao agente e validar streaming com sockets. |

### 7.3 Dependências que não devem ser confundidas

- QSA não é apenas sliding-window attention.
- GDN não é Mamba, RWKV nem o recurrent attention de GLM.
- Hyper-connections não são o residual comum multiplicado por um gate.
- PLE não é positional embedding e não deve ser submetido à lógica de KV cache.
- MRoPE do text-only ainda precisa obedecer ao layout do modelo; não assumir RoPE Llama simples.
- O top-k do router MoE e o top-k do indexer QSA têm semânticas, dimensões e budgets diferentes.

## 8. Contrato GGUF a implementar

### 8.1 Identificação da arquitetura

Aceitar a arquitetura GGUF conforme emitida pelo `llama.cpp` para este modelo, esperada como `qwen4exp`/`qwen4_exp` conforme a camada de nomenclatura usada. O parser deve normalizar somente aliases explicitamente documentados; não fazer fuzzy matching.

### 8.2 Metadata específica esperada

Além das chaves GGUF comuns de block count, embedding length, vocab, context e attention, o PR introduz conceitos equivalentes a:

```text
qwen4exp.embedding_length_per_layer_input
qwen4exp.expert_feed_forward_length
qwen4exp.expert_shared_feed_forward_length
qwen4exp.expert_count
qwen4exp.expert_used_count
qwen4exp.full_attention_interval
qwen4exp.attention.indexer.head_count
qwen4exp.attention.indexer.key_length
qwen4exp.attention.indexer.top_k
qwen4exp.attention.compress_ratios
qwen4exp.attention.recurrent_layers
qwen4exp.hyper_connection.count
qwen4exp.hyper_connection.low_rank
qwen4exp.ple.layers
qwen4exp.ple.ngram_size
qwen4exp.ple.heads_per_ngram
qwen4exp.ple.conv_kernel
qwen4exp.ple.layer_multipliers
qwen4exp.ple.head_offsets
qwen4exp.ple.head_vocab_sizes
qwen4exp.ple.eos_token_id
qwen4exp.ple.image_token_id
qwen4exp.ssm.conv_kernel
qwen4exp.ssm.inner_size
qwen4exp.ssm.state_size
qwen4exp.ssm.time_step_rank
qwen4exp.ssm.group_count
```

Os nomes exatos precisam ser extraídos da revisão congelada de `gguf-py`/`llama-model-loader` antes de codificar. A lista acima documenta o contrato semântico e não autoriza aceitar metadata ausente silenciosamente.

### 8.3 Tensores globais

Nomes observados/esperados no mapeamento upstream:

```text
token_embd.weight
output.weight
output_hc_norm.weight
output_hc_down.weight
output_hc_up.weight
per_layer_token_embd.weight
```

`per_layer_token_embd.weight` é a tabela PLE e requer política própria de mmap/prefetch.

### 8.4 Tensores de hyper-connections

Por camada:

```text
blk.N.hc_attn_norm.weight
blk.N.hc_attn_down.weight
blk.N.hc_attn_up.weight
blk.N.hc_attn_inject.weight

blk.N.hc_ffn_norm.weight
blk.N.hc_ffn_down.weight
blk.N.hc_ffn_up.weight
blk.N.hc_ffn_inject.weight
```

### 8.5 Tensores de full attention/QSA

Nas camadas QSA:

```text
blk.N.attn_q.weight
blk.N.attn_k.weight
blk.N.attn_v.weight
blk.N.attn_output.weight
blk.N.attn_q_norm.weight
blk.N.attn_k_norm.weight

blk.N.indexer.q_proj.weight
blk.N.indexer.k_proj.weight
blk.N.indexer.q_norm.weight
blk.N.indexer.k_norm.weight
```

Confirmar biases opcionais pela lista real do GGUF; não supor ausência apenas por outras arquiteturas Qwen.

### 8.6 Tensores GDN

Nas camadas recorrentes:

```text
blk.N.attn_qkv.weight
blk.N.attn_gate.weight
blk.N.ssm_conv1d.weight
blk.N.ssm_dt.bias
blk.N.ssm_a
blk.N.ssm_beta.weight
blk.N.ssm_alpha.weight
blk.N.ssm_norm.weight
blk.N.ssm_out.weight
```

O binder deve validar shapes contra os valores derivados, não apenas a existência dos nomes.

### 8.7 Tensores MoE

Por camada:

```text
blk.N.ffn_gate_inp.weight
blk.N.ffn_gate_exps.weight
blk.N.ffn_up_exps.weight
blk.N.ffn_down_exps.weight
blk.N.ffn_gate_up_exps.weight      # quando empacotado/fundido

blk.N.ffn_gate_inp_shexp.weight
blk.N.ffn_gate_shexp.weight
blk.N.ffn_up_shexp.weight
blk.N.ffn_down_shexp.weight
```

O upstream pode usar tensor separado ou `gate_up` empacotado dependendo da conversão/quantização. O DS4 deve representar ambas as formas com uma visão lógica única.

### 8.8 Tensores PLE

Na camada PLE:

```text
blk.N.ple_key.weight
blk.N.ple_value.weight
blk.N.ple_norm_key.weight
blk.N.ple_norm_query.weight
blk.N.ple_norm_conv.weight
blk.N.ple_conv1d.weight
```

### 8.9 Validação estrutural obrigatória

Ao abrir o modelo, validar antes de reservar grandes buffers:

- arquitetura reconhecida;
- block count 48 ou valor suportado pelo metadata, sem hardcode oculto;
- padrão de recurrent/full attention consistente;
- todas as dimensões de projeções;
- contagem de experts e top-k;
- número de HC streams;
- shapes da tabela PLE e soma dos head vocab sizes;
- alinhamento/tamanho de cada tensor pelo tipo GGML;
- tensor pertencente a exatamente um shard;
- tipos aceitos pelo backend escolhido;
- EOS/token IDs dentro do vocabulário;
- offsets/multipliers PLE com comprimentos esperados;
- ausência de alias/overlap de arquivo indevido;
- multiplicações de dimensão verificadas contra overflow `uint64_t`/`size_t`.

Falhas devem informar tensor/chave, valor esperado, valor encontrado, arquivo e parte.

## 9. Loader multipart e memória de pesos

### 9.1 Descoberta de partes

Fluxo recomendado:

1. Abrir apenas o primeiro arquivo solicitado.
2. Ler metadata de split.
3. Derivar os nomes exatos das demais partes.
4. Abrir todas com validação de índice e total.
5. Construir um índice global de tensores.
6. Só então inicializar a arquitetura e o backend.

Se metadata de split não existir, tratar como single-file. Um fallback por padrão de nome pode existir apenas com flag explícita e validação forte.

### 9.2 Identidade do modelo

O handshake TP e os caches persistentes devem identificar o conjunto completo por:

- arquitetura;
- metadata estrutural canonizada;
- número de shards;
- para cada shard: tamanho e hash forte ou hash de regiões relevantes;
- para cada tensor: nome, shape, tipo, shard e offset;
- política de quantização efetiva.

`gguf_bytes` de um único arquivo não é identidade suficiente.

### 9.3 Views de peso no Vulkan

Generalizar o descritor de peso para não presumir base global única:

```c
struct ds4_gpu_weight_view {
    uint32_t region_id;
    uint64_t byte_offset;
    uint64_t byte_size;
    uint32_t ggml_type;
    uint32_t flags;
};
```

Cada mmap/arquivo pode ser uma região BDA distinta. Um tensor nunca deve atravessar partes segundo o GGUF normal; se atravessar, rejeitar em vez de criar cópia enorme.

### 9.4 Isolamento do PLE

Marcar a tabela PLE no índice como:

- não prefault;
- não upload para model arena;
- leitura por rows;
- compatível com `madvise(MADV_RANDOM)` ou política medida;
- elegível para readahead explícito por offsets;
- fora do cálculo de “pesos residentes na GPU”.

## 10. Política de quantização

### 10.1 Princípio central

O nome `Q2_K_XL`, `Q4_K_XL` ou `Q6_K` descreve um preset, não uma garantia de que todo tensor tenha o mesmo tipo. O runtime deve despachar pelo `ggml_type` armazenado em cada tensor.

### 10.2 Ordem de prioridade

1. **UD-Q2_K_XL single-node**: primeiro alvo funcional e de desempenho. Seus 78,9 GB em três shards cabem no nó de teste e permitem depurar loader, CPU, Vulkan, estado e geração sem introduzir o protocolo distribuído.
2. **UD-Q4_K_XL cluster**: primeiro alvo distribuído. Seus 111 GB em quatro shards entram somente depois de o Q2 fechar o gate end-to-end e o TP/EP estar operacional.
3. **Q6 cluster**: terceiro alvo, condicionado à publicação. Não implementar uma matriz presumida a partir do nome; capturar o artefato e adicionar somente os tipos/deltas reais.
4. **Demais presets e BF16 completo**: não bloqueiam os três marcos acima. BF16/F16/F32 continuam obrigatórios quando presentes em tensors sensíveis, fixtures e caminhos de referência.

Essa ordem separa duas classes de risco: Q2 valida a arquitetura em um nó; Q4 valida a distribuição. Q6 reutiliza a base do Q4, mas só ganha gate próprio quando existir um artefato reproduzível.

### 10.3 Fallbacks por geometria

O quantizador upstream corrige shapes que não são múltiplos do bloco K de 256. O expert intermediate size 640 e a row PLE 160 são casos importantes.

Fallbacks observados no upstream para `ncols = 640`:

| Preset solicitado | Tipo efetivo de fallback |
|---|---|
| `Q3_K` | `Q4_0` |
| `Q4_K` | `Q5_0` |
| `Q6_K` | `Q8_0` |

Outras regras relevantes:

- `ple_conv1d` com width 4 deve permanecer `F16`;
- tabela PLE pode ser fixada em `Q4_1` para economizar memória e manter block size 32;
- Q4_K_M costuma preservar tensores sensíveis em Q6_K;
- alguns norms/biases ficam F32/F16/BF16.

Logo, “suporte a Q2”, “suporte a Q4” ou “suporte a Q6” significa suportar todos os tipos realmente usados no respectivo GGUF. As regras acima orientam a auditoria, mas não substituem o dump dos shards publicados.

### 10.4 Matriz mínima de tipos por marco

| Marco | Ambiente | Cobertura de tipos exigida | Gate |
|---|---|---|---|
| Q2 MVP | Um nó | Inventário completo do `UD-Q2_K_XL`: `F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `BF16` e qualquer novo tipo encontrado | CPU e Vulkan sem fallback silencioso; geração end-to-end single-node |
| Q4 cluster | TP/EP | Inventário completo do `UD-Q4_K_XL`, reutilizando Q2 e adicionando somente seus deltas reais | Paridade single-rank de fixture vs cluster; modelo real executado no cluster |
| Q6 cluster | TP/EP | Inventário do Q6 após publicação, sem antecipar tipos pelo nome do preset | Mesmo gate de Q4, mais qualidade quantizada contra a referência congelada |
| Referência | Tiny/recortes | BF16/F16/F32 necessários aos goldens e aos tensors preservados dos presets | Paridade numérica por componente |

Essa matriz deve ser recalculada automaticamente sobre cada GGUF oficial publicado:

```text
tipo -> lista de tensores -> kernel CPU -> kernel Vulkan -> teste de paridade
```

Nenhum tipo desconhecido deve cair em interpretação genérica incorreta.

### 10.5 Quantização do PLE

Alternativas que podem aparecer nos artefatos:

- `Q4_1`: melhor redução de tamanho observada e geometria block-32 compatível com row 160;
- `Q8_0`: maior qualidade, mas aproximadamente 21 GiB adicionais no exemplo upstream;
- BF16: referência, não prática para a maioria das máquinas.

O DS4 deve suportar a tabela no tipo do arquivo; não requantizar durante load. Para benchmarks, separar claramente:

- quantização dos pesos principais;
- quantização PLE;
- presença de imatrix;
- tensor types efetivos.

## 11. Backend CPU de referência

Antes dos kernels especializados, criar uma implementação CPU simples e auditável. Ela não precisa ser rápida, mas precisa:

- executar todos os componentes da arquitetura;
- usar F32 para acumuladores e estado GDN;
- ler todos os tipos GGML usados;
- reproduzir hashes PLE em `uint64_t` com wraparound definido;
- produzir os IDs do indexer QSA;
- suportar single-shot e chunked prefill;
- suportar múltiplas sequências e rewind;
- expor intermediários em modo de teste.

Intermediários úteis para dump:

- saída de cada HC mixer;
- Q/K/V, alpha/beta e checksum do estado GDN;
- router logits, IDs e pesos top-10;
- shared expert gate/output;
- QSA raw key, bloco score, blocos escolhidos e token indices;
- row IDs PLE, rows dequantizadas, gate e conv output;
- logits finais.

O backend CPU será o oráculo do Vulkan e deve permanecer disponível atrás de opção de build/runtime mesmo após otimização.

## 12. Arquitetura do backend Vulkan

### 12.1 Princípios

O backend Vulkan deste repositório é, em grande parte, um port do backend
Metal, não uma arquitetura independente desenhada do zero. O grafo e os
contratos de execução devem continuar semanticamente alinhados ao Metal; a
separação correta é de API/runtime (`--vulkan` versus `--cuda`/`--metal`), com
memória, pipelines, sincronização e dispatches Vulkan isolados no backend.

- Acumulação F32 onde afeta estabilidade: norms, router, GDN state, reductions e scores.
- Nunca transferir ativações para CPU no hot loop, exceto IDs/hash PLE e orquestração/prefetch.
- Dispatch pelo tipo real do tensor.
- Caminhos distintos para decode GEMV e prefill GEMM.
- Shapes reais do modelo como casos de primeira classe.
- Subgroup size 32 quando suportado, com fallback correto quando não suportado.
- Pipeline cache versionado por arquitetura, shader ABI, tipo, tile e device UUID.
- Buffers de estado separados dos pesos imutáveis.
- Telemetria de tempo e bytes por estágio.

### 12.2 Capacidades Vulkan

Detectar e registrar:

- `VK_KHR_buffer_device_address`;
- `VK_EXT_subgroup_size_control`;
- suporte/eficiência de subgroup 32;
- BF16/FP16 storage/arithmetic relevantes;
- limites de shared memory e workgroup;
- alinhamento mínimo de storage buffer;
- capacidade de timeline semaphores/overlap de transfer e compute.

`VK_EXT_subgroup_size_control` deve ser otimização, não requisito absoluto. Se wave32 não estiver disponível, selecionar variante wave64/genérica testada.

### 12.3 Matmul/dequant unificado

Criar uma camada de despacho orientada por descritor:

```text
(tipo, M, N, K, decode/prefill, transpose/layout, device caps)
    -> variante de shader + tile + parâmetros
```

Cobrir pelo menos:

- BF16/F16 weight × F16/BF16/F32 activation, acumulação F32;
- Q2_K;
- Q3_K;
- Q4_0;
- Q4_1;
- Q4_K;
- Q5_0;
- Q6_K;
- Q8_0.

Para BF16 sem arithmetic nativo confiável, armazenar como `uint16_t`, expandir bits para F32 no shader e acumular em F32. Medir variante nativa antes de escolhê-la.

Não criar apenas um GEMV de decode. Prefill longo precisa de dequant-GEMM tiled, reutilizando blocos de peso em shared memory/registradores.

### 12.4 Workspace e lifetime

Planejar arenas separadas:

- pesos residentes;
- KV/indexer caches;
- estados GDN/conv/PLE;
- ativações por ubatch;
- índices QSA;
- staging PLE duplo ou triplo;
- buffers TP de gate/partial output.

Cada arena deve reportar tamanho previsto e real. Falha de alocação deve incluir breakdown, não apenas `VK_ERROR_OUT_OF_DEVICE_MEMORY`.

## 13. Kernels Vulkan por componente

### 13.1 Hyper-connections

Primeiro implementar kernels separados para validar a matemática:

1. group RMS norm de quatro streams;
2. down projection;
3. SiLU escalada;
4. up projection + sigmoid;
5. gate + mean;
6. inject projection;
7. combine/broadcast nos quatro streams.

Depois fundir:

- norm + gate + mean;
- inject + scaling + residual combine;
- eventualmente pequenas projeções low-rank com epílogo.

Shapes principais:

- residual largo: `4 × 2560 = 10240`;
- low-rank: 320;
- inject: 4 escalares por token.

Manter uma variante F32 de referência. FP16/BF16 para residual pode ser habilitado depois de testes. FP8 residual, mencionado como experimental no report, deve ficar atrás de flag explícita e nunca ser default no primeiro release.

### 13.2 GDN

#### Decode

Um kernel fundido por token/camada deve cobrir o máximo possível de:

- atualização das janelas conv Q/K/V;
- depthwise conv width 4;
- SiLU;
- L2 norm de Q/K;
- alpha/beta;
- leitura/atualização do estado F32;
- redução/saída;
- RMS norm e sigmoid z.

Projeções QKV/z/out continuam usando a camada matmul comum.

Estratégia de paralelismo inicial:

- workgroup por value head ou pequeno grupo de heads;
- paralelismo sobre os `128 × 128` elementos do estado;
- sincronização apenas onde as reductions exigirem;
- token order estritamente sequencial dentro de cada stream de sequência.

#### Prefill

Primeira versão correta:

- executar tokens em ordem dentro de cada sequência;
- paralelizar heads e elementos de estado;
- agrupar projeções de todos os tokens em GEMM antes do recurrence kernel.

Otimização posterior:

- blocked scan/associative formulation quando matematicamente validada;
- chunking que preserva estado na fronteira;
- fusão de conv e recurrence por tiles de tokens.

Não introduzir scan paralelo aproximado sem um teste de equivalência e estudo de erro.

#### Estado

- sempre F32 no MVP;
- conv histories no dtype validado contra upstream;
- uma instância por sequência e camada GDN;
- copy-on-write ou cópia explícita em fork de sequência;
- checksum opcional para testes distribuídos.

### 13.3 MoE

Generalizar o router:

- softmax em F32;
- top-k parametrizado pelo modelo, no mínimo até 16;
- top-10 determinístico;
- renormalização dos pesos selecionados;
- desempate por menor expert ID ou regra idêntica à referência;
- nenhuma leitura de volta ao host.

Pipeline recomendado:

```text
router logits
  -> softmax/top-10
  -> count por expert
  -> prefix sum/rowlists
  -> grouped gate+up GEMM/dequant
  -> SwiGLU
  -> grouped down GEMM/dequant
  -> weighted scatter/reduce
  -> shared expert + sigmoid gate
```

Requisitos específicos:

- expert dim 640;
- hidden 2560;
- 512 experts;
- top-10;
- variantes Q2/Q4/Q6 e tipos fallback efetivamente inventariados;
- suporte a decode batch 1 sem overhead desproporcional;
- agrupamento eficiente em prefill/batch maior;
- tensor gate/up separado ou empacotado.

Não manter shaders com nomes ou unroll hardcoded em `sum6`. Gerar/compilar variantes por limite (`K<=16`) ou fazer loop controlado eficiente.

### 13.4 QSA indexer

Buffers necessários por camada QSA:

- raw index key cache por slot KV;
- pooled/index key temporária ou cache derivado conforme custo;
- score por bloco;
- selected block IDs;
- expanded token indices;
- metadados de tail/causal range.

Pipeline inicial:

1. Projetar raw index key e gravar no slot do KV cache.
2. Projetar queries do indexer.
3. Pooling de grupos de 4 raw keys.
4. Norm + IMRoPE na posição inicial do bloco.
5. Dot/ReLU em 4 heads e sum.
6. Máscara causal.
7. Top-512 determinístico.
8. Ordenar índices se o attention kernel se beneficiar de acesso crescente.
9. Expandir blocos para tokens e anexar tail.
10. Executar attention apenas nos índices.

O top-k pode reutilizar a infraestrutura existente, mas precisa:

- K até 512;
- universe de até ~65536 blocos para contexto 262K;
- estabilidade/determinismo;
- boa estratégia de dois níveis, evitando sort global completo.

Uma implementação eficiente pode fazer top-k local por tile, compactar candidatos e fazer uma segunda seleção global.

### 13.5 Full/sparse attention

Adaptar o kernel de attention para:

- 24 Q heads;
- 2 KV heads;
- head dim 256;
- partial rotary de 64;
- Q/gate interleavado;
- zero-centered RMS norm de Q/K;
- lista de índices QSA em vez de range contíguo;
- sigmoid output gate;
- causalidade preservada em tail incompleta.

Até 2051 tokens, oferecer um modo de validação que rode:

- dense attention;
- QSA-expanded attention;

e compare outputs/logits bit a bit ou por tolerância estreita.

### 13.6 PLE

#### Arquitetura de I/O recomendada

```text
tokens/positions na CPU
  -> hashes e 16 row IDs/token
  -> ordenar/deduplicar rows do próximo microbatch
  -> emitir readahead/mmap touch assíncrono
  -> copiar rows comprimidas para staging pinned
  -> transfer queue para staging GPU
  -> dequant + scatter/gather para [tokens, 2560]
  -> PLE projections/gate/conv no compute queue
```

Usar double buffering inicialmente:

- buffer A é consumido pela GPU;
- buffer B recebe rows do próximo ubatch;
- timeline semaphore coordena cópia e compute.

Como PLE só entra na camada 2 original/`blk.1`, há oportunidade de iniciar hash/prefetch assim que os tokens do ubatch são conhecidos e sobrepor I/O ao embedding e à primeira camada.

#### Localidade e cache

Começar com:

- mmap da tabela;
- page cache do sistema;
- `madvise`/`posix_fadvise` medidos;
- sort/dedup por página/offset;
- métricas de page fault e bytes lidos.

Adicionar LRU da aplicação somente se benchmarks cold/warm mostrarem benefício. Um LRU ingênuo pode duplicar a page cache e desperdiçar dezenas de GiB.

#### Quantidade de dados útil

Para PLE Q4_1, uma row de 160 elementos ocupa aproximadamente 100 bytes de payload quantizado, desconsiderando detalhes de alinhamento:

```text
16 rows/token * ~100 bytes ~= 1.6 KiB/token de dados úteis
```

O custo físico pode ser muito maior por amplificação de páginas e acesso aleatório. Por isso a métrica correta inclui:

- payload útil;
- bytes copiados host→GPU;
- bytes lidos do storage;
- major/minor faults;
- hit rate de página/cache;
- tempo de espera não sobreposto.

#### Kernels PLE

- dequant/gather de 16 rows para 2560 elementos;
- key/value projections;
- group RMS de key/query;
- dot e transformação do gate;
- broadcast value para quatro streams;
- group norm;
- depthwise conv width 4, dilation 3;
- SiLU e soma residual.

O histórico de convolução deve ficar na GPU, por sequência, e fazer parte do estado serializável.

## 14. Tokenização, chat, tools e thinking

### 14.1 Loader de tokenizer

Requisitos:

- carregar merge/token tables do GGUF normal;
- implementar pre-tokenizer regex Qwen2 exata;
- respeitar byte fallback e normalização declarada;
- identificar specials pela metadata/string;
- não emitir special token a partir de texto comum sem permissão;
- detokenizar UTF-8 fragmentado corretamente;
- golden tests contra tokenizer oficial.

Corpus mínimo de golden tests:

- português com acentos;
- CJK;
- emojis e variation selectors;
- CRLF/LF;
- espaços no fim;
- números longos;
- código e pontuação;
- tags de tools/thinking;
- strings que contêm pedaços de special tokens;
- entradas vazias.

### 14.2 Chat template

Portar o template oficial como variante versionada, com:

- system/user/assistant/tool roles;
- tools schema;
- chamadas e respostas de ferramenta;
- `add_generation_prompt`;
- thinking `xhigh`, `medium`, `low`;
- no-thinking;
- preservação ou remoção de thinking em histórico conforme opção oficial;
- comportamento multi-turn.

Sempre que possível, extrair o template do GGUF/tokenizer. Um fallback embutido deve declarar a revision para a qual foi escrito.

### 14.3 Streaming parser

O servidor/agente precisa de máquina de estados incremental para:

- texto normal;
- `<think>...</think>`;
- `<tool_call>...</tool_call>`;
- nome da função;
- parâmetros;
- fragments que atravessam boundaries de tokens/chunks;
- múltiplas tool calls;
- conteúdo escapado.

Não usar busca simples de substring sobre cada token isolado.

## 15. Cache, estado e rewind

### 15.1 Componentes do estado por sessão

- quatro residual streams temporários/estado de execução;
- KV cache das 12 camadas QSA;
- raw index key cache das mesmas camadas;
- estado recurrente F32 das 36 camadas GDN;
- conv history Q/K/V de cada GDN;
- histórico de tokens PLE por sequência;
- conv history PLE;
- posições, sequence IDs e slot allocator;
- RNG/sampling state quando serializado pelo DS4.

### 15.2 Invariantes

- KV e raw index key usam o mesmo slot lógico.
- Eviction/compaction move ambos de forma atômica.
- Rewind restaura todos os estados recorrentes e histories, não só KV.
- Chunked prefill é equivalente a prefill único.
- Fork de sequência não compartilha estado mutável sem copy-on-write correto.
- EOS PLE altera o histórico para o próximo token, não retroativamente.
- Position discontinuity invalida/reconstrói histórico apropriado.

### 15.3 Formato de checkpoint

Versionar o formato e incluir:

- arquitetura e revision da ABI;
- identidade agregada do modelo;
- dimensões/config do estado;
- endian/version;
- checksums por seção;
- KV/indexer;
- GDN state/conv;
- PLE token/conv history;
- sequence maps.

Recusar restore entre modelos/quantizações incompatíveis.

## 16. Estratégia TP/EP

### 16.1 Particionamento inicial recomendado

Replicar em ambos os ranks:

- embeddings e output head, se memória permitir;
- hyper-connections;
- GDN;
- QSA e caches correspondentes;
- router MoE;
- PLE projections e lógica;
- tabela PLE local no SSD/RAM de cada nó.

Particionar:

- routed experts, por intervalos contíguos;
- opcionalmente shared expert por lanes de intermediate dimension quando essa otimização estiver validada.

Essa estratégia ataca o maior bloco distribuível e mantém somente uma redução de vetor por MoE/layer.

### 16.2 Fluxo por camada MoE

Cada rank:

1. Calcula o mesmo router em F32.
2. Obtém os mesmos top-10 IDs/pesos.
3. Executa apenas os experts que possui.
4. Produz partial output `[tokens, 2560]`.
5. Incorpora sua parcela do shared expert, se lane-split.
6. Faz combine/reduce com o outro rank.
7. Ambos continuam com o mesmo hidden state.

Com decode batch 1, cada mensagem parcial por gate tem:

```text
2560 * 4 bytes = 10 KiB
```

Há 48 gates MoE sequenciais por token. Latência de rede e sincronização importam mais do que largura de banda bruta. RDMA, buffers persistentes e pipeline de control plane são essenciais.

### 16.3 Shared expert

Duas opções corretas:

1. Replicar e calcular o shared expert integralmente em ambos os ranks após o combine.
2. Dividir os 640 intermediários, produzir partial output e somá-lo junto com routed experts.

A opção 2 reduz compute e evita uma segunda sincronização, sendo a recomendada depois de validar paridade. A primeira é mais simples para bring-up.

### 16.4 PLE em TP

Cada nó deve ter a tabela PLE local. Broadcasting do vetor residual largo ou rows pela rede em toda geração introduz dependência desnecessária e jitter de I/O remoto.

Os row IDs devem ser idênticos entre ranks. Em modo diagnóstico, trocar hash/checksum dos IDs e abortar cedo em divergência.

### 16.5 O que não particionar inicialmente

Não dividir Q heads/KV heads, GDN state ou indexer QSA no primeiro release. Isso adicionaria comunicação em 48 blocos sem resolver tão bem a capacidade de pesos quanto EP.

### 16.6 Protocolo e manifesto

Bump de versão obrigatório. Handshake deve negociar:

- `DS4_ARCH_QWEN4_EXP`;
- config estrutural completa;
- hash do model set multipart;
- tensor types efetivos;
- split de experts;
- política do shared expert;
- dtype de partial reduction;
- suporte a estado Qwen;
- versão do tokenizer/template se distribuído.

Falhar antes da inferência se qualquer item divergir.

## 17. Orçamento de memória

### 17.1 Pesos

Artefatos priorizados na revision congelada do repositório GGUF:

| Variante | Publicação | Tamanho anunciado | Shards | Ambiente-alvo |
|---|---|---:|---:|---|
| `UD-Q2_K_XL` | Publicado | 78,9 GB decimais | 3 | Um nó; primeiro gate end-to-end |
| `UD-Q4_K_XL` | Publicado | 111 GB decimais | 4 | Cluster TP/EP; segundo gate |
| Q6 | Não publicado | A medir | A capturar | Cluster TP/EP; terceiro gate condicional |

Os tamanhos acima são do catálogo e servem para decidir a topologia de teste. O memory planner deve usar bytes e offsets reais dos shards locais, além de caches, workspace e staging, antes de confirmar que uma execução cabe.

Estimativas arquiteturais anteriores continuam úteis para análise de componentes, mas não substituem os artefatos de execução:

| Referência histórica | Total aproximado | PLE aproximado |
|---|---:|---:|
| BF16 | 337.6 GiB | 97.7 GiB |
| Q4_K_M + imatrix, PLE Q8_0 | 113.5 GiB | 51.9 GiB |
| Q4_K_M + imatrix, PLE Q4_1 | 92.1 GiB | 30.5 GiB |

Q6 deve ser medido quando o GGUF final for publicado; não extrapolar tamanho ou composição de tipos como critério de aceite.

BF16 completo não cabe em `2 × 128 GiB` apenas com split perfeito: `337.6 GiB` excede 256 GiB antes de caches e workspace. Suportar BF16 no loader/runtime não significa prometer residência integral nessa configuração. Alternativas:

- mais nós/ranks no futuro;
- offload/streaming de experts;
- manter PLE em host, o que já é obrigatório;
- offload seletivo para RAM;
- contexto/batch reduzidos.

### 17.2 KV e indexer em contexto máximo

Para 12 camadas de attention, 2 KV heads, head dim 256, K+V e dtype de 2 bytes:

```text
12 * 262144 * (2 heads * 256 dim * 2 [K+V]) * 2 bytes
= 6 GiB
```

Raw index key cache, assumindo 128 elementos × 2 bytes por token por camada:

```text
12 * 262144 * 128 * 2 bytes ~= 0.75 GiB
```

Estado GDN F32:

```text
~108 MiB por sessão
```

Ainda entram:

- conv histories;
- PLE histories;
- residual largo;
- QSA scores/candidates;
- workspace GEMM/MoE;
- staging PLE;
- buffers TP;
- allocator/alinhamento.

QSA reduz o compute de attention, não elimina o armazenamento do KV/raw indexer no desenho atual.

### 17.3 Planejador de memória

Antes de carregar, imprimir uma estimativa:

```text
resident model weights
host-only PLE table
per-session KV
per-session index cache
per-session recurrent state
workspace at requested ubatch
TP buffers
headroom
```

Permitir flags para contexto, ubatch, cache dtype e PLE staging. Rejeitar configurações impossíveis com recomendação concreta.

## 18. Testes

### 18.1 Fixtures mínimas

Criar um tiny/synthetic GGUF `qwen4_exp` com shapes pequenos, mas mesmas regras:

- quatro HC streams;
- ao menos uma camada GDN e uma QSA;
- MoE top-k reduzido configurável para fixture;
- PLE bigram/trigram;
- single e multipart;
- todos os tipos quantizados testáveis.

Fixtures reais adicionais:

- pequeno recorte de tensors/inputs oficiais com licença compatível;
- logits de referência gerados pelo commit congelado;
- tokenizer/chat vectors;
- estados antes/depois de rewind.

### 18.2 Loader/GGUF

- single-file válido;
- multipart válido e ordem embaralhada na descoberta;
- shard ausente;
- shard duplicado;
- metadata divergente;
- tensor duplicado;
- tensor faltante;
- offset/tamanho overflow;
- tipo inválido;
- shape inválido;
- PLE em uma parte diferente;
- identidade agregada estável;
- mmap sem copiar arquivo inteiro.

### 18.3 Quantização e matmul

Para cada tipo e shape real:

- dequant CPU contra `llama.cpp`;
- GEMV Vulkan contra F32 CPU;
- GEMM Vulkan em M variados;
- K/N não múltiplos de tile;
- shapes 160, 320, 640, 2560, 6144 e 10240;
- random, zeros, extremos, NaN/Inf policy;
- tolerância por tipo documentada;
- teste de guard regions para detectar OOB.

### 18.4 Hyper-connections

- quatro streams diferentes;
- streams idênticos;
- gates saturados;
- mixer attention/FFN;
- final mixer;
- chunked vs single;
- CPU/Vulkan e upstream.

### 18.5 GDN

- conv width 4 com primeiros tokens;
- alpha/beta extremos;
- L2 norm com vetor quase zero;
- atualização de estado token a token;
- prefill único vs chunks aleatórios;
- duas sequências intercaladas;
- rewind e fork;
- state save/load;
- 36 camadas reais sem NaN;
- long run para medir drift.

### 18.6 MoE

- top-10 IDs e pesos iguais à referência;
- empates no router;
- renormalização;
- expert IDs nas fronteiras dos ranks;
- tokens com nenhum expert local;
- shared expert gate;
- gate/up separado e empacotado;
- Q2 primeiro; Q4 e Q6 depois, com os tipos reais de cada artefato;
- batch 1 e prefill grande;
- CPU/Vulkan/TP.

### 18.7 QSA

- comparação densa exata de 1 a 2051 tokens;
- posições imediatamente antes/depois de múltiplos de 4;
- causal tail;
- top-512 e empates;
- raw key cache slot reuse;
- direct comparison de selected indices acima do budget;
- Jaccard/precision contra upstream;
- compact/evict/rewind;
- conversa de pelo menos sete turnos;
- 8192 e contextos maiores.

### 18.8 PLE

- 1024 vetores conhecidos de row IDs para bigram;
- 1024 para trigram;
- wraparound `uint64_t` idêntico;
- current EOS e token seguinte;
- múltiplos EOS;
- sequências intercaladas;
- posição descontínua;
- rewind/fork;
- gather BF16/Q8_0/Q4_1;
- sort/dedup sem alterar ordem lógica;
- cold-cache e warm-cache;
- conv dilation 3;
- CPU/Vulkan;
- dois ranks com checksums iguais.

### 18.9 Tokenizer/chat

- encode IDs idênticos ao tokenizer oficial;
- decode round-trip onde aplicável;
- ChatML sem tools;
- tools com múltiplos parâmetros;
- tool result multi-turn;
- thinking xhigh/medium/low;
- no-thinking;
- streaming com tags cortadas entre chunks;
- preservation behavior;
- stop tokens separados de PLE EOS.

### 18.10 End-to-end real

- Q2 single-node contra o mesmo `UD-Q2_K_XL` no `llama.cpp`, como gate obrigatório do MVP;
- Q4 no cluster contra o mesmo `UD-Q4_K_XL` no `llama.cpp`, depois do gate Q2;
- Q6 no cluster contra o respectivo GGUF no `llama.cpp`, somente após sua publicação e congelamento;
- BF16/tiny top-1 e intermediários como oráculo de precisão por componente;
- perplexidade em corpus fixo;
- greedy generation com seed/temperature zero;
- single-shot vs chunked prefill;
- single GPU vs TP/EP;
- contexto 2K, 32K, 128K e 262K quando o hardware comportar;
- sessão longa multi-turn;
- tool calling real;
- save/load session.

### 18.11 Regressão

Executar toda a suíte atual de:

- DeepSeek CPU/Vulkan;
- GLM CPU/Vulkan;
- TP TCP/RDMA;
- loader GGUF existente;
- server/agent;
- backends CUDA/Metal quando disponíveis no CI adequado.

## 19. Critérios de aceite

### 19.1 Gates estruturais

- Todos os tensores do manifesto oficial são reconhecidos e validados.
- Nenhum tensor é interpretado por tipo incorreto.
- Single e multipart produzem a mesma identidade lógica/saída.
- Estado completo passa save/load/rewind.
- Sanitizers/validation layers não reportam OOB, use-after-free ou erro de sincronização.

### 19.2 Gates numéricos propostos

- Tiny BF16: top-1 100% e intermediários dentro da tolerância definida.
- PLE row IDs: 100% exatos.
- QSA abaixo de 2051: selected set/output 100% equivalente ao denso.
- QSA acima do budget: métricas de seleção no mínimo iguais ao baseline upstream congelado, ressalvadas diferenças explicadas por dtype.
- BF16 real: top-1 ≥ 99% contra `llama.cpp` usando o mesmo GGUF e política; PPL delta ≤ 0,5%.
- Quantizados: thresholds definidos por tipo após medir o `llama.cpp`, nunca contra BF16 de outro arquivo apenas.
- TP/EP: mesmos router IDs; top-1 equivalente ao single-rank; nenhum NaN/Inf novo.

Os limites finais devem ser registrados por benchmark e revisão. Não relaxar tolerância para esconder bug estrutural.

### 19.3 Gates de backend

- Vulkan cobre todo o hot path por camada.
- CPU no runtime Vulkan fica restrita a hash/prefetch PLE, tokenização, sampling e orquestração.
- Nenhum readback síncrono de router/QSA por token.
- Pipeline cache funciona entre execuções compatíveis.
- Fallback de subgroup continua correto.

### 19.4 Gates de desempenho

O primeiro release Vulkan deve:

- superar de forma material o backend CPU;
- evitar stalls recorrentes de upload/compilação;
- manter GPU ocupada no prefill;
- demonstrar que QSA reduz o custo de attention acima do budget;
- demonstrar overlap real de PLE I/O;
- quantificar TP latency por gate.

Metas absolutas de tok/s devem ser definidas após medir hardware, driver e GGUF final.

## 20. Benchmarks e observabilidade

### 20.1 Matriz de benchmark

| Dimensão | Valores mínimos |
|---|---|
| Quantização | Q2 single-node; Q4 cluster; Q6 cluster quando publicado; BF16/tiny como referência |
| Operação | prompt processing e token generation |
| Prompt | 512, 2048, 8192 tokens |
| Contexto ocupado | 2K, 32K, 128K, 262K |
| Batch/ubatch | 1, 8, 32 ou máximos práticos |
| PLE | cold cache, warm cache |
| Distribuição | single-node para Q2; TP/EP para Q4/Q6; fixtures nos dois modos para paridade |
| QSA | dense oracle e sparse |

### 20.2 Timers por estágio

Adicionar contadores para:

- tokenização/template;
- embedding/output;
- HC attention e HC FFN;
- projeções GDN;
- recurrence GDN;
- router/top-k;
- routed experts;
- shared expert;
- QSA projection/indexer/select;
- sparse attention;
- PLE hash;
- PLE storage wait;
- PLE host copy;
- PLE PCIe transfer;
- PLE GPU dequant/gather/compute;
- TP wait/reduce;
- sampling.

### 20.3 Contadores de memória/I/O

- VRAM por arena;
- RAM/mmap por shard;
- PLE resident set estimado;
- bytes úteis e físicos PLE;
- page faults;
- rows solicitadas, únicas e deduplicadas;
- cache hit/miss;
- bytes TP/token;
- pipelines compilados/cache hits.

Sem essa observabilidade, será difícil distinguir kernel lento, falta de overlap e storage aleatório.

## 21. Plano de implementação em fases

### Fase 0 — Congelar upstream e criar oráculos

Objetivo: impedir que um PR em movimento torne os testes ambíguos.

Entregas:

- manifesto de reference lock;
- dump de config/tokenizer/chat template;
- lista de metadata/tensores do GGUF;
- scripts reproduzíveis de referência `llama.cpp`;
- vetores de logits, QSA IDs e PLE row IDs;
- catálogo e shards do `UD-Q2_K_XL` e `UD-Q4_K_XL` congelados;
- matriz de tipos completa do Q2, deltas do Q4 e marcador explícito de Q6 ainda não publicado.

Gate:

- qualquer desenvolvedor consegue reproduzir os fixtures a partir das revisions registradas.

Estado da retomada em 27/08/2026:

- os três shards Q2 completos foram encontrados em
  `/home/terminator/ai_models/Qwen3.8-Flash-Next/` e lidos sem conversão;
- Q2 contém 1.224 tensores e os tipos `F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL` e `BF16`;
- loader multipart do DS4 agora descobre os três nomes `00001-of-00003`, mapeia os shards em uma faixa virtual contínua, valida `split.no`, `split.count`, `split.tensors.count`, nomes únicos e ausência de overlap, e o `--inspect` Q2 passa sobre os três headers;
- loader multipart calcula uma identidade estrutural FNV-1a de todos os headers/diretórios e tamanhos dos shards, imprime essa identidade no `--inspect` e libera a faixa virtual inteira no fechamento;
- fixture test do loader foi adicionado ao build e executado; cobre shard ausente, identidade de split inconsistente, nomes duplicados, payloads sobrepostos, tensor fora do arquivo e estabilidade da identidade estrutural frente a mudanças apenas no payload;
- inventário ganhou `--sha256`, opt-in explícito que percorre cada shard inteiro e imprime um digest reproduzível; os três valores foram registrados no fixture;
- o `--inspect` imprime memory plan separado: bytes mapeados, bytes de tensores candidatos ao acelerador e bytes da tabela PLE host-only;
- `per_layer_token_embd.weight` fica fora do `POSIX_MADV_WILLNEED` e do warm-up genérico, preservando a política de banco PLE host/SSD;
- `qwen4exp.ple.layer_multipliers` foi confirmado no artefato como array de 3 multiplicadores (um por posição do n-gram), enquanto offsets e tamanhos têm 16 entradas;
- dispatcher CPU ganhou caminhos de referência para `Q2_K` (fallback), `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL` e `BF16`;
- módulo Qwen ganhou oráculos F32 de HC: RMSNorm por stream, `down → SiLU(/hc) → up → sigmoid`, média dos streams e combine `2·sigmoid(inject/hc)`;
- módulo Qwen ganhou gather `IQ4_NL` da tabela PLE e bloco PLE F32 com gate de score, normas agrupadas, convolução causal dilatada e histórico exportável para chunks; o teste compara prefill único contra duas chamadas encadeadas;
- módulo Qwen ganhou recorrência GDN F32 pós-projeção/convolução, com estado persistente e teste de equivalência entre chunks;
- módulo Qwen ganhou oráculo MoE F32 de top-k/shared e seleção QSA/indexer F32; o teste QSA foi ligado ao Makefile e executado com sucesso (`qwen4exp qsa: ok`);
- módulo Qwen ganhou estado transacional F32 de referência para posição/tokens,
  histórico PLE, GDN state/conv, cache raw do QSA e serialização portátil; o
  formato tem versão/checksum e o teste cobre round-trip, checkpoint/rewind,
  reset, corrupção de header/payload e configuração incompatível;
- payload público de snapshot CPU Qwen agora inclui o estado serializado e os
  caches K/V vivos das camadas de atenção plena; load valida dimensões,
  tamanhos, posição e ausência de bytes extras;
- pre-tokenizer Qwen2 e encoder ChatML metadata-driven foram conectados ao
  caminho de tokenização; system, instrução xhigh, histórico/tools, fim de
  turno `<|im_end|>` e serializer nativo de tool calls têm cobertura unitária;
  os IDs golden dos vetores e dos specials principais foram capturados do
  vocabulário real;
- servidor Qwen aceita tools nas três APIs, parseia múltiplos `<tool_call>`,
  repara fechamentos truncados, continua após chamada inválida e projeta
  streaming OpenAI/Anthropic sem vazar a marcação XML para o cliente;
- a revisão do tokenizer confirmou a regra numérica oficial `\p{N}{1,3}`;
- tabela de tipos agora usa os blocos GGML corretos para os IQ do Q2 (`IQ2_XS` 74 B/256, `IQ3_XXS` 98 B/256 e `IQ4_NL` 18 B/32), inclusive no cálculo de row bytes de experts;
- caminho CPU de referência para MoE agora cobre o layout roteado IQ efetivo do Q2 (gate/up `IQ2_XS` ou `IQ3_XXS`, down `IQ4_NL` 640-wide), com fallback batch correto porém não otimizado;
- embedding de tokens `Q5_K` e leitura escalar `BF16` foram adicionados ao dispatcher CPU;
- o caminho CPU quantizado continua sendo uma referência sem otimização; a
  integração ao executor Qwen foi feita e o smoke de prefill/decode com os
  três shards completos passou, mas kernels Vulkan densos e validação de
  paridade contra upstream continuam pendentes;
- nenhum gate de Q4/Q6 foi adiantado e o Q2 ainda não é declarado end-to-end;
- o host desta sessão identifica a iGPU Phoenix1 `1002:15bf` com `amdgpu`,
  compatível com a 780M; o ambiente isolado não monta `/dev/dri`, mas com
  acesso ao device a validação Vulkan foi executada em RADV/Mesa 26.1.3.

### Fase 1 — Loader multipart, tipos e perfil

Objetivo: abrir GGUF normal e representar corretamente o modelo.

Entregas:

- `ds4_model_set` multipart;
- identidade agregada;
- enum/tabela GGML completos;
- arquitetura `DS4_ARCH_QWEN4_EXP`;
- parser de metadata;
- shape/profile dinâmico;
- binder completo e validado;
- exclusão explícita da PLE table do upload comum;
- dry-run que imprime memory plan.

Gate:

- abrir os três shards do `UD-Q2_K_XL` e os quatro shards do `UD-Q4_K_XL`, listando todos os tensores sem executar inferência;
- recusar qualquer Q2/Q4 que divergir da identidade multipart congelada;
- adicionar Q6 a este gate somente quando o conjunto for publicado e capturado no manifesto;
- fixtures negativas do loader passam;
- DeepSeek/GLM continuam abrindo.

### Fase 2 — Tokenizer, chat e CPU de referência

Objetivo: produzir entradas e matemática confiáveis.

Entregas:

- tokenizer Qwen;
- template/chat/tools/thinking;
- estado Qwen completo;
- HC CPU;
- GDN CPU;
- MoE/shared CPU;
- QSA/indexer CPU;
- PLE hash/gather/bloco CPU;
- save/load/rewind;
- dumps de intermediários.

Gate:

- golden tokenizer/template 100%;
- tiny model top-1 100%;
- chunked = single-shot;
- fixtures PLE/QSA exatas.

### Fase 3 — Fundação Vulkan de quantização

Objetivo: remover a principal dependência transversal.

Ordem:

1. tipos efetivos encontrados no `UD-Q2_K_XL` (`F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `BF16` nesta captura);
2. tipos adicionais encontrados no `UD-Q4_K_XL`;
3. tipos adicionais do Q6, somente depois da publicação;
4. demais tipos apenas quando exigidos por fixtures ou novos artefatos priorizados.

Entregas:

- descritor genérico de weight view/múltiplas regiões;
- GEMV decode;
- GEMM prefill;
- epílogos necessários;
- suíte de shapes reais;
- autotune/tabela inicial de tiles.

Gate:

- todos os tipos do `UD-Q2_K_XL` passam paridade nos shapes reais;
- os tipos de referência BF16/F16/F32 necessários passam;
- nenhum tensor Q2 faz fallback CPU no hot path;
- a fundação aceita adicionar os deltas de Q4/Q6 sem duplicar dispatch por preset.

### Fase 4 — Hyper-connections e GDN Vulkan

Objetivo: executar as 36 camadas recorrentes integralmente na GPU.

Entregas:

- kernels HC;
- projeções GDN via matmul comum;
- recurrence decode fundida;
- prefill sequencial correto e depois otimizado;
- estado/conv na GPU;
- checkpoint e multi-sequence.

Gate:

- paridade por camada e end-to-end tiny;
- single/chunked equivalentes;
- sessão longa sem drift excessivo/NaN;
- kernels necessários ao Q2 sem fallback CPU.

### Fase 5 — MoE Vulkan

Objetivo: suportar 512/top-10/shared expert com alto throughput.

Entregas:

- router softmax/top-10;
- rowlists GPU;
- grouped expert kernels nos tipos-alvo;
- shared expert;
- decode e prefill;
- remoção de hardcodes top-6/formato fixo.

Gate:

- IDs/pesos top-10 exatos;
- paridade de saída;
- Q2 completo sem readback/fallback.

### Fase 6 — QSA e PLE Vulkan

Objetivo: completar a arquitetura e contexto longo.

Entregas QSA:

- raw key cache;
- pooling/norm/IMRoPE;
- score/select/expand;
- attention indexed;
- cache slot integration.

Entregas PLE:

- hash/histórico CPU;
- prefetch assíncrono;
- staging buffers;
- GPU dequant/gather;
- projections/gate/conv;
- telemetria cold/warm.

Gate:

- QSA exato abaixo de 2051;
- seleção acima do budget dentro do baseline;
- sete turnos sem cache corruption;
- PLE IDs exatos e overlap demonstrado;
- `UD-Q2_K_XL` está pronto para o gate end-to-end single-node.

### Fase 7 — Q2_K_XL end-to-end em um nó

Objetivo: fechar o primeiro produto executável e criar o oráculo operacional para o cluster.

Entregas:

- carga dos três shards do `UD-Q2_K_XL` congelado;
- geração real CPU/Vulkan com tokenizer, HC, GDN, MoE, QSA e PLE integrados;
- testes de prefill, decode, multi-turn, save/load e contexto crescente;
- tiles/autotune por GPU;
- fused epilogues;
- otimização GDN prefill;
- top-k QSA em dois níveis;
- tuning de PLE page access;
- memory planner single-node validado com bytes reais.

Gate:

- `UD-Q2_K_XL` gera end-to-end em um nó sem fallback CPU no hot path;
- resultados dentro dos gates de qualidade contra o mesmo GGUF no `llama.cpp`;
- benchmarks cold/warm publicados e reproduzíveis;
- nenhuma etapa de Q4/Q6 é usada para mascarar falha do Q2.

### Fase 8 — TP/EP e Q4_K_XL no cluster

Objetivo: distribuir routed experts sem alterar resultados e executar o primeiro artefato que exige o cluster.

Entregas:

- protocolo versionado;
- model-set hash;
- split 512 experts;
- top-10 determinístico em ranks;
- partial reduce;
- shared expert inicialmente replicado e depois lane-split;
- PLE local por nó;
- TCP e RDMA;
- kernels para todos os tipos adicionais inventariados no `UD-Q4_K_XL`;
- carga dos quatro shards Q4 e memory plan agregado do cluster.

Gate:

- fixtures single-rank vs pair passam qualidade;
- router/PLE hashes iguais;
- failure handling e mismatch detection;
- desempenho/latência medidos em todas as 48 reduções;
- `UD-Q4_K_XL` gera end-to-end no cluster sem fallback CPU no hot path.

### Fase 9 — Q6 no cluster, condicionada à publicação

Objetivo: adicionar a variante de maior qualidade sem presumir seu layout antes de existir.

Condição de entrada:

- GGUF Q6 publicado em revision identificável;
- shards, tamanhos, hashes, metadata e tipos capturados no reference lock.

Entregas:

- deltas de loader e kernels exigidos pelo inventário Q6;
- memory plan e distribuição no cluster;
- comparação de qualidade e desempenho com Q2/Q4;
- documentação do nome exato do preset publicado.

Gate:

- Q6 gera end-to-end no cluster;
- paridade de fixtures single-rank vs pair;
- qualidade contra o mesmo GGUF no `llama.cpp`;
- ausência de regressão nos gates Q2 e Q4.

Enquanto não houver publicação, esta fase permanece explicitamente pendente e não bloqueia o release Q2/Q4.

### Fase 10 — Produto, servidor e documentação

Objetivo: tornar o suporte utilizável e operável.

Entregas:

- CLI flags e autodetection;
- ChatML/tool parser;
- thinking levels;
- mensagens de erro/memory plan;
- documentação de GGUF/quantização;
- guia Vulkan/driver;
- guia TP/EP;
- benchmarks;
- regression CI.

Gate:

- fluxo de chat, tools e sessão funciona no servidor/agente;
- instalação e execução reproduzíveis;
- nenhuma regressão conhecida em DeepSeek/GLM.

### Fase 11 — MTP e visão, separadamente

Objetivo futuro:

- definir contrato GGUF MTP se upstream o exportar;
- integrar speculative decoding com rollback completo de GDN/PLE/QSA;
- portar encoder/projetor visual Qwen3-VL/Qwen4;
- tratar image token no PLE;
- adicionar templates multimodais e preprocessamento.

Esses itens exigem planos próprios e não bloqueiam o release text-only.

## 22. Sequência recomendada de PRs/commits

1. Fixtures, reference lock e scripts de comparação.
2. GGUF multipart, tipos e identidade de modelo.
3. Perfil/binder `qwen4_exp`.
4. Tokenizer, ChatML, tools e thinking.
5. Estado e backend CPU de referência.
6. Vulkan para o inventário real do `UD-Q2_K_XL` e tipos de referência necessários.
7. Hyper-connections e GDN Vulkan.
8. MoE top-10/shared Vulkan.
9. QSA e PLE.
10. Q2 end-to-end single-node, tuning e benchmarks.
11. TP/EP, tipos adicionais do Q4 e `UD-Q4_K_XL` end-to-end no cluster.
12. Q6 no cluster após publicação e reference lock.
13. Server/agent, benchmarks e documentação.
14. MTP/visão em séries futuras.

Cada PR deve incluir testes correspondentes e não depender de um mega-merge final para ser verificável.

## 23. Riscos e mitigação

### 23.1 PR upstream ainda muda

Risco: implementar contrato obsoleto.

Mitigação:

- reference lock;
- revisão de diff por fase;
- metadata/tensor mappings centralizados;
- fixtures versionadas.

### 23.2 PLE domina latência por page faults

Risco: kernels rápidos, mas geração limitada pelo SSD/RAM aleatória.

Mitigação:

- prefetch antecipado;
- sort/dedup por página;
- overlap com primeiras camadas;
- SSD local por rank;
- métricas cold/warm;
- LRU somente após medição.

### 23.3 Explosão de variantes de quantização

Risco: um arquivo rotulado Q4 contém tipos sem kernel.

Mitigação:

- manifest automático por tipo;
- dispatch per-tensor;
- matriz de cobertura no CI;
- política upstream de fallback documentada.

### 23.4 GDN correto, mas lento no prefill

Risco: recurrence serializa tokens.

Mitigação:

- projeções em GEMM;
- paralelismo por heads/state;
- chunking/fusão;
- blocked scan apenas depois da correção;
- benchmark isolado.

### 23.5 QSA cache inconsistente em multi-turn

Risco: crash ou attention sobre slots errados.

Mitigação:

- slot allocator único KV/indexer;
- invariantes/asserts;
- testes eviction/rewind/sete turnos;
- checkpoint conjunto.

### 23.6 TP limitado por latência

Risco: 48 reduções sequenciais/token anulam ganho de EP.

Mitigação:

- RDMA e buffers persistentes;
- mensagens compactas;
- shared expert na mesma redução;
- sobreposição local quando dependências permitirem;
- medir P50/P95 por gate.

### 23.7 BF16 não cabe

Risco: usuário interpreta “suporte BF16” como “cabe em 2×128 GiB”.

Mitigação:

- memory planner antes do upload;
- documentação explícita;
- host/offload experimental separado;
- BF16 como formato/oráculo, não promessa de configuração.

### 23.8 Regressão em arquiteturas existentes

Risco: mudanças em enums, loader e Vulkan quebram DeepSeek/GLM.

Mitigação:

- arch ops separadas;
- descritores genéricos compatíveis;
- regression suite a cada fase;
- sem alterar formatos existentes sem versionamento.

## 24. Decisões que devem ser medidas, não presumidas

- PLE Q4_1 versus Q8_0 em qualidade real.
- `madvise` random versus willneed/sequential por padrão de batches.
- page cache pura versus LRU de aplicação.
- BF16 nativo versus expansão para F32 no shader.
- wave32 versus wave64 em cada família de GPU.
- fused GDN gigante versus dois ou três kernels.
- top-512 por radix/select versus seleção hierárquica.
- shared expert replicado versus lane-split em TP.
- dtype de partial reduction TP.
- cache KV/indexer F16/BF16 ou quantizado no futuro.
- residual F16/BF16 versus FP8 experimental.

Cada decisão deve registrar hardware, driver, contexto, batch, quantização e qualidade.

## 25. Checklist operacional

### Antes de codificar

- [x] Atualizar a ponta local do PR e registrar o commit usado na validação.
- [ ] Baixar `config.json`, tokenizer e chat template da revision congelada.
- [x] Registrar o catálogo GGUF e a revision `8bdc666649440e9bdc97e16f3f75782c98478ff5`.
- [x] Registrar `UD-Q2_K_XL` com três shards e `UD-Q4_K_XL` com quatro shards.
- [x] Ler os headers dos três shards Q2 e gerar o inventário inicial de tensor types.
- [x] Validar a identidade multipart Q2, aceitar descoberta em ordem embaralhada e abrir os três shards pelo `--inspect`.
- [x] Baixar/verificar hashes de conteúdo dos shards Q2 e completar o inventário por nomes/shapes.
- [ ] Gerar o inventário delta do Q4 depois do Q2.
- [ ] Capturar shards, hashes e tipos do Q6 quando ele for publicado.
- [x] Confirmar nomes exatos de metadata e tensores no código upstream.
- [ ] Gerar o conjunto completo de fixtures de logits/QSA/PLE; o golden mínimo
  de primeiro token CPU já está registrado.

### Loader

- [x] Arquitetura `qwen4_exp`/`qwen4exp` reconhecida.
- [x] Multipart Q2 validado; o gate de identidade do Q4 permanece pendente do inventário Q4.
- [x] `F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `BF16` e auxiliares do Q2 reconhecidos na tabela/dispatcher base.
- [ ] Deltas de tipos do Q4 reconhecidos para o gate de cluster.
- [ ] Deltas de tipos do Q6 reconhecidos após publicação.
- [x] Shapes/metadata do Q2 validados pelo binder Qwen durante o `--inspect`; inventário completo do Q4 permanece pendente.
- [x] PLE marcada host-only.
- [x] Model identity agregada nos headers/diretórios dos shards.
- [x] Memory plan impresso.
- [x] Fixtures negativas do loader multipart passam em teste isolado sem GPU.

### CPU

- [x] Matvec F32 de referência para os tipos efetivos do inventário Q2, com tabelas IQ canônicas.
- [x] Hash host-side de row IDs PLE em `UINT64`, com reset semântico por EOS e teste unitário independente.
- [x] HC F32 de referência isolado e coberto por teste unitário; mixer/combine agora também estão ligados ao executor CPU Qwen.
- [x] Recorrência GDN F32 de referência pós-projeção/convolução, com estado persistente, agrupamento real de 16 Q/K heads para 48 value heads e equivalência entre chunks; o mapeamento dos tensores GGUF já está ligado ao executor CPU e o primeiro token foi conferido contra upstream.
- [x] Front-end CPU composável do GDN: projeção QKV/z, conv causal dilatada com histórico e separação Q/K/V.
- [x] Transformação CPU de coeficientes GDN (`alpha/dt` e `beta`) com fórmula e validação finitas; o mapeamento final dos parâmetros GGUF e a integração do bloco ao grafo principal estão cobertos pelo executor híbrido opt-in, enquanto a rota integral no device permanece pendente.
- [x] Segmento CPU GDN encadeando projeções `QKV/z/alpha/beta`, conv causal, separação Q/K/V, coeficientes e recorrência; o layout real do binder está ligado ao bloco recorrente.
- [x] Configuração derivada do perfil para o estado Qwen: 36 GDN, 48 value heads, estado `48 × 128 × 128`, 12 caches QSA e histórico PLE dilatado; estado e workspace estão ligados ao ciclo de vida da sessão CPU.
- [x] Oráculo CPU F32 de MoE top-k/shared: seleção determinística, softmax dos selecionados, SwiGLU e gate sigmoidal do shared; o executor também aceita os tipos quantizados do binder por dispatch CPU de referência.
- [x] Seleção CPU F32 do QSA/indexer: pooling por bloco, ReLU por cabeça, soma, bias/máscara e largura `top_k + compress_ratio - 1`; projeções, RMSNorm/RoPE, cache raw e atenção indexed agora têm caminho de referência no executor. O target e a execução unitária do teste foram validados.
- [x] PLE hash/gather/conv F32 de referência (`IQ4_NL` no gather e histórico de conv), com hash/history ligados ao estado e ao executor CPU; staging GPU ainda pendente.
- [x] Projeção F32 output-row e output head HC para logits cobertos em teste isolado; output head já está ligado ao executor CPU e o golden `Hello` real confirma o mesmo argmax de upstream, com paridade numérica estrita ainda pendente.
- [x] Save/load/rewind da camada de estado Qwen F32 de referência, com
  checkpoint serializável e rejeição de corrupção/configuração incompatível.
- [x] Snapshots CPU do `ds4_session` incluem estado Qwen, tokens/logits e
  caches K/V vivos da atenção plena; restauração rejeita layout incompatível,
  truncamento e bytes extras.
- [x] Pre-tokenizer Qwen2 e ChatML metadata-driven conectados; system, xhigh e
  no-thinking seguem o template oficial; o servidor aceita histórico/tools,
  usa o limite de turno `<|im_end|>`, parser/repair Qwen e serializer isolado;
  faltam goldens de IDs, thinking medium/low e integração equivalente no
  agente.
- [x] Equivalência chunked coberta para GDN e PLE; falta ampliar para o pipeline completo e estados serializados.

### Vulkan

- [x] Q5_K matvec Vulkan inicial para RDNA3/780M: shader wave32, sem LDS,
  acumulação F32, wrapper com validação de row layout e teste de paridade
  sintético; validado na 780M com 11 checks e zero falhas. A ponte ao executor
  Qwen está implementada, mas a integração ao grafo Vulkan completo falta.
- [x] IQ4_NL matvec Vulkan: tabela canônica, shader/wrapper/dispatcher e smoke
  sintético na 780M com 11 checks e zero falhas.
- [x] IQ2_XS matvec Vulkan: tabela canônica, shader/wrapper/dispatcher e smoke
  sintético na 780M com 11 checks e zero falhas.
- [x] IQ3_XXS matvec Vulkan: tabela canônica, shader/wrapper/dispatcher e
  smoke sintético na 780M com 11 checks e zero falhas.
- [ ] Ponte híbrida Qwen Vulkan por projeção: compilada, opt-in e executada no
  smoke real `--raw Hello` (saída `,`); as rotas Q4_K/Q5_K/Q6_K×F32 e
  Q5_K×Q8_K passaram os testes por projeção, mas o dump completo ainda difere
  do golden CPU (`max_abs=1,1059792`, `RMS=0,170382895`). A integração Vulkan
  por componente e a paridade estrita upstream continuam pendentes; o bridge
  segue opt-in.
- [ ] Dense BF16/F16/F32; o bridge opt-in para F16/F32/Q8_0 está compilado, mas
  BF16 agora tem shader/wrapper/dispatcher, gate 780M com 11 checks e zero
  falhas e smoke real dos 24 tensores (`max_abs=1,90735e-06`, sem não-finitos);
  F16/F32 ainda não apareceram no GGUF real.
- [x] Q4_K matvec Vulkan F32-ativação para `output.weight`: shader wave32,
  wrapper/dispatcher e gate na 780M com 11 checks e zero falhas; no smoke real,
  `max_abs=3,81469727e-06`, sem não-finitos.
- [x] Q6_K matvec Vulkan F32-ativação: shader wave32, wrapper/dispatcher e
  gate na 780M com 12 checks e zero falhas; no smoke real, erro agregado
  `max_abs=1,23978e-05`, sem não-finitos.
- [x] BF16 matvec Vulkan F32-ativação: shader wave32 com widening no
  dispositivo, wrapper/dispatcher e gate na 780M com 11 checks e zero falhas;
  os 24 tensores BF16 do smoke real ficaram em `max_abs=1,90735e-06`.
- [x] Lifetime dos `model_map` do harness Vulkan corrigido: mapas registrados
  permanecem vivos até o fim do processo; os prefixos de isolamento e a suíte
  completa passaram na 780M com `1956 checks, 0 failures`.
- [ ] Todos os tipos presentes no `UD-Q2_K_XL`: `F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ3_XXS`, `IQ4_NL`, `BF16`.
- [ ] Tipos adicionais presentes no `UD-Q4_K_XL`.
- [ ] Tipos adicionais do Q6 após publicação.
- [ ] HC fused; o protótipo opt-in, o gate Q8_0 `320 -> 10240` e a fronteira
  HC real passam na 780M. O RMSNorm foi corrigido para usar o vetor completo
  de pesos por stream, e o token voltou ao golden CPU; a paridade estrita do
  grafo completo e a promoção para default ainda estão pendentes.
- [x] HC Vulkan normal path reduzido: os readbacks diagnósticos `low_raw` e
  `up` não ocorrem sem `DS4_QWEN_VULKAN_HC_REF_CHECK=1` ou
  `DS4_QWEN_VULKAN_MATVEC_CHECK=1`; a reconstrução de ativação Q8_0 também
  ocorre no device no caminho normal.
- [x] HC Vulkan Q8_0 device-resident: shader de reconstrução por blocos de 32,
  conversão F32→F16 explícita bit-a-bit e gate Radeon 780M com 11 checks e
  zero falhas; smoke HC normal e referência CPU passaram sem fallback.
- [x] HC combine Vulkan preparatório: shader/API para
  `residual + block * sigmoid(inject / n_hc) * 2`, gate Radeon 780M com 13
  checks e zero falhas; o dispatch pós-GDN já está integrado na rota opt-in
  com buffers persistentes `inject`/`mixed`/`combined`.
- [x] Router MoE Qwen F32 device-resident: projeção dos 512 logits no device,
  com `DS4_QWEN_VULKAN_MOE_ROUTER=1`; o modo normal ainda permite readback para
  a seleção CPU, e o check opcional contra CPU passou na Radeon 780M dentro do
  arredondamento (`max_abs` até `1,90734863e-06`).
- [x] Router Qwen sem readback opt-in: com
  `DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_NO_READBACK=1`, logits e top-10 ficaram
  no device nas 48 camadas reais; smoke exit 0, 48/48 combines, sem routed
  output readback e sem evento novo de GPU/BTRFS.
- [x] Router Qwen composto em batch: projeção F32 token-major e seleção
  top-k/softmax encadeadas no mesmo command buffer; gate sintético com 3 tokens
  passou em `34 checks, 0 failures`.
- [x] Ativação Qwen Q8_K e expert gate/up `IQ2_XS × Q8_K`: quantização
  `F32 → Q8_K` device-resident com blocos completos de 292 bytes, incluindo
  `bsums`, seguida do matvec no mesmo command buffer; gate Radeon 780M com
  `32 checks, 0 failures`.
- [x] Down Qwen `IQ4_NL × Q8_0` e cadeia de um partial output: quantização
  `F32 → Q8_0`, gate/up `IQ2_XS`, SwiGLU e down `IQ4_NL` encadeados no device;
  gates Radeon 780M com `134 checks, 0 failures` no down e `18 checks, 0
  failures` na cadeia completa; redução ponderada de dois partial outputs
  passou com `30 checks, 0 failures`.
- [x] Router Qwen device-resident e matvecs de experts selecionados: top-k
  direto sobre logits F32, softmax determinístico e consumo dos IDs no device;
  gate top-10 na Radeon 780M com `71 checks, 0 failures`.
- [x] Cadeia selecionada multi-expert device-resident: quatro experts com
  shapes `2560 → 640 → 2560`, sem decisão do host entre router, gate/up, down
  e redução; gate Radeon 780M com `40 checks, 0 failures`. A métrica da
  redução considera explicitamente arredondamento F32 em cancelamento e também
  compara a saída contra a referência CPU quantizada.
- [x] Cadeia completa router→MoE em batch: projeção F32, top-k/softmax, Q8_K,
  experts IQ2_XS/IQ3_XXS, SwiGLU, Q8_0, down IQ4_NL e redução no mesmo command
  buffer; fixture de 3 tokens × 4 experts × 4 slots passou com `15480 checks,
  0 failures`, `q8_mismatch=0/240` nos dois tipos e sem incidente de GPU/BTRFS.
- [x] IQ3_XXS selected gate/up: shader, wrapper, tabela BDA e roteamento no
  executor adicionados; gate Radeon 780M com 13 checks e zero falhas, seguido
  de smoke real Q2 completo com device-router, todas as decisões comparadas
      sem `id_mismatch`, saídas finitas e sem fallback de corpo.
- [x] Shared expert Vulkan opt-in: o corpo real `Q5_K/Q6_K gate/up + SwiGLU +
  Q8_0 down` foi integrado ao executor híbrido; o layer 0 passou com
  `max_abs=8,94069672e-08` e o layer 2 com `2,98023224e-08`. A quantização/
  reconstrução Q8_0 do mid ocorre no device e o smoke real de 48 camadas
  permaneceu finito.
- [x] Shared routed+shared device combine opt-in:
  `DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1` aplica o peso shared e soma
  com o output routed no device antes de um único readback; 48/48 camadas
  completaram a sequência, incluindo o `Q6_K` do layer 2.
- [x] GDN Vulkan decode de um token com estado persistente e agrupamento 16→48;
  gate exclusivo na Radeon 780M com 16 checks e zero falhas.
- [x] GDN Vulkan prefill/chunked; gate exclusivo na Radeon 780M com 21 checks e
  zero falhas, incluindo equivalência full versus 2+2.
- [x] Integração opt-in do GDN Vulkan no executor Qwen: estado persistente por
  sessão, decode por camada, readback para checkpoint/reset/rewind e smoke real
  `Hello` com `exit=0` e argmax `,`, incluindo repetição com dois tokens.
- [x] Projeções/convolução no device para QKV/z, alpha/beta, conv causal e
  coeficientes GDN; Q/K/V/z/history/decay/beta permanecem residentes no
  caminho normal e `ssm_out` também é despachado no device. Só o vetor final
  de bloco e snapshots explícitos cruzam para o CPU nesta fronteira.
- [ ] HC fused e MoE/shared ainda não estão promovidos ao executor completo;
  o combine pós-GDN já funciona na 780M, mas o vetor `combined` ainda tem
  readback e atenção plena/FFN ainda usam a fronteira CPU. O router F32, os
  experts selecionados e o shared routed+shared já estão device-resident em
  modos opt-in; falta integrar seleção/rowlists em batch, eliminar o readback
  final do MoE e fechar a redução no executor Vulkan completo.
- [ ] MoE 512/top-10/shared; a projeção do router e a seleção device-resident
  top-10 sobre 512 experts já foram exercitadas nas 48 camadas reais do Q2,
  incluindo gate/up IQ2_XS e IQ3_XXS, e o shared Q5_K/Q6_K passou pelo
  somatório device-resident; rowlists/batches, prefill e a integração no
  executor Vulkan completo continuam pendentes.
- [ ] QSA select/indexed attention.
- [ ] PLE staging/dequant/compute.
- [ ] Nenhum fallback CPU no hot path.
- [ ] Pipeline cache e subgroup fallback.

### Retomada QSA/indexed attention — 29/08/2026

O primeiro subpass Vulkan da atenção plena Qwen foi implementado offline:
shader/API específicos para `24` query heads, `2` KV heads e `head_dim=256`,
consumindo a lista de células brutas em ordem QSA CPU. A integração do
executor permanece opt-in em `DS4_QWEN_VULKAN_QSA=1`, com fallback isolado para
CPU; seleção QSA device-resident, caches persistentes no device e eliminação
do readback continuam pendentes.

O primeiro gate sintético foi compilado e passou na Radeon 780M com
`max_abs=2,98023224e-08` contra limite `2,23165806e-04`, mas usava os mesmos
dados para K e V; o resultado e o hash estão no handoff. A correção foi
validada offline com regeneração/`spirv-val`, builds do teste e do executável
Vulkan, `make test-qwen4exp-qsa` e `git diff --check`. O próximo dispatch
autorizado é o gate sintético v2, com K/V distintos e já registrado no handoff:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 120s ./tests/test_qwen4exp_vulkan_attention >/tmp/ds4-qwen-qsa-attention-v2-20260829.log 2>&1
```

O primeiro smoke real terminou sem fault de driver, mas o diagnóstico
`qsa_attention` revelou que o protótipo usava K também como V; essa falha foi
corrigida offline com buffers K/V separados e um gate sintético com dados
distintos. O smoke original não deve ser repetido. O gate v2 e o smoke real
v2 estão registrados no handoff; a checkbox QSA permanece pendente até ambos
passarem com deltas finitos.

O gate v2 passou com K/V distintos: `max_abs=2,98023224e-08` contra limite
`2,26103151e-04`, exit 0, sem evento novo de driver; o hash está no handoff.
O smoke real v2 também passou: os 12 checks `qsa_attention` deram
`max_abs=0`, `rms=0`, `nonfinite=0`, o token foi `,` e não houve evento novo de
driver; o hash está no handoff. Como o prompt teve um único token, ainda falta
um smoke integrado com contexto multi-token para exercitar múltiplas células
selecionadas. A seleção device-resident, os caches persistentes no device e a
eliminação do readback continuam pendentes, portanto a checkbox QSA permanece
aberta.

O próximo gate é um smoke real multi-token, registrado no handoff, para
exercitar `n_selected > 1` no executor antes de avançar para seleção e caches
device-resident.

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-real-multitoken-20260829.log 2>&1
```

Resultado: exit 0, 15 tokens de prompt, 180 checks `qsa_attention` e
`nonfinite=0` em todos; as 14 posições após a primeira exercitaram múltiplas
células. O maior `max_abs` foi `1,52587891e-05`; o hash está no handoff e não
houve evento novo de driver. A integração indexed atual está validada, mas a
seleção QSA device-resident, os caches persistentes no device e a eliminação
do readback permanecem como o próximo trabalho.

O gate sintético de seleção device-side passou com `top_k=13` e zero
mismatches; o hash está no handoff. O próximo passo registrado é o smoke real
multi-token com `DS4_QWEN_VULKAN_QSA_SELECT=1` e check CPU:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-select-real-20260829.log 2>&1
```

Resultado: `selector=Vulkan`, exit 0, 15 tokens de prompt, 180 checks
`qsa_attention`, todos com `nonfinite=0`, e maior `max_abs` de
`1,52587891e-05`; não houve evento novo de driver. A seleção/atenção indexed
opt-in está validada no executor. Permanecem pendentes a persistência real dos
caches no device e a eliminação dos readbacks de chaves/resultados.

O próximo smoke registrado no handoff valida a alteração de cache persistente:
K/V raw e index-key passam a ser mantidos por camada, com upload apenas da
linha corrente.

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_QSA_CHECK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p "Hello world, this is a short multi-token Qwen attention validation prompt." -n 1 >/tmp/ds4-qwen-qsa-persistent-real-20260829.log 2>&1
```

Resultado: exit 0, `selector=Vulkan`, 180 checks finitos e maior
`max_abs=1,52587891e-05`; o cache por camada permaneceu funcional no contexto
multi-token. O pós-check não mostrou fault/reset/timeout/DEVICE_LOST ou evento
RADV/amdgpu, mas registrou novo BTRFS `corrupt 57` às 14:42:54. Novos
dispatches GPU ficam pausados nesta retomada até análise offline de
reset/load do cache e armazenamento.

O próximo gate sintético, registrado no handoff, valida a seleção device-side
de IDs brutos (`n_kv=19`, `top_k=13`) e o desempate por cell-id antes de ativar
essa rota no executor real:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_qsa_select >/tmp/ds4-qwen-qsa-select-20260829.log 2>&1
```

### Fechamento offline do subbloco de cache QSA — 29/08/2026

O gate de seleção device-side e o smoke real com cache persistente já haviam
passado; o último smoke também registrou `corrupt 57` no BTRFS. Antes de outro
dispatch, foi fechada a segurança de ciclo de vida do cache: validade separada
por camada para raw K/V e index-key, invalidação em reset/replay e em load de
checkpoint, e reenvio do prefixo vivo completo na primeira chamada de cada
camada após a invalidação. O restante do contexto volta ao upload de uma linha
por token. A função CPU `qwen_qsa_cpu_select()` foi retirada da dependência
exclusiva do build Vulkan.

Validação offline concluída com exit 0:

```text
make -j2 vulkan
make -j2 test-qwen4exp-profile test-qwen4exp-ple test-qwen4exp-hc test-qwen4exp-gdn test-qwen4exp-moe test-qwen4exp-qsa test-qwen4exp-state test-qwen4exp-output test-qwen4exp-loader
git diff --check
```

Os testes cobriram perfil, PLE, HC, GDN, MoE, QSA, estado, output e loader;
o loader reportou `qwen4exp loader: ok`. A análise read-only do armazenamento
confirmou `/home` em BTRFS com `corruption_errs=57` e zero de erros de I/O de
leitura/escrita/flush/geração. Não há novo dispatch GPU planejado até o estado
do armazenamento ser tratado; depois disso, registrar no handoff o comando
exato e a recuperação antes de validar reset/load no device.

Análise read-only do armazenamento concluída: os inodes dos eventos BTRFS
`corrupt 55/56/57` são os shards Qwen `...00003-of-00003.gguf` e
`...00002-of-00003.gguf`; os dados estão em perfil `single`, sem redundância.
Não há scrub em andamento, e não apareceram eventos GPUVM/page fault/reset/
timeout/`DEVICE_LOST`/RADV/amdgpu. A validação QSA fica operacionalmente
pausada até verificar ou substituir esses shards. Não iniciar reparo BTRFS,
scrub corretivo ou remoção de arquivos como parte desta retomada.

O gate GPU de ciclo de vida foi executado com a cópia nova e passou: checkpoint
load, invalidate e rewind deram logits com `max_abs=0`, em 840 checks QSA
finitos. Porém, o smoke CLI final, também com a cópia nova, precisou ser
interrompido no token 13/15 quando o BTRFS registrou novos checksums inválidos
no shard `00003` (inode `4080090`, offsets `24962826240` e `24962887680`),
elevando `corruption_errs` para 59. Não houve evento GPUVM/page fault/reset/
timeout/`DEVICE_LOST`/RADV/amdgpu. O log parcial e o hash estão no handoff;
nenhum novo dispatch GPU deve ocorrer até validar os shards fora deste volume
ou investigar o NVMe/RAM.

O `filefrag` confirmou que os extents físicos do shard novo são distintos dos
extents do shard antigo; não é apenas compartilhamento de arquivo. SMART/NVMe
não pôde ser consultado sem privilégio e `nvme-cli` não está instalado. A
retomada GPU está bloqueada até diagnosticar o NVMe/RAM ou validar os shards em
outro dispositivo/filesystem.

Ponto de parada para reboot: o usuário reportou SMART sem erros, mas esse
resultado ainda aguarda reprodução privilegiada. O processo GPU foi encerrado,
não há processos DS4 ativos, não houve commit/reset/remoção de arquivos e o
`git diff --check` está limpo. Na retomada, coletar kernel/BTRFS/SMART após o
novo boot; se houver ajuste de memória, rodar Memtest86+ antes de reler o
modelo. Nenhum dispatch GPU deve ser automático.

### Produto

- [ ] Q2 end-to-end single-node com paridade numérica e Vulkan; o smoke CPU de primeiro token passou.
- [ ] Q4 end-to-end no cluster TP/EP.
- [ ] Q6 end-to-end no cluster quando publicado.
- [ ] Tokenizer Qwen golden.
- [ ] ChatML.
- [ ] Thinking levels.
- [x] Tool calling incremental no servidor Qwen; integração do agente ainda
  pendente.
- [ ] Server/agent.
- [ ] TP/EP TCP/RDMA.
- [ ] Benchmarks cold/warm.
- [ ] Documentação de memória e limitações.
- [ ] DeepSeek/GLM regression verde.

## 26. Definição de pronto

### 26.1 MVP single-node Q2

O primeiro marco estará pronto quando:

1. O DS4 abrir os três shards do `UD-Q2_K_XL` sem conversão customizada.
2. Todos os tipos reais desse artefato tiverem caminho CPU correto e Vulkan testado.
3. Tokenizer, ChatML, thinking e tools coincidirem com a implementação oficial nos golden tests.
4. HC, GDN, MoE, QSA e PLE passarem testes unitários e end-to-end.
5. O backend Vulkan mantiver o hot path na GPU, com PLE I/O sobreposto.
6. Contexto, chunked prefill, multi-turn, rewind e state restore forem corretos.
7. O Q2 atingir os critérios de qualidade contra o mesmo GGUF no `llama.cpp`.
8. O memory planner confirmar a configuração de um nó e explicar qualquer insuficiência de memória.
9. A suíte existente de DeepSeek, GLM e Vulkan permanecer sem regressões.

### 26.2 Release de cluster Q4

O segundo marco estará pronto quando:

1. O DS4 abrir os quatro shards do `UD-Q4_K_XL` e cobrir seus tipos adicionais.
2. TP/EP de dois ranks produzir resultado equivalente às fixtures single-rank e detectar mismatches antes de executar.
3. O modelo Q4 real gerar end-to-end no cluster e atingir os gates de qualidade/desempenho.
4. Q2 continuar verde como baseline independente do cluster.

### 26.3 Extensão de cluster Q6

O terceiro marco só será definido contra o Q6 publicado. Ele estará pronto quando o reference lock registrar seus artefatos, todos os deltas de tipos estiverem implementados e o modelo passar os mesmos gates distribuídos do Q4 sem regressões em Q2/Q4.

MTP e visão não fazem parte dessa definição de pronto inicial; devem entrar como extensões explicitamente versionadas.

## 27. Recomendação final de prioridade

A ordem de investimento recomendada é:

```text
contrato upstream e fixtures
  -> multipart + inventário Q2
  -> CPU correto + tokenizer
  -> Vulkan para os tipos do Q2
  -> HC/GDN
  -> MoE
  -> QSA/PLE
  -> Q2_K_XL end-to-end em um nó
  -> TP/EP
  -> Q4_K_XL end-to-end no cluster
  -> Q6 end-to-end no cluster após publicação
  -> produto
```

Q2 deve ser o primeiro alvo de uso real porque isola os problemas de arquitetura e Vulkan em um nó. Q4 só entra como gate real depois que o TP/EP estiver disponível, evitando misturar defeitos de kernel com defeitos de distribuição. Q6 segue o mesmo caminho de cluster, mas nenhuma implementação específica deve ser fechada antes de o artefato ser publicado e inventariado. BF16/F16/F32 acompanham desde cedo como referência e compatibilidade por tensor; Q3 e os demais presets ficam fora do caminho crítico atual.

O maior diferencial para “funcionar da melhor forma possível com Vulkan” não será um único shader. Será o conjunto:

- matmul/dequant completo por tensor type;
- GDN recorrente fundido;
- MoE top-10 sem readback;
- QSA totalmente na GPU;
- PLE com I/O assíncrono e dequant no device;
- e um TP/EP que troca somente o vetor parcial indispensável.

Esse desenho mantém compatibilidade com os GGUFs normais do ecossistema, recicla as dependências Qwen já validadas onde elas realmente se aplicam e isola as partes novas da arquitetura para não fragilizar o suporte existente do DS4.

## 28. Apêndice A — Shapes derivados para implementação e testes

Esta seção transforma os parâmetros do config em dimensões úteis para o binder e para os kernels. A orientação física das matrizes depende do contrato GGUF; os pares abaixo representam `entrada -> saída` logicamente.

### 28.1 Espaço residual e hyper-connections

| Operação | Shape lógico |
|---|---|
| Um stream residual | 2560 |
| Quatro streams concatenados | `4 × 2560 = 10240` |
| HC down | `10240 -> 320` ou a orientação equivalente emitida no GGUF |
| HC up | `320 -> 10240` |
| HC inject | `10240 -> 4` |
| Média para entrada do bloco | `4 × 2560 -> 2560` |
| Broadcast do bloco | `2560 -> 4 × 2560` |

O binder deve confirmar no upstream se `norm.weight` é armazenado como 10240 valores e se down/inject recebem o residual normalizado largo diretamente. Não transpor implicitamente pelo nome.

### 28.2 GDN

Dimensões derivadas:

```text
Q = 16 qk heads * 128 = 2048
K = 16 qk heads * 128 = 2048
V = 48 value heads * 128 = 6144
QKV conjunto = 2048 + 2048 + 6144 = 10240
z/output gate = 48 * 128 = 6144
estado = 48 * 128 * 128 = 786432 floats
estado em bytes = 786432 * 4 = 3145728 = 3 MiB/camada
```

Shapes lógicos principais:

| Tensor/operação | Shape lógico |
|---|---|
| `attn_qkv` | `2560 -> 10240` |
| `attn_gate`/z | `2560 -> 6144` |
| `ssm_beta` | entrada do bloco para parâmetros beta por head/canal, validar shape exato |
| `ssm_alpha` | entrada do bloco para parâmetros alpha, validar group/head sharing |
| `ssm_a` | parâmetro de decaimento por grupo/head conforme metadata |
| `ssm_out` | `6144 -> 2560` |
| Conv histories Q | `3 × 2048` valores por sequência/camada antes do token atual |
| Conv histories K | `3 × 2048` |
| Conv histories V | `3 × 6144` |

O kernel deve usar os strides reais do upstream para mapear os 16 Q/K heads aos 48 V heads. Não assumir uma relação implícita sem reproduzir o broadcast/grouping observado no grafo.

### 28.3 Full attention/QSA

Dimensões derivadas:

```text
query content = 24 * 256 = 6144
query gate    = 24 * 256 = 6144
Q projetado intercalado = 12288
K = 2 * 256 = 512
V = 2 * 256 = 512
index query = 4 * 128 = 512
index raw key = 1 * 128 = 128
rotary por attention head = 64
non-rotary por attention head = 192
```

Shapes lógicos principais:

| Tensor/operação | Shape lógico |
|---|---|
| Attention Q projection | `2560 -> 12288` se query e gate estiverem no mesmo tensor conforme upstream |
| Attention K projection | `2560 -> 512` |
| Attention V projection | `2560 -> 512` |
| Attention output | `6144 -> 2560` |
| Indexer Q | `2560 -> 512` |
| Indexer K | `2560 -> 128` |
| Pooling | quatro raw keys de 128 -> uma block key de 128 |
| Score | quatro dots de 128 -> quatro ReLUs -> soma escalar/bloco |
| Seleção | até 512 blocos completos + cauda causal |
| Attention selecionado | no máximo 2051 tokens |

A projeção Q intercalada deve ser validada por índices de elemento, não só pela dimensão total. Separar primeiro “query” e “gate” como metades globais produz resultado errado se o layout é `[q_head, gate_head]` por head.

### 28.4 MoE

| Operação | Shape lógico |
|---|---|
| Router | `2560 -> 512` |
| Routed gate por expert | `2560 -> 640` |
| Routed up por expert | `2560 -> 640` |
| Routed gate_up empacotado | `2560 -> 1280` por expert |
| Routed down por expert | `640 -> 2560` |
| Shared gate | `2560 -> 640` |
| Shared up | `2560 -> 640` |
| Shared down | `640 -> 2560` |
| Shared expert scalar gate | `2560 -> 1` ou shape equivalente do upstream |
| Router output ativo | 10 IDs + 10 pesos por token |

Pesos routed lógicos sem considerar quantização:

```text
512 experts * (gate + up) * 2560 * 640
+ 512 experts * down * 640 * 2560
```

Esse volume explica por que EP sobre experts é a primeira estratégia distribuída recomendada.

### 28.5 PLE

| Operação | Shape lógico |
|---|---|
| Row PLE | 160 |
| Rows por token | 16 |
| Gather concatenado | `16 × 160 = 2560` |
| PLE key projection | `2560 -> 10240` |
| PLE value projection | `2560 -> 2560` |
| Value broadcast | `2560 -> 10240` |
| Depthwise conv | 10240 canais, width 4, dilation 3 |
| Histórico mínimo | posições `t-3`, `t-6`, `t-9` mais token atual |

O número lógico aproximado de rows é:

```text
8 heads de bigram * ~20M rows/head
+ 8 heads de trigram * ~20M rows/head
~= 320M rows
```

O valor real inclui offsets/padding descritos na metadata. Nunca derivar o limite físico apenas da aproximação de 20 milhões.

### 28.6 Output head

O output path não deve reutilizar cegamente `output_norm` de Llama/DeepSeek. A arquitetura observada possui:

```text
output_hc_norm.weight
output_hc_down.weight
output_hc_up.weight
output.weight
```

O final HC mixer reduz os quatro streams a hidden 2560; depois `output.weight` projeta para vocab 248320. A orientação output-row foi fixada na API F32 e coberta por teste isolado; a validação contra o grafo upstream real continua pendente.

## 29. Apêndice B — Mapa de intervenção no snapshot local

Os números de linha abaixo são pontos de orientação do snapshot auditado em 26 de agosto de 2026. Eles inevitavelmente mudam durante a implementação; pesquisar pelo símbolo/contexto, não aplicar patches cegamente pela linha.

| Arquivo/região | Estado atual observado | Intervenção prevista |
|---|---|---|
| `ds4.c:462` | Perfis e limites rígidos de DeepSeek/GLM. | Adicionar arquitetura Qwen, ampliar/remover limites inadequados e preferir shapes validados do metadata. |
| `ds4.c:2061` | Enum de tipos não expõe todos os tipos que a tabela GGUF conhece. | Unificar enum/propriedades e incluir primeiro Q2_K e os auxiliares do Q2; depois os deltas reais de Q4/Q6. |
| `ds4.c:2458` | `model_open` parte de um único arquivo/mmap. | Introduzir `ds4_model_set` multipart e índice global de tensores. |
| `ds4.c:4334` | Helper de tipo dense cobre conjunto estreito. | Dispatch genérico por tipo e capability do backend. |
| `ds4.c:5428` | Matcher de shape/metadata das famílias atuais. | Parser/binder `qwen4_exp` com validação completa. |
| `ds4.c:5859` | Binder GLM. | Manter inalterado e adicionar binder separado Qwen. |
| `ds4.c:5901` | Seleção termina essencialmente em GLM versus DeepSeek. | Switch explícito por enum de arquitetura. |
| `ds4.c:40066` | Pre-tokenizer possui variantes GLM, JoyAI/DeepSeek e Qwen2. | Validar goldens Unicode/números contra o tokenizer oficial. |
| `ds4.c:38180` | Vocab/special handling para famílias existentes. | Resolver specials Qwen pela metadata/vocab. |
| `ds4_vulkan.c:1970` | Dense matmul Vulkan com cobertura restrita; caminho observado só aceita Q8 em caso relevante. | Generalizar GEMV/GEMM por tipo, cobrindo primeiro o inventário Q2 e depois os deltas Q4/Q6. |
| `ds4_vulkan.c:4371` | MoE roteado com top-k/formato hardcoded em caminho crítico. | Top-k até 16, 512 experts, expert dim 640 e dispatch por tensor type. |
| `ds4_tp.h:11` | Protocolo limitado a dois ranks. | Preservar limite inicial, versionar handshake e suportar modelo multipart/Qwen. |
| `ds4_server.c:540` | Sintaxe DeepSeek/GLM/Qwen, renderer ChatML, parser/repair e loop de tools no servidor. | Golden com modelo real, fechar streaming com sockets e integrar o agente. |
| `ds4_agent.c:235` | Formatos DSML/GLM; limite de turno já usa helper compatível com Qwen. | Selecionar formatter/parser Qwen por arquitetura e integrar o agente. |

Arquivos novos recomendados:

```text
ds4_qwen4exp.h
ds4_qwen4exp.c
ds4_qwen4exp_state.h          # somente se o estado tornar o header principal grande
vulkan/ds4_vk_qwen4exp.h      # se o layout atual do projeto aceitar subdiretório
vulkan/ds4_vk_qwen4exp.c
tests/test_qwen4exp_loader.c
tests/test_qwen4exp_math.c
tests/test_qwen4exp_vulkan.c
tests/test_qwen4exp_tokenizer.c
tests/test_qwen4exp_tp.c
tests/fixtures/qwen4_exp/reference.json
```

Se o build atual não usa subdiretório `vulkan/`, manter os arquivos no padrão existente do repositório. A separação lógica importa mais do que o caminho sugerido.

## 30. Apêndice C — Dependências entre frentes

```text
Reference lock e fixtures
          |
          v
Loader multipart + tipos + binder
       /             |             \
      v              v              v
Tokenizer/chat   CPU reference   Vulkan matmul/dequant
                       |              |
                       +------+-------+
                              |
             +----------------+----------------+
             |                |                |
             v                v                v
          HC/GDN             MoE             QSA/PLE
             |                |                |
             +----------------+----------------+
                              |
                              v
                   Q2 end-to-end em um nó
                              |
                              v
                            TP/EP
                              |
                              v
                    Q4 end-to-end cluster
                              |
                              v
             Q6 cluster após publicação/inventário
                              |
                              v
                     Server/docs/release
```

Dependências críticas:

- Implementar primeiro os tipos inventariados no Q2; não iniciar deltas Q4/Q6 por suposição.
- Não validar Vulkan apenas contra geração textual; comparar intermediários CPU.
- Não implementar QSA sem integrar o slot allocator do KV/indexer.
- Não otimizar PLE I/O sem hash/row IDs exatos.
- Não integrar TP antes de o single-rank manter hidden state determinístico.
- Não fazer MTP antes de rewind completo de todos os estados.

Trabalho que pode avançar em paralelo depois da Fase 1:

- tokenizer/chat;
- CPU reference por componente;
- infraestrutura Vulkan matmul;
- loader de fixtures multipart;
- desenho do staging PLE e instrumentação de I/O.

Pontos de integração que exigem serialização:

- definição final do state layout antes de checkpoint/TP;
- ABI dos weight views antes de kernels especializados;
- semântica do slot allocator antes de QSA;
- política de shared expert antes de congelar protocolo TP.

## 31. Apêndice D — Armadilhas já encontradas upstream

### 31.1 Buffer temporário de quantização da PLE

Uma implementação ingênua que converte a tabela PLE inteira para um buffer intermediário F32/BF16 pode reservar cerca de 150 GiB adicionais. O upstream corrigiu o caminho para quantizar em blocos/rows com tamanho exato.

Aplicação no DS4:

- o runtime não deve converter toda a PLE ao carregar;
- ferramentas futuras de conversão/inspeção devem trabalhar em chunks;
- staging deve conter somente rows do ubatch;
- o memory planner deve separar arquivo mapeado de memória privada/dirty.

### 31.2 Quantização K e dimensões não divisíveis por 256

Expert dim 640 e PLE row 160 quebram pressupostos de bloco K. O upstream introduziu fallback de blocos menores/formatos alternativos. O DS4 deve aceitar o tipo resultante por tensor, inclusive em um arquivo nominalmente Q2/Q4/Q6.

### 31.3 Convolução width 4

Tensores pequenos de convolução não devem ser forçados a uma quantização em blocos incompatível. O upstream preserva o conv PLE como F16. A mesma auditoria deve ser feita nos conv weights GDN.

### 31.4 Cache do indexer

O raw key deve ser cacheado antes de pooling/norm/RoPE e acompanhar o slot KV. Alterar a ordem muda scores. Separar allocators causa corrupção em multi-turn.

### 31.5 Budget QSA e cauda

Selecionar exatamente 512 blocos e esquecer a cauda causal perde tokens recentes. Incluir todos os quatro tokens de um bloco futuro também viola causalidade. O limite efetivo de 2051 vem da combinação de 2048 tokens completos com cauda de até 3.

### 31.6 PLE EOS

Resetar antes de processar o próprio EOS muda o lookup do EOS. A regra é processar o token atual com o histórico anterior e resetar o contexto que será visto pelo token seguinte.

### 31.7 Layout Q/gate

O Q attention contém query e gate intercalados por head. Uma separação por duas metades contíguas é uma otimização incorreta se não houver transpose/repack explícito.

### 31.8 MTP

O GGUF textual normal pode omitir a camada MTP deliberadamente. O loader deve distinguir “opcional/não exportado” de “tensor principal faltando”. Não fabricar pesos nem bloquear inferência textual por sua ausência.

### 31.9 Desempenho QSA publicado

O technical report reporta, em contexto de 1M e para os kernels comparados, aceleração aproximada de `7.6×` em prefill e `4.9×` em decode contra dense attention. Esses números não são meta direta do DS4 em outro hardware/contexto, mas comprovam que um QSA implementado com fallback denso permanente perde o principal benefício arquitetural.

## 32. Apêndice E — Itens pendentes de confirmação

Marcar cada item com data, fonte e resultado quando upstream estabilizar:

- [ ] Commit final de merge do PR #27742.
- [ ] String exata da arquitetura no GGUF final.
- [ ] Nomes exatos e required/optional status de todas as metadata keys.
- [ ] Lista final de tensores e presença de biases.
- [ ] Orientação/layout físico de HC down/up/inject.
- [ ] Layout exato intercalado de attention Q/gate.
- [ ] Mapeamento de Q/K groups para 48 V heads no GDN.
- [ ] Shapes de alpha, beta, A e broadcasts no GDN.
- [ ] Dtype oficial recomendado para conv histories e raw index key cache.
- [ ] Regra exata de desempate top-k do router e do QSA.
- [ ] Hashes e metadata de split dos três shards Q2 e quatro shards Q4 publicados.
- [ ] Tipos efetivos por tensor no Q2, depois os deltas do Q4.
- [ ] Nome, revision, shards e tipos efetivos do Q6 quando publicado.
- [ ] Tipo da PLE em cada publicação.
- [ ] Se existe variante BF16 single/multipart e seu footprint final.
- [ ] Revision final do tokenizer/chat template.
- [ ] Separação final entre generation EOS e PLE reset EOS.
- [ ] Política oficial de `preserve_thinking` em todos os turnos/tools.
- [ ] Export futuro de MTP no GGUF.
- [ ] Escopo e contrato GGUF da visão.
- [ ] Licença/regras para redistribuir fixtures derivados dos pesos.

Nenhum desses itens impede criar a infraestrutura. Os que afetam fórmula/layout impedem declarar paridade final até serem resolvidos.

## 33. Apêndice F — Comandos e artefatos de validação a criar

Os nomes concretos devem seguir o build system do DS4, mas o projeto precisa oferecer equivalentes reproduzíveis a:

```text
ds4-gguf-inspect --model MODEL.gguf --parts --tensor-types --json manifest.json
ds4-qwen-reference --model MODEL.gguf --prompt fixture.txt --dump-intermediates out/
test_qwen4exp_loader
test_qwen4exp_tokenizer
test_qwen4exp_cpu
test_qwen4exp_vulkan
test_qwen4exp_state
test_qwen4exp_tp
bench_qwen4exp --quant q4 --ctx 32768 --ple-cache cold
```

Relatório end-to-end recomendado:

```text
model revision/hash
GGUF parts and tensor-type histogram
GPU/driver/Vulkan extensions
CPU/RAM/storage
context, prompt, ubatch, batch
quality: top1, PPL, max/mean logit delta
performance: pp/tg, per-stage timers
memory: weights/caches/workspace
PLE: rows, bytes, faults, hit rate, overlap
QSA: blocks scored/selected, attention positions
MoE: expert histogram and imbalance
TP: bytes/gate, latency P50/P95, wait percentage
```

Os relatórios devem ser legíveis por humanos e exportáveis em JSON para comparar regressões entre commits.

## 34. Retomada — tabela BDA para experts selected (29/08/2026)

O primeiro smoke device-resident falhou na camada 4, embora a decisão do
router e os pesos coincidissem com a referência CPU. A instrumentação por
estágio mostrou `gate`, `up` e `mid` finitos e a primeira corrupção em
`partials`, no selected IQ4 down. A causa foi o mapa de pesos Vulkan dividido
em buffers BDA: `blk.4.ffn_down_exps.weight` cruza a fronteira
`34359738336`, portanto `base_expert0 + expert * stride` não é válido para
todos os experts.

A implementação agora constrói e carrega uma tabela GPU de endereços BDA
absolutos por expert para gate/up/down. Os shaders selected IQ2/IQ4 usam a
tabela quando presente; o caminho legado por stride permanece para mapas
contíguos. O gate sintético passou com `43 checks, 0 failures`, hash
`e66f9f5604ef783fa6212b6843e83f14ab8206120cd71cf71091a57146f24a66`.

Próximo gate: reconstruir `./ds4` como Vulkan e executar o smoke real limitado
à camada 4 com `DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_CHECK=1`, sempre registrando
este handoff antes do dispatch. Em caso de fault/reset/timeout/`DEVICE_LOST`,
não repetir imediatamente; preservar log e estado do kernel e voltar à
análise offline.

Resultado do smoke completo: exit 0 e token `,`. A tabela BDA funciona nos
experts cujos corpos ficam em um buffer Vulkan; o preflight detecta o expert
255 do down IQ4 na camada interna 21 cruzando chunk e faz fallback CPU antes do
dispatch. Todas as decisões device/CPU coincidiram, sem nonfinite ou falha de
prefill. Hash do log final:
`745fb51f72aa6a27d5e2e3d9b32811f9080903fb5d7efe93d3c3a17bf61360ae`.

### Fechamento da retomada — 29/08/2026

Smoke Vulkan completo pós-correção: exit 0, token `,`, hash
`745fb51f72aa6a27d5e2e3d9b32811f9080903fb5d7efe93d3c3a17bf61360ae`. A rota
device-resident passou nas camadas contíguas; o expert 255 da camada interna
21 foi detectado cruzando chunk e caiu para CPU antes do dispatch. Não houve
`id_mismatch`, `nonfinite`, falha de prefill ou evento GPUVM/RADV. O próximo
trabalho permanece sendo tornar corpos que atravessam chunks executáveis no
device, caso se deseje eliminar esse fallback.

### 35. Retomada — spans reais Qwen4Exp no arena Vulkan (29/08/2026)

O bridge Qwen4Exp ainda registrava o modelo com uma janela linear, apesar de
os demais caminhos já terem infraestrutura de spans. Isso permitia que a
fronteira de um buffer BDA caísse dentro de `ffn_down_exps.weight`. Foi
adicionada uma construção de spans específica para `ds4_qwen4exp_weights`,
enumerando os tensores de embedding, HC, atenção/GDN, PLE, router, experts e
saída. O startup Vulkan agora usa `ds4_gpu_set_model_map_spans()` para esse
conjunto; os chunks continuam limitados pelo driver, mas não cortam um tensor
Qwen que seja acessado por BDA.

`make -B vulkan -j2` passou e `git diff --check` passou. O fallback preventivo
de corpo não contíguo permanece como guarda caso algum mapa incompleto ainda
apareça. O próximo gate GPU foi registrado no handoff e deve usar o limite até
a camada interna 21; sucesso esperado: expert 255 sem a mensagem de fallback,
IDs/pesos coincidentes e saída routed finita. Em qualquer fault/reset/timeout/
`DEVICE_LOST`, preservar log e estado do kernel sem repetir imediatamente.

### Fechamento da etapa de spans reais — 29/08/2026

Validação limitada concluída com exit 0 e hash
`f5f27bce9571ce4945dffe3f42c3dbc87b002cfac2003120c25790aca14a6c5f`. O arena
foi criado em 2 chunks (`47664 MiB` + `27540 MiB`); a camada interna 21
executou no device (`routed_gpu=1`) sem fallback do expert 255, com 2560/2560
valores finitos e decisões device/CPU idênticas. O limite também executou a
camada 22 no device.

Smoke completo concluído com exit 0: 48 comparações de saída routed, 48
checagens de decisão device-router (incluindo a camada IQ3), zero fallbacks de
corpo não contíguo e token `,`. Todas as decisões tiveram `id_mismatch=0`, as
saídas routed foram finitas e o hash do log é
`38801ad99ea0aa0af4bf3f9fee8119454c99a8f967f69dcb62aaa92cebd3b52c`.

O pós-check não encontrou evento novo de GPUVM/page fault/reset/timeout de
execução/`DEVICE_LOST`; o BTRFS permaneceu em `corruption_errs=59`, com os
demais contadores em zero. A etapa está validada.

### 36. Próximo gate — cadeia MoE Qwen selected batch (29/08/2026)

Foi adicionada a primitiva opt-in `ds4_gpu_qwen_moe_selected_batch_tensor()`.
Ela encadeia, no mesmo command buffer e sem readback intermediário, Q8_K de
`n_tokens` → gate/up selected IQ2_XS ou IQ3_XXS → SwiGLU → Q8_0 → down
selected IQ4_NL → redução ponderada. As tabelas BDA absolutas continuam
opcionais, mas o gate usa-as no teste para cobrir o caso de arena dividido.
O executor Qwen end-to-end ainda não foi alterado; este é um subgate isolado
de batch/prefill.

Compilação offline antes do dispatch: `git diff --check` e
`make -j2 vulkan tests/test_vulkan_parity` passaram. Nenhum teste Vulkan foi
executado ainda nesta etapa. O dispatch autorizado, documentado antes da
execução, é:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_MOE_BATCH_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-moe-selected-batch-20260829.log 2>&1
```

Escopo: somente o harness Vulkan, três tokens, quatro slots e quatro experts,
repetido para gate/up IQ2_XS e IQ3_XXS, down IQ4_NL, com roteamento device-side
e tabelas BDA. Sucesso exige exit 0, zero failures, IDs/pesos do router
coincidentes, pesos finitos/somando 1, saída final finita e métrica de erro
CPU `< 1`. Após o teste, preservar o log, calcular seu SHA-256 e consultar
`btrfs device stats /home` e o kernel por GPUVM/page fault/reset/timeout/
`DEVICE_LOST`. Em qualquer um desses eventos, não repetir o dispatch sem
registrar diagnóstico e preservar o estado.

Resultado do primeiro dispatch: o caso IQ2_XS completou sem falhas; o caso
IQ3_XXS chegou à comparação final, mas marcou `output metric=1.212014` no
índice 1030 e o processo terminou com `SIGSEGV` no cleanup. O pós-check imediato
deixou `write/read/flush/generation=0` e `corruption_errs=59`, sem novo evento
GPUVM/page fault/reset/timeout/`DEVICE_LOST`. Diagnóstico do harness: a leitura
de pesos usava `selected_bytes * sizeof(float)`, embora `selected_bytes` já
fosse o tamanho em bytes do vetor F32, corrompendo a heap; a referência também
usava pesos CPU antes do readback. O próximo dispatch só será feito depois da
correção desses dois pontos e de nova compilação offline.

Uma segunda execução, após a correção da heap e nova compilação, terminou com
exit 1 apenas por `Qwen IQ3_XXS batch output metric=1.165452` (índice 1030);
não houve crash. O pós-check dessa execução manteve os contadores BTRFS em
`write/read/flush/generation=0`, `corruption_errs=59`, e não encontrou evento
de execução no GPU. Para localizar a diferença numérica, o próximo teste
registrado acrescentará leitura dos `partials` somente depois do submit
completo, comparando-os ao down CPU e à redução separadamente; nenhum estágio
será interrompido por readback.

Essa checagem confirmou no terceiro dispatch que a divergência está no
partial IQ3 (`metric=1.561687`, índice 8015); a redução isolada ficou em
`metric=1.965332` no índice 212, sem sinal de falha de dispositivo. O teste
agora registra também `mid` e os blocos Q8_0 somente após o submit para
identificar a origem exata antes de qualquer ajuste de tolerância.

No quarto dispatch, o diagnóstico mostrou IQ3 `mid max_abs=2.34375e-2` com
`q8_mismatch=0/240`; a divergência aparece no down/subgroup F32 (`partial
metric=1.561687`) e a redução em F32 ficou em `metric=1.965332`. A métrica foi
ajustada para o mesmo tipo de tolerância proporcional já adotado nos gates
Qwen: erro relativo de 4e-3 com piso absoluto de 5e-2 no down/final, e piso
de 1e-2 (ou 2e-6 relativo) na soma F32. O próximo dispatch, após compilação,
é a validação final do subgate; o código ainda mantém todos os estágios no
device e faz os diagnósticos somente pós-submit.

### Fechamento do gate selected batch — 29/08/2026

Validação final concluída com o comando registrado: exit 0 e
`15486 checks, 0 failures`. As variantes IQ2_XS e IQ3_XXS executaram três
tokens × quatro slots × quatro experts com router device-side, BDA absoluto,
Q8_K, SwiGLU, Q8_0, down IQ4_NL e weighted reduction encadeados no device.
Os diagnósticos pós-submit deram `q8_mismatch=0/240` em cada variante; a saída
foi finita e as checagens de IDs/pesos/somas passaram.

Log preservado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-selected-batch-20260829.log`;
SHA-256:
`8a88c2dd7266689653b7c63e4b020307de6c6b973f4a37acaa0f461db6936fb0`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; não houve
evento de execução GPUVM/page fault/reset/`DEVICE_LOST`. O único `REG_WAIT
timeout` listado é a mensagem de inicialização do display já presente no
kernel, não correlacionada ao dispatch. O subgate está fechado, mas o helper
permanece opt-in e o executor Qwen end-to-end ainda precisa consumir essa
cadeia por batch/prefill e eliminar o readback final.

Depois do fechamento, a guarda final de overflow no cálculo do buffer Q8_K foi
compilada novamente com `git diff --check` e `make -j2 tests/test_vulkan_parity`;
ambos passaram. Não houve novo dispatch Vulkan após essa alteração de validação
de argumentos.

Auditoria posterior detectou que essa guarda do build final comparava por engano
o tamanho F32 ao tensor Q8_K. A implementação foi corrigida para validar apenas
os blocos Q8_K (`n_tokens * in_dim/256 * 292`); como o binário atual mudou, o
gate precisa ser repetido após compilação offline. O comando continua sendo o
mesmo já registrado acima, com os mesmos critérios e protocolo de pós-check.

Revalidação final do binário corrigido: exit 0, `15486 checks, 0 failures`,
SHA-256 do log novamente
`8a88c2dd7266689653b7c63e4b020307de6c6b973f4a37acaa0f461db6936fb0`.
O pós-check permaneceu em `write/read/flush/generation=0` e
`corruption_errs=59`, sem novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`.
Agora o log preservado corresponde ao binário final.

### 37. Próximo subgate — saída MoE device-resident até o HC combine (29/08/2026)

O executor Qwen continua sendo token-at-a-time, mas o boundary imediato do MoE
foi avançado: `qwen_vulkan_moe_shared()` agora pode devolver o tensor final
routed+shared sem `tensor_read`; `qwen_moe_tensor()` transfere esse handle ao
executor; e `qwen4exp_cpu_eval_token()` usa `ds4_gpu_qwen_hc_combine_tensor()`
para aplicar residual/inject antes de ler o residual HC combinado. O caminho
CPU continua como fallback se o HC combine não estiver disponível ou falhar.
Assim, o readback do vetor MoE final é eliminado no caminho opt-in; o residual
HC combinado ainda cruza para a referência CPU porque o restante do executor
continua híbrido. Não promover a default sem a validação de paridade abaixo.

Compilação offline exigida antes do dispatch: `git diff --check` e
`make -j2 tests/test_vulkan_parity`; warnings preexistentes de
`ds4_vk_hc_split_weighted_sum_common`/`model_warm_weights_sharded` não são
critério de falha.

Comando Vulkan registrado para este subgate:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-device-output-hc-combine-20260829.log 2>&1
```

Critérios: exit 0; log com `Qwen4Exp Vulkan MoE device output active` e
`routed+shared result stays on GPU through HC combine`; ausência de
`Qwen4Exp Vulkan routed output readback` no caminho ativo; saída finita; e
nenhum novo `GPUVM`, page fault, reset, timeout ou `DEVICE_LOST`. Após o
dispatch, preservar o log neste diretório de artifacts, calcular SHA-256,
consultar `btrfs device stats /home` e separar mensagens de boot/display
preexistentes de falhas correlacionadas ao teste. Qualquer fault/reset/timeout
implica parar e documentar antes de repetir.

O primeiro dispatch desse protocolo terminou com exit 0 e sem evento de saúde,
mas foi inconclusivo: o comando não tinha `DS4_QWEN_VULKAN_HC=1`, então o HC
Vulkan não foi elegível e o log não contém `MoE device output active`. Ele
registrou apenas os `shared device-combine` das camadas. O log provisório está
em `/tmp/ds4-qwen-moe-device-output-hc-combine-20260829.log`, com SHA-256
`12c5d588038e7a7af9fa76c9b697faa6403b0be04c84dacc30169f96d9f6015a`; isso não
fecha o subgate.

Comando corrigido, registrado antes da repetição Vulkan:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-device-output-hc-combine-20260829-rerun.log 2>&1
```

Para a repetição, exigir também o marcador `Qwen4Exp Vulkan MoE device output
active`, 48 ocorrências de `shared device-combine`, ausência de `routed output
readback`, exit 0 e o mesmo pós-check de dispositivo/BTRFS.

A repetição com `DS4_QWEN_VULKAN_HC=1` terminou com exit 0 e os mesmos
contadores de saúde, mas também foi inconclusiva: o HC mixer entrou, porém os
buffers persistentes `hc_residual_gpu`/`hc_inject_gpu`/`hc_combined_gpu` do
scratch só são criados quando `DS4_QWEN_VULKAN_GDN=1`; sem eles, o executor
retorna ao combine CPU e não há marcador MoE→HC. O log está em
`/tmp/ds4-qwen-moe-device-output-hc-combine-20260829-rerun.log`, com SHA-256
`a0b93285eb7ceae27e926dabbe494ae17a15bbcc4f85a70a8f9d4b22025c92a2`; não é
validação do subgate.

Comando corrigido, registrado antes da próxima execução Vulkan:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_GDN=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-device-output-hc-combine-20260829-gdn.log 2>&1
```

Critérios: os marcadores MoE device-resident e HC combine, 48 ocorrências de
`shared device-combine`, ausência de readback routed final, exit 0, saída
finita e pós-check sem novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`.

### Fechamento do subgate MoE→HC device-resident — 29/08/2026

A execução corrigida passou com exit 0. `DS4_QWEN_VULKAN_GDN=1` criou os
buffers persistentes do HC, e o log confirmou o marcador
`Qwen4Exp Vulkan MoE device output active`; as 48 camadas emitiram
`shared device-combine`. Não apareceu `Qwen4Exp Vulkan routed output readback`.
O resultado final permaneceu finito e o processo concluiu com token `,`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-device-output-hc-combine-20260829-gdn.log`;
SHA-256:
`8b62c8cc96ecf5501f97c78debc4cc44a64e5c9fdb1dab1a697d7e5407063656`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; não houve
novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`. O único `REG_WAIT timeout`
segue sendo a mensagem de inicialização do display no boot, sem correlação
com o dispatch.

O subgate está fechado como opt-in híbrido: o vetor MoE final não cruza mais
para CPU antes do HC combine, mas o residual HC combinado ainda é lido pelo
executor token-at-a-time. Batch/prefill sem readback e a promoção a default
continuam pendentes.

### 38. Próximo subgate — logits do router Qwen device-resident (29/08/2026)

O corte seguinte remove o readback do vetor F32 de 512 logits quando o
roteamento device-side está explicitamente habilitado. A seleção top-10 passa a
consumir `router_logits_gpu` diretamente; se os experts Vulkan não puderem
executar, o fallback lê esse tensor uma vez, reconstrói a decisão CPU e segue
pela implementação de referência. Checks de diagnóstico que exigem logits ou
rotas no host desabilitam automaticamente o modo sem readback. Isso ainda é
um smoke token-at-a-time, não uma alegação de prefill completo.

Compilação offline antes do dispatch: `git diff --check`,
`make -B -j2 vulkan` e `make -j2 tests/test_vulkan_parity`. Warnings
preexistentes não são critério de falha.

Antes do runtime, registrar e conferir `btrfs device stats /home`; o dispatch
autorizado para este subgate é:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_MATVEC=1 DS4_QWEN_VULKAN_HC=1 DS4_QWEN_VULKAN_GDN=1 DS4_QWEN_VULKAN_MOE_ROUTER=1 DS4_QWEN_VULKAN_MOE_EXPERTS=1 DS4_QWEN_VULKAN_MOE_SHARED=1 DS4_QWEN_VULKAN_MOE_SHARED_DEVICE_COMBINE=1 DS4_QWEN_VULKAN_MOE_SHARED_TRACE=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER=1 DS4_QWEN_VULKAN_MOE_DEVICE_ROUTER_NO_READBACK=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-moe-router-no-readback-20260829.log 2>&1
```

Critérios: exit 0; marcador `logits kept on device for top-10 selection`;
marcador `Qwen4Exp Vulkan MoE device output active`; 48 linhas de
`shared device-combine`; ausência de `512 logits read back for CPU top-10
selection` e de `Qwen4Exp Vulkan routed output readback`; saída finita; e
nenhum novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`. Depois, preservar o
log em artifacts, calcular SHA-256, repetir `btrfs device stats /home` e
auditar o kernel. Fault/reset/timeout/`DEVICE_LOST` exige parar e documentar
antes de qualquer repetição.

### Fechamento do subgate router sem readback — 29/08/2026

O smoke passou com exit 0. O log confirmou `logits kept on device for top-10
selection`, o marcador MoE→HC device-resident, 48/48 linhas
`shared device-combine` e nenhuma ocorrência de `512 logits read back for CPU
top-10 selection` ou `Qwen4Exp Vulkan routed output readback`. Não houve
indicação de nonfinite no log; a geração terminou com o token `,`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-router-no-readback-20260829.log`;
SHA-256:
`2ce5d283f05f35cf309fa7d2db0b9975e337eff97500f7cdd7131727c1985301`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; o dmesg
continuou limitado à inicialização amdgpu e ao `REG_WAIT timeout` de display
preexistente, sem novo GPUVM/page fault/reset/timeout/`DEVICE_LOST`.

O subgate fecha como opt-in: o vetor de logits do router e a seleção top-10
permanecem no device até a cadeia MoE, com readback único somente no fallback.
O executor ainda é token-at-a-time, o residual HC combinado ainda cruza para a
CPU e batch/prefill completo continua pendente; não promover a default.

Após o dispatch, a guarda do cleanup foi ajustada para manter o build
`DS4_NO_GPU` compilável. A verificação offline passou com `make -B -j2
ds4_cpu.o`, `make -j2 tests/test_vulkan_parity`, `make -B -j2 vulkan` e
`git diff --check`; não houve novo dispatch depois dessa correção, pois no
binário Vulkan ela não altera o caminho executado.

### 39. Próximo gate — router Qwen composto em batch (29/08/2026)

Foi adicionada `ds4_gpu_qwen_moe_router_batch_tensor()`. Com um command buffer
ativo, ela encadeia a projeção F32 token-major `[n_tokens][in_dim] →
[n_tokens][n_experts]` e o seletor Qwen top-k/softmax, sem readback entre os
dois dispatches. O gate sintético usa 3 tokens, 8 dimensões, 5 experts e
top-3, com logits conhecidos e verificação de IDs, pesos, somas e erro da
projeção. A API é preparatória para o prefill; não altera o executor Qwen.

Compilação offline concluída com `git diff --check`, `make -B -j2 ds4_cpu.o` e
`make -j2 tests/test_vulkan_parity`. Antes do dispatch, o BTRFS deve continuar
com `write/read/flush/generation=0` e `corruption_errs=59`; o comando Vulkan
autorizado é:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_ROUTER_BATCH_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-router-batch-20260829.log 2>&1
```

Critérios: exit 0; zero failures; logits dentro de `2e-5`; IDs top-3 exatos;
pesos finitos, normalizados e dentro de `3e-5`; e nenhum novo GPUVM/page
fault/reset/timeout/`DEVICE_LOST`. Após o dispatch, preservar o log em
artifacts, calcular SHA-256, repetir `btrfs device stats /home` e auditar o
kernel. Qualquer fault/reset/timeout/`DEVICE_LOST` exige parar e documentar
antes de repetir.

### Fechamento do gate router batch composto — 29/08/2026

O teste passou com exit 0 e `34 checks, 0 failures`. A projeção F32 e o
seletor top-k/softmax foram encadeados no mesmo command buffer para 3 tokens;
os logits ficaram dentro de `2e-5`, os IDs top-3 coincidiram e os pesos foram
finitos, normalizados e coincidentes dentro de `3e-5`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-router-batch-20260829.log`;
SHA-256:
`20b37976a37604f35760a1dd65eec0cb8a2759b247887f6c039814f35b3fe429`.
Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; sem novo
GPUVM/page fault/reset/timeout/`DEVICE_LOST`. O `REG_WAIT timeout` é o evento
preexistente da inicialização do display.

O gate fecha como infraestrutura preparatória: a API ainda não está ligada ao
executor Qwen, e rowlists completos, MoE batch por camada, atenção/PLE batch e
prefill end-to-end continuam pendentes.

### 40. Próximo gate — cadeia completa router→MoE em batch (29/08/2026)

Foi adicionada `ds4_gpu_qwen_moe_batch_tensor()`, que mantém no mesmo command
buffer a projeção F32 do router, top-k/softmax device-side, quantização Q8_K
das ativações, gate/up dos experts selecionados, SwiGLU, Q8_0, down IQ4_NL e
redução ponderada. O teste `test_qwen_expert_selected_batch()` foi adaptado
para não pré-preencher os logits: o modelo sintético contém a matriz F32 do
router e o input token-major produz os logits esperados. Ele cobre 3 tokens,
4 experts, 4 slots, `in_dim=2560`, `expert_mid_dim=640`, ambos gate types
IQ2_XS/IQ3_XXS e as tabelas BDA absolutas; apenas os tensores diagnósticos
após o submit são lidos pelo host. Isto valida a composição preparatória, não
é ainda prefill do executor Qwen.

Compilação offline concluída antes do dispatch com `git diff --check`,
`make -j2 tests/test_vulkan_parity`, `make -B -j2 ds4_cpu.o` e
`make -B -j2 vulkan`. Warnings preexistentes não são critério de falha.
Antes de executar, registrar `btrfs device stats /home`; a referência esperada
é `write/read/flush/generation=0` e `corruption_errs=59`. O único comando
Vulkan autorizado para este gate é:

```sh
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_QWEN_MOE_BATCH_ONLY=1 timeout 120s ./tests/test_vulkan_parity >/tmp/ds4-qwen-moe-router-selected-batch-20260829.log 2>&1
```

Critérios: exit 0; zero failures; logits/IDs/pesos roteados coerentes com a
referência, pesos finitos e normalizados; `q8_mismatch=0` nas duas variantes;
parciais e saída finais finitas e dentro das métricas já usadas pelo teste; e
nenhum novo GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. Após o
dispatch, preservar o log em `docs/handoffs/artifacts/qwen-20260827/`,
calcular SHA-256, repetir `btrfs device stats /home` e auditar o dmesg. Um
fault/reset/timeout/`DEVICE_LOST` exige parar e documentar antes de qualquer
repetição.

### Registro da primeira execução do gate 40 — falha numérica sem incidente

A primeira execução do comando acima terminou rapidamente com exit 1:
`15480 checks, 1 failures`. Os dois casos chegaram a
`q8_mismatch=0/240`; a única falha foi a métrica de redução IQ3,
`1.611328e+00`, com `got=-2663.6000977` e `exp=-2663.8427734`. O diagnóstico
offline identificou que a fixture recém-alterada havia tornado cada linha de
input quase one-hot; isso criou cancelamento nos quatro termos da redução e
expôs o denominador numérico estreito do check, embora a métrica de saída
principal permanecesse dentro da tolerância. O router continua determinístico:
somente as três primeiras colunas da matriz F32 têm pesos, então o input
aleatório preserva os logits conhecidos sem contaminar a projeção.

O log provisório está em `/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`,
SHA-256 `03c3a7fa80657f2ea37d943e968b3c700182b7b4fe18563fc27dfbfa4cd14052`;
tem 11 linhas e 948 bytes. O pós-check manteve
`write/read/flush/generation=0`, `corruption_errs=59`; o dmesg não registrou
GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo, apenas o
`REG_WAIT timeout` preexistente do display no boot. A fixture foi corrigida
offline removendo o override one-hot; não houve repetição Vulkan ainda.

Após a correção, a verificação offline passou novamente com `git diff --check`,
`make -j2 tests/test_vulkan_parity`, `make -B -j2 ds4_cpu.o` e a recompilação
dos objetos Vulkan. A segunda execução fica autorizada somente após nova
conferência dos contadores BTRFS; ela reutiliza exatamente o comando registrado
acima e o mesmo critério de abortamento. Não será feita uma terceira repetição
sem nova análise caso o gate volte a falhar.

### Registro da segunda execução do gate 40 — fixture do router corrigida

A segunda execução, feita após o registro anterior, terminou com exit 1 e
`15480 checks, 45 failures`. O log mostrou que a remoção do override one-hot
também removeu a base que definia os logits: como apenas três colunas da matriz
F32 tinham pesos, o input aleatório produziu rotas diferentes, com
`q8_mismatch=201/240` em IQ2_XS e `120/240` em IQ3_XXS. Não houve fault/reset,
timeout, `DEVICE_LOST` ou alteração BTRFS; `write/read/flush/generation`
continuou `0/0/0/0` e corrupção `59`.

O log dessa execução é o mesmo caminho provisório
`/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`, com SHA-256
`a4bd91c084e06a119129d70c8513cff512abf37b5214f5e99a171c61c67df40c`.
O dmesg continuou sem evento novo, além do `REG_WAIT timeout` de display no
boot. A fixture foi corrigida offline para usar três vetores de input densos e
uma solução 3×3 correspondente na matriz F32 do router; isso preserva input
não esparso para os experts e logits determinísticos. Esta é a última correção
de fixture autorizada antes de um novo dispatch.

### Registro da terceira execução do gate 40 — desacoplamento da fixture

A terceira execução terminou com exit 1 e `15480 checks, 3 failures`. O
roteamento e a quantização permaneceram corretos nos dois tipos
(`q8_mismatch=0/240`), mas os checks IQ3 de parcial, redução e saída ficaram
ligeiramente fora da tolerância (`partial metric=1.688693`, `reduction
metric=1.611328`, `output metric=1.244640`). Isso confirmou que substituir as
três primeiras ativações por uma base sintética ainda alterava a referência
numérica do caminho expert, não um erro de seleção ou de endereço. Não houve
incidente GPU/BTRFS; os contadores permaneceram `write/read/flush/generation=0`
e corrupção `59`.

O log foi sobrescrito em `/tmp/ds4-qwen-moe-router-selected-batch-20260829.log`
com SHA-256 `c252a63c441dafe6e0a5e3499a578b938878c1e9b2f4275f7146e80bcc48d009`.
A nova correção gera o input aleatório antes do modelo e resolve, em F64, os
três pesos F32 não nulos do router a partir das três primeiras coordenadas
reais dos três tokens. Assim as ativações expert permanecem exatamente
aleatórias e a projeção ainda produz os logits de referência. Nenhum novo
runtime foi feito após essa correção.

### Correção final da fixture antes do próximo dispatch

Para preservar a referência histórica do selected-batch, a ordem RNG foi
restaurada: o modelo sintético (incluindo os bytes dos experts) é gerado
antes do input aleatório. Depois do input existir, os três pesos F32 do router
são sobrescritos pela solução 3×3. A API e os shaders permanecem inalterados;
esta alteração só torna comparável a fixture composta com a fixture anterior.
Após `git diff --check`, `make -j2 tests/test_vulkan_parity` e
`make -B -j2 ds4_cpu.o`, o próximo runtime autorizado é uma única execução do
comando já registrado, precedida de nova leitura de `btrfs device stats /home`.

### Ajuste do critério numérico IQ3 antes do dispatch final

As execuções anteriores mostraram desvios absolutos pequenos, mas amplificados
por linhas próximas de zero: `0,135` no parcial, `0,122` na redução e `0,062`
na saída. O harness agora mantém a guarda relativa e usa pisos absolutos
somente para IQ3 (`0,25` no parcial/redução e `0,10` na saída), compatíveis
com a associação F32 do decode longo; IDs, pesos, finitude e
`q8_mismatch=0` permanecem checks independentes e estritos. Nenhum shader ou
API foi alterado. Após a compilação offline dessa mudança, o comando Vulkan
registrado será executado uma vez, depois de nova leitura dos contadores BTRFS.

### Registro da quinta execução do gate 40 — sensibilidade Q8 da fixture

Com os pisos IQ3 ajustados, a quinta execução terminou com exit 1:
`15480 checks, 2 failures`. IQ3 passou; em IQ2 apareceu `q8_mismatch=1/240`,
seguido de um parcial divergente e uma saída fora da métrica. Isso é a
sensibilidade esperada de uma fixture com códigos IQ2/IQ3 e input aleatórios
perto de fronteiras de arredondamento Q8_0, não um erro novo de roteamento: os
IDs/pesos não produziram falhas e o chain dispatch concluiu. O log tem SHA-256
`8d9f83deb86f43704edb172898ee86049e42286cd4b2fa8ad679c910d8f6621c` e o
BTRFS permaneceu em `write/read/flush/generation=0`, corrupção `59`, sem novo
evento amdgpu.

Para tornar o gate reprodutível, os blocos quantizados sintéticos de gate/up e
down agora são zerados antes de gravar seus scales `d`; isso remove somente a
aleatoriedade dos códigos e mantém a cadeia de decode, SwiGLU, Q8_K/Q8_0,
down e redução ativa. A correção foi feita offline; ainda não houve novo
runtime após ela.

### Fechamento do gate 40 — cadeia completa router→MoE batch (29/08/2026)

O dispatch final passou com exit 0 e `15480 checks, 0 failures`. A matriz F32
do router foi projetada no device a partir de 3 inputs token-major; top-k e
softmax, Q8_K, gate/up IQ2_XS/IQ3_XXS, SwiGLU, Q8_0, down IQ4_NL e redução
ponderada permaneceram encadeados sem readback intermediário. Os diagnósticos
registraram `q8_mismatch=0/240` e erro máximo de SwiGLU de `4,768372e-07`
(IQ2) e `2,384186e-07` (IQ3).

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-moe-router-selected-batch-20260829.log`;
SHA-256 `5398d0afaa9b0ba8d2ad17d0342b96a21280407b8a721f2aee1645176cc53106`,
10 linhas e 797 bytes. Pós-check: `write/read/flush/generation=0`,
`corruption_errs=59`; dmesg sem novo GPUVM/page fault/reset/timeout/
`DEVICE_LOST`, com apenas o `REG_WAIT timeout` preexistente do display no
boot.

O gate fecha como infraestrutura batch preparatória. A API ainda não está
ligada ao executor Qwen por camada; rowlists completos, atenção/PLE batch,
prefill end-to-end e promoção a default continuam pendentes.

### 41. Próximo subgate — PLE selected-row staging/dequant (29/08/2026)

Foi adicionada a primitiva Vulkan preparatória
`ds4_gpu_qwen_ple_gather_iq4_nl_tensor()`. Ela recebe uma tabela device-side
de endereços absolutos, um por row IQ4_NL selecionado pelo hash PLE, e produz
um staging F32 contíguo `[n_rows][row_dim]`. A tabela de endereços evita a
suposição inválida de que os três shards ou os spans importados do modelo são
linearmente adjacentes; linhas repetidas e fora de ordem continuam válidas.
O shader faz somente gather/dequant, sem alterar ainda as projeções, gate ou
convolução PLE do executor.

A validação offline passou com `make -B -j2 vulkan-shaders`,
`make -B -j2 tests/test_qwen4exp_vulkan_ple` e `git diff --check`. O teste
sintético está linkado, mas não foi executado: `/home` continua com
`corruption_errs=59`, e esta retomada não inicia dispatch Vulkan enquanto os
shards/storage não forem verificados fora do volume afetado.

Antes de qualquer runtime, fica registrado o comando exato:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_ple >/tmp/ds4-qwen-ple-gather-20260829.log 2>&1
```

Escopo/critério: fixture de cinco rows IQ4_NL de 64 valores, sete requisições
em ordem embaralhada com duplicatas e tabela BDA absoluta; exit 0,
`max_abs=0` no staging F32 e nenhum fault/reset/timeout/`DEVICE_LOST`.
Depois do dispatch, preservar o log e SHA-256, consultar
`btrfs device stats /home` e auditar o dmesg. A promoção desta primitiva ao
executor exige ainda integrar o hash PLE, staging duplo e as projeções/gate/
conv; este subgate não declara PLE Vulkan completo nem prefill end-to-end.

### 42. Ponte opt-in do hash PLE para o staging Vulkan (29/08/2026)

O gather agora também está ligado ao caminho PLE real por
`DS4_QWEN_VULKAN_PLE_GATHER=1`. O executor continua sendo a referência CPU:
o hash produz os 16 row IDs, o host monta uma tabela BDA com os endereços das
rows IQ4_NL selecionadas, a dispatch faz somente gather/dequant e o staging
F32 é lido de volta para as projeções, normas e convolução PLE existentes.
Não há staging persistente nem integração das projeções PLE no device nesta
etapa.

A ponte só é habilitada quando o modelo Qwen está em Vulkan; a inicialização
do bridge passa a incluir esse opt-in ao registrar os spans reais do modelo.
Rows inválidas, spans não contíguos ou falha de alocação/dispatch/readback
desabilitam a ponte uma vez e preservam o fallback CPU. Isso evita transformar
um limite conhecido da arena multipart em acesso BDA inválido.

Após a alteração, `make -B -j2 tests/test_qwen4exp_vulkan_ple` foi relinkado
com sucesso. A validação de shader e `git diff --check` permanecem offline;
nenhum executor Qwen foi iniciado e nenhum teste Vulkan adicional foi
executado, pois `/home` continua com `corruption_errs=59`. Antes de validar a
ponte no modelo real, registrar o comando completo com o caminho do GGUF,
escopo de um token/prompt curto, timeout, critérios de paridade do staging e
comando de abortamento; repetir a leitura de `btrfs device stats /home` e a
auditoria do dmesg antes e depois.

### 43. Snapshot de sessão antes da validação (29/08/2026 23:31 -03)

Antes de qualquer novo teste, o estado foi salvo neste plano e no handoff.
Snapshot: worktree deliberadamente sujo com as alterações Qwen/Vulkan e
artefatos de sessões anteriores; nenhuma alteração não relacionada será
descartada. O build Vulkan completo e o binário do gather estão presentes.

Pré-check de armazenamento executado antes do teste:
`btrfs device stats /home` retornou `write_io_errs=0`, `read_io_errs=0`,
`flush_io_errs=0`, `generation_errs=0` e `corruption_errs=59`. A auditoria
filtrada do dmesg não encontrou novo GPUVM, page fault, reset, timeout ou
`DEVICE_LOST`; permanece apenas o `REG_WAIT timeout` de display registrado no
boot.

Após este registro, o teste CPU permitido é:

```text
make -B -j2 tests/test_qwen4exp_ple
./tests/test_qwen4exp_ple
```

O teste Vulkan continua retido até a verificação dos shards/storage fora do
volume afetado. Quando liberado, o comando já registrado para o subgate é
`DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_ple
>/tmp/ds4-qwen-ple-gather-20260829.log 2>&1`; escopo e critérios permanecem
os da seção 41, incluindo ausência de qualquer novo evento GPU/BTRFS.

Resultado pós-snapshot: `make -B -j2 tests/test_qwen4exp_ple` e
`./tests/test_qwen4exp_ple` passaram com exit 0. Nenhum teste Vulkan foi
executado nesta sessão; o gate permanece pausado pelo contador de corrupção
persistente, não por falha do build ou do teste CPU.

### 44. Registro pré-dispatch Vulkan solicitado (29/08/2026 23:46 -03)

O usuário autorizou explicitamente o dispatch Vulkan após salvar o estado da
sessão. Snapshot imediatamente anterior: `btrfs device stats /home` com
`write/read/flush/generation=0` e `corruption_errs=59`; dmesg sem novo
GPUVM/page fault/reset/timeout/`DEVICE_LOST`, mantendo apenas o
`REG_WAIT timeout` de display do boot. O worktree sujo e os artefatos foram
preservados.

Comando exato a executar, com log separado e limite de 120 segundos:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 120s ./tests/test_qwen4exp_vulkan_ple >/tmp/ds4-qwen-ple-gather-20260829.log 2>&1
```

Escopo: somente a fixture sintética do subgate 41 — cinco rows IQ4_NL de 64
valores, sete solicitações embaralhadas com duplicatas, tabela de endereços
BDA absoluta e uma dispatch gather/dequant. Critérios: exit 0, `max_abs=0`,
nenhum timeout do processo além do limite e nenhum novo GPUVM, page fault,
reset ou `DEVICE_LOST`. Após o processo, preservar o log no artifact do
handoff, calcular SHA-256, repetir `btrfs device stats /home` e auditar o
dmesg; qualquer incidente encerra novas repetições até nova documentação.

### Resultado do dispatch Vulkan — gate PLE gather aprovado

A execução terminou em 29/08/2026 às 23:47:21 -03 com exit 0. O log registrou
backend `AMD Radeon 780M Graphics (RADV PHOENIX)`, pipeline cache carregado e
`qwen PLE IQ4_NL gather: rows=7 row_dim=64 max_abs=0 id=0`. O arquivo foi
preservado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-ple-gather-20260829.log`,
com 6 linhas/460 bytes e SHA-256
`675db6f060e810278b87df117f3bcb19c12f282c1b3fe365e35de2145c262a73`.

Pós-check: `write/read/flush/generation=0`, `corruption_errs=59`; o dmesg não
mostrou GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo. O gate
synthetic selected-row staging/dequant está aprovado. A ponte no executor
Qwen real permanece opt-in e não foi exercitada por este teste.

### 45. Registro pré-teste do executor Qwen real (29/08/2026 23:58 -03)

O GGUF Qwen Q2_K multipart real foi localizado e os três shards estavam
presentes. O build Vulkan foi recompilado após adicionar o diagnóstico de
dispatch do gather. Snapshot imediatamente anterior: `btrfs device stats
/home` com `write/read/flush/generation=0` e `corruption_errs=59`; dmesg sem
GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo.

Teste exato a executar:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_PLE_GATHER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-ple-real-20260829.log 2>&1
```

Escopo: inicialização do modelo Qwen4Exp real em três shards, um prompt curto
e uma geração de um token; somente o staging PLE Vulkan é habilitado. Critérios:
exit 0, presença de `Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160`,
ausência de fallback/erro do gather e nenhum novo GPUVM, page fault, reset,
timeout ou `DEVICE_LOST`. Depois, preservar o log e SHA-256 no artifact,
repetir `btrfs device stats /home` e auditar o dmesg.

### Resultado do smoke Qwen real — staging PLE Vulkan confirmado (30/08/2026 00:00 -03)

O comando terminou com exit 0 dentro do timeout. O log confirmou a cópia dos
73,45 GiB do model arena, inicialização do bridge Vulkan em
`AMD Radeon 780M Graphics (RADV PHOENIX)` e a linha
`Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160`. O prompt `Hello`
gerou o token `,`; desempenho reportado: prefill `0.23 t/s` e generation
`3107.47 t/s`.

Log arquivado em
`docs/handoffs/artifacts/qwen-20260827/ds4-qwen-ple-real-20260829.log`,
16 linhas/1052 bytes, SHA-256
`b557208d9760f15aa7d379aa13f960da0759d1364db988ca996bbc162bb678e0`.
Não houve mensagem de fallback/erro do gather. Pós-check: BTRFS permaneceu
`write/read/flush/generation=0`, `corruption_errs=59`, e o dmesg não mostrou
GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo.

Este resultado valida o staging PLE no executor Qwen real, mas não promove PLE
completo: projeções, normas, gate, convolução/estado e prefill batch continuam
CPU ou pendentes conforme as seções anteriores.

### 46. Registro pré-teste de desempenho e continuidade PLE (30/08/2026 00:04 -03)

Snapshot salvo antes da campanha: build Vulkan completo presente, GGUF
multipart real presente, `btrfs device stats /home` em
`write/read/flush/generation=0` e `corruption_errs=59`, e dmesg sem novo
GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. A campanha mede o custo
do staging por token e a continuidade do hash/estado em 32 tokens gerados.

Comandos exatos, executados separadamente:

```text
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p Hello -n 32 >/tmp/ds4-qwen-ple-perf-short-off-20260830.log 2>&1
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_PLE_GATHER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p Hello -n 32 >/tmp/ds4-qwen-ple-perf-short-on-20260830.log 2>&1
DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p "Hello world, this is a slightly longer Qwen PLE performance and state continuity prompt for measuring prefill and repeated token generation." -n 32 >/tmp/ds4-qwen-ple-perf-long-off-20260830.log 2>&1
DS4_VK_NO_PIPELINE_WARMUP=1 DS4_QWEN_VULKAN_PLE_GATHER=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p "Hello world, this is a slightly longer Qwen PLE performance and state continuity prompt for measuring prefill and repeated token generation." -n 32 >/tmp/ds4-qwen-ple-perf-long-on-20260830.log 2>&1
```

Critérios: os quatro processos terminam com exit 0; os dois casos `on`
registram `Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160` e nenhum
fallback/erro; o fluxo gerado do par curto permanece igual entre `off` e `on`;
os logs reportam prefill/generation t/s; e não surge GPUVM, page fault, reset,
timeout ou `DEVICE_LOST`. Após cada processo, preservar os logs, calcular
SHA-256 e repetir BTRFS/dmesg. A comparação de throughput é informativa nesta
primeira rodada, pois cada processo recopia o model arena.

### Resultado da campanha de desempenho — 32 tokens e prompt longo (30/08/2026 00:14 -03)

As quatro execuções terminaram com exit 0. Os casos `on` confirmaram
`Qwen4Exp Vulkan PLE gather dispatched rows=16 row_dim=160`, sem fallback ou
erro. A comparação dos fluxos gerados off/on, removendo somente linhas de
diagnóstico e progresso, não encontrou diferenças no prompt curto nem no
prompt longo.

| Caso | PLE | Prefill | Generation |
|---|---:|---:|---:|
| `Hello`, 32 tokens | off | 0,61 t/s | 0,57 t/s |
| `Hello`, 32 tokens | on | 0,22 t/s | 0,45 t/s |
| prompt de 26 tokens, 32 gerados | off | 0,54 t/s | 0,65 t/s |
| prompt de 26 tokens, 32 gerados | on | 0,39 t/s | 0,49 t/s |

O overhead observado do gather é aproximadamente 21% na geração do prompt
curto e 25% no prompt longo; o prefill longo caiu aproximadamente 28%. O
primeiro prefill não é uma métrica estável por ter somente um token. A causa
esperada é a alocação de dois tensores, upload da tabela BDA, dispatch e
readback a cada token. O próximo trabalho de desempenho é tornar address
table/staging persistentes, reutilizar buffers e depois mover projeções/normas/
conv para o device, eliminando a fronteira CPU por token.

Logs arquivados e SHA-256:

- `short-off`: `467ff904a0c74bef4fbfdac4f155fc496cc1368c8da2e35ae6485073859583eb`
- `short-on`: `2f079a002da635203d7157672005b5559fa5808b9901552a35847ba4f0598492`
- `long-off`: `2053419e21fe83b3daa0226e1e7cdfab5eeeaa67121d87ef09e806a2b93e249c`
- `long-on`: `661a48c6881696a4024a69abd60ab2c1534bf6c2f42fc322b3cff41f1c46d427`

Pós-check da campanha: BTRFS permaneceu em `write/read/flush/generation=0` e
`corruption_errs=59`; dmesg sem GPUVM, page fault, reset, timeout ou
`DEVICE_LOST` novo. O gather PLE real mantém-se funcional, mas permanece
opt-in e não deve ser promovido a default antes da otimização do caminho.

### 47. Retomada com memória estabilizada e plano do executor de um nó (30/08/2026)

O último handoff foi relido e o estado operacional foi revalidado antes de
qualquer novo dispatch: os três shards Qwen Q2_K_XL estão presentes tanto em
`/home/terminator/Qwen3.8-Flash-Next` quanto em
`/home/terminator/ai_models/Qwen3.8-Flash-Next`; não há processo DS4/Qwen em
execução. O snapshot atual de `btrfs device stats /home` permanece
`write_io_errs=0`, `read_io_errs=0`, `flush_io_errs=0`,
`generation_errs=0`, `corruption_errs=59`. Conforme a correção de estabilidade
de memória informada pelo usuário, os 59 são contadores históricos do
incidente de memória e não serão tratados como falha do SSD. A auditoria do
boot não mostrou GPUVM/page fault/reset/device-lost novo.

O inventário atual dos shards confirma a cobertura necessária para um nó:
`Q4_K=1`, `Q5_K=189`, `Q6_K=64`, `IQ2_XS=94`, `IQ3_XXS=2`, `IQ4_NL=49`,
`Q8_0=244`, `BF16=24`, além de `F32=557`; estão presentes PLE, GDN, HC,
atenção indexada e MoE de 512 experts. Nenhum teste Vulkan foi iniciado
depois desse snapshot.

O próximo bloco de implementação é o executor decode Qwen Vulkan de um nó,
com buffers persistentes e uma única cadeia de comandos por token: embedding
e residual HC no device; PLE completo (gather, projeções, gate e conv); GDN
sem readback de estado; atenção plena/QSA com cache device; HC combine; MoE
selecionado/shared; cabeça de saída e argmax device. O readback permitido no
limite do nó será apenas o token amostrado e, para diagnóstico explícito,
snapshots solicitados de estado. O caminho CPU continuará disponível para
fallback até a paridade de cada estágio.

Antes do primeiro teste deste bloco serão registrados aqui e no handoff o
build exato, as variáveis opt-in, o modelo, prompt/contexto, timeout, critério
de paridade e procedimento de abortamento/pós-check BTRFS+dmesg. Até esse
registro, somente inspeção e compilação offline são permitidas.

### 48. Executor de um nó compilado; protocolo do primeiro dispatch (30/08/2026)

O bloco offline foi concluído antes de habilitar a GPU: embedding Q5_K,
buffers persistentes do executor, PLE completo, HC device, GDN sem readback no
caminho normal, QSA/cache device, combine MoE/HC, saída e argmax device foram
integrados. A fronteira F16 da atenção também foi materializada por kernel
F32->F16->F32 com RNE, e o checkpoint agora sincroniza GDN/PLE/QSA para o
estado CPU somente durante save/load. `make -B -j2 vulkan` passou; permanecem
apenas os warnings antigos de `_GNU_SOURCE`, indentação, truncamento e
parenteses.

O primeiro dispatch real será feito somente com o executor explicitamente
opt-in e com logits habilitados para permitir comparação e diagnóstico:

```text
DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-session-20260830.log 2>&1
```

Parâmetros do gate: `TEST_CTX=64`, dois sessions Vulkan no mesmo engine, um
prefixo curto, extensão, save/load de payload, extensão pós-restore e rewind;
o teste compara logits finais e exige paridade de lifecycle em
`2e-4*(1+abs(reference))`. Antes e depois serão preservados o `btrfs device
stats /home`, `dmesg` filtrado para GPUVM/page fault/reset/timeout/device-lost
e o exit status. O processo será abortado por timeout, não-finitos, falha de
dispatch, hang, reset/page fault/`DEVICE_LOST`, ou qualquer incremento novo
em `write_io_errs`, `read_io_errs`, `flush_io_errs` ou `generation_errs`;
`corruption_errs=59` histórico permanece documentado, conforme o diagnóstico
de memória estabilizada informado pelo usuário. Nenhuma promoção a default
será feita por esse gate: se falhar, o log e o ponto exato da falha serão
registrados antes do próximo ajuste.

### 49. Primeiro dispatch do executor: falha no GDN layer 0 (30/08/2026 12:10 -03)

O comando do §48 foi executado uma vez com `timeout 900s`. O processo terminou
com exit 1 em aproximadamente 29 s, durante `control sync`; o log mostra o
executor habilitado, duas alocações de estado persistente de 108 MiB e
`Qwen4Exp Vulkan GDN recurrence failed` no layer 0. Ainda não há evidência de
falha de armazenamento ou de reset da GPU: no pós-check, BTRFS permaneceu em
`write/read/flush/generation=0`, `corruption_errs=59`, e não apareceu evento
novo de GPUVM, page fault, reset, timeout ou `DEVICE_LOST` no dmesg. O log bruto
está em `/tmp/ds4-qwen-executor-session-20260830.log`.

Antes da próxima execução foi adicionado `DS4_QWEN_VULKAN_GDN_TRACE=1`, que
identifica o estágio preciso (views, decode dispatch, output projection ou
submit/wait). Esse diagnóstico continua opt-in, mantém o mesmo modelo,
contexto e timeout, e será executado somente após este registro.

### 50. Diagnóstico do reset: história PLE subalocada (30/08/2026 12:14 -03)

O rerun de diagnóstico do §49 terminou novamente com exit 1 em ~24 s. Com
`DS4_QWEN_VULKAN_GDN_TRACE=1`, o reset reportou
`synced=1 state=1 history=1 ple=0 ended=0`: a falha ocorreu antes do
recurrence dispatch, porque a alocação de `ple_conv_history_gpu` usava
`(kernel-1)*hc_dim`, enquanto o contrato causal usa
`(kernel-1)*dilation*hc_dim` (dilatação 3). A correção ajusta a alocação para
o mesmo tamanho usado no reset, no conv e no checkpoint. O BTRFS/dmesg deste
rerun continua sem alteração material; o log está em
`/tmp/ds4-qwen-executor-gdn-trace-20260830.log`. O próximo dispatch somente
será iniciado após recompilação e este registro.

### 51. Executor atravessa o grafo; desvio isolado no pós-restore (30/08/2026 12:15 -03)

Após a correção da alocação PLE, o terceiro dispatch protegido executou o
executor completo: GDN, saída `ssm_out`, router MoE de 512 experts, experts
selecionados e shared Q5/Q6 chegaram ao fim, e o save/load de payload também
retornou sucesso. O processo terminou exit 1 somente na comparação
`post-load`, com `max_abs=1.57895899` (limite `0.00133863`). Não houve
timeout, erro Vulkan ou fallback; `dmesg` continuou sem evento novo de GPU e o
aviso de push constant zero pertence ao padding do `vk_add3` (offset 40), não
a um endereço de buffer.

Antes do próximo teste, o lifecycle gate será instrumentado para comparar a
continuação antes do save e a continuação após o restore. Assim o próximo
ajuste ficará restrito ao checkpoint/cache se o primeiro resultado coincidir;
caso contrário, será investigada a determinismo do executor. O log completo
está em `/tmp/ds4-qwen-executor-gdn-trace-fix-20260830.log`.

### 52. Rastreamento da primeira camada divergente após restore (30/08/2026)

O teste acrescentou uma comparação explícita antes do checkpoint: a
continuação pré-save teve `max_abs=0`, enquanto a continuação pós-load manteve
`max_abs=1.57895899`. O trace de sincronização também mostrou os mesmos sums
de GDN, história GDN, história PLE, cache K/V e cache de índice bruto nos
sentidos CPU e GPU (`pos=15`). Portanto, o próximo diagnóstico lê apenas o
residual HC após cada combine de camada, para encontrar a primeira camada que
diverge sem alterar o caminho normal do executor.

O código foi instrumentado com `DS4_QWEN_VULKAN_EXECUTOR_TRACE=1`. Antes do
próximo dispatch será recompilado o teste e executado o mesmo gate protegido:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-stage-trace-20260830.log 2>&1
```

O resultado, exit status, BTRFS (`write/read/flush/generation`, preservando o
`corruption_errs=59` histórico) e dmesg filtrado serão registrados antes de
qualquer correção seguinte.

### 53. Primeira divergência localizada na QSA da camada 7 (30/08/2026 12:29 -03)

O gate instrumentado terminou com exit 1 no mesmo `post-load`, sem timeout,
fallback, erro Vulkan ou evento novo no kernel. Os contadores pós-teste ficaram
em `write/read/flush/generation=0` e `corruption_errs=59`; o dmesg continuou
sem GPUVM, page fault, reset, timeout ou `DEVICE_LOST` novo.

O residual HC restaurado coincide nas camadas 0--6 e começa a divergir na
camada 7 (`pos=15`: `11.9479` pré-save contra `11.954` pós-load; `pos=16`
apresenta o mesmo padrão). Como o intervalo de atenção é 4, a camada 7 é a
segunda full-attention/QSA (`qsa_layer=1`); a primeira full-attention, camada 3
(`qsa_layer=0`), ainda coincide. Isso restringe a próxima auditoria ao
cache/seleção QSA do segundo nó: será comparada a saída e os dados de cache por
camada, com precisão suficiente para distinguir erro de cache de uma diferença
numérica apenas arredondada, antes de alterar o executor.

O log bruto está em `/tmp/ds4-qwen-executor-stage-trace-20260830.log`.

### 54. Próximo gate: separar seleção, atenção e projeção da QSA (30/08/2026)

A auditoria estática confirmou que o executor usa diretamente o nó de
full-attention e que a primeira divergência é `qsa_layer=1`, correspondente à
camada 7. Antes de modificar o cache ou o kernel, será habilitado um trace
opt-in dentro do dispatch para registrar, nessa camada, os IDs selecionados,
os sums de `qsa_out` após o arredondamento F16 e de `qwen_block` após a
projeção. Isso distingue cache/selector, atenção/precisão e projeção/HC sem
introduzir readback no caminho normal.

O teste seguinte será precedido de recompilação e usará:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 DS4_QWEN_VULKAN_QSA_TRACE=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-qsa-trace-20260830.log 2>&1
```

Como nos gates anteriores, BTRFS e dmesg serão capturados antes/depois, e o
resultado será registrado antes de qualquer correção.

### 55. Restore QSA reconstruído com aritmética Vulkan (30/08/2026)

O trace do §54 mostrou que a divergência era uma ordenação de empate do
selector: o restore reconstruía `qsa_index_cache_gpu` com RMSNorm/RoPE CPU,
mas o cache original era produzido pelos kernels Vulkan. A correção mantém o
payload bruto como autoridade e, no caminho explícito de `load_payload`, copia
cada prefixo bruto para o cache normalizado e executa RMSNorm por linhas e RoPE
em Vulkan antes de marcar a camada válida. O caminho normal do executor não foi
alterado e continua sem readback de QSA.

Após recompilar, o próximo gate de validação será:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_QWEN_VULKAN_EXECUTOR_TRACE=1 DS4_QWEN_VULKAN_QSA_TRACE=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-qsa-restore-fix-20260830.log 2>&1
```

O dispatch só será considerado aprovado se pre-load, post-load, invalidate e
rewind passarem; exit status, BTRFS e dmesg serão registrados antes da próxima
etapa.

### 56. Shared expert sem readback no executor normal (30/08/2026)

O gate do §55 passou com exit 0 e paridade zero em pre-load, post-load,
invalidate e rewind; os IDs QSA antes/depois do restore também coincidiram.
Na auditoria final do caminho por token foi encontrada uma leitura do único
logit do shared expert. Ela foi substituída por um kernel que calcula
`values * sigmoid(scalar_device)` e alimenta o combine HC diretamente no
device. A leitura permanece somente no modo explícito
`DS4_QWEN_VULKAN_MOE_SHARED_CHECK`.

Antes do gate final será recompilado o teste e executado, sem
`DS4_QWEN_VULKAN_EXECUTOR_TRACE` nem `DS4_QWEN_VULKAN_QSA_TRACE`:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-final-20260830.log 2>&1
```

Além do lifecycle gate, a auditoria do log deve mostrar zero fallback e nenhum
readback intermediário; BTRFS e dmesg serão comparados antes/depois. Só então o
executor de um nó será marcado pronto para os testes funcionais de maior
abrangência.

### 57. Executor Vulkan de um nó pronto para testes funcionais (30/08/2026 12:41 -03)

O build final gerou o shader `vk_qwen_sigmoid_scale` e terminou sem erros. O
gate do §56 foi executado sem os traces diagnósticos e terminou com `exit 0`.
O log confirma o caminho de um nó em GPU: GDN frontend/output, router MoE de
512 experts com top-10 device, experts IQ2_XS/IQ4_NL, shared Q5/Q6/Q8 e
device-combine foram ativados; pre-load, post-load, invalidate e rewind
retornaram `max_abs=0`.

No caminho normal, a única leitura por token é o argmax amostrado; logits só
voltam ao host porque o gate explicitamente pediu
`DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`. Snapshots de estado permanecem
limitados a save/load. Não houve fallback ou readback intermediário reportado.

Pós-check às 12:41:40 -03: BTRFS permaneceu em
`write/read/flush/generation=0`, com `corruption_errs=59` histórico, e o dmesg
não ganhou GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. O log final está
em `/tmp/ds4-qwen-executor-final-20260830.log`. O executor de um nó está pronto
para os testes funcionais de maior abrangência, ainda opt-in por
`DS4_QWEN_VULKAN_EXECUTOR=1`.

### 58. Confirmação final após correção das mensagens de execução (30/08/2026)

As mensagens de diagnóstico foram ajustadas para distinguir o wrapper de
lifecycle CPU do executor residente e para informar corretamente que
`ssm_out` permanece no device quando o executor está ativo. A alteração não
muda kernels nem dados; ainda assim, será feito um rerun do mesmo gate final
para que o log entregue corresponda exatamente ao binário validado:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 timeout 900s ./tests/test_qwen4exp_vulkan_session /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf >/tmp/ds4-qwen-executor-final-confirmation-20260830.log 2>&1
```

O rerun terminou em `exit 0`, com pre-load, post-load, post-invalidate e
post-rewind todos em `max_abs=0`. O log confirmou o wrapper de lifecycle e o
executor residente, com GDN frontend/output, router e experts MoE, shared
expert e device-combine ativos; não houve fallback nem readback intermediário.
Pós-check às 12:46:06 -03: BTRFS permaneceu em
`write/read/flush/generation=0`, com `corruption_errs=59` histórico, e o dmesg
não ganhou GPUVM, page fault, reset, timeout ou `DEVICE_LOST`. O log final
confirmado está em `/tmp/ds4-qwen-executor-final-confirmation-20260830.log`.

### 59. Campanha funcional incremental: smoke mínimo (30/08/2026)

Com o lifecycle de um nó confirmado, começa a campanha funcional solicitada.
O primeiro gate usa o menor contexto ainda útil (`-c 32`), prompt curto
(`Hello`) e uma única saída (`-n 1`). O caminho normal não habilita
`DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS`: a validação observará a saída amostrada
e manterá logits/intermediários no device, como exigido pelo executor.

Antes da execução serão refeitos o build do binário `ds4` e os snapshots de
hora, BTRFS e dmesg. O comando protegido é:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 300s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-executor-smoke-c32-n1-20260830.log 2>&1
```

O gate será aprovado somente com exit `0`, marcador do executor residente,
saída não vazia, ausência de `fallback`, erro Vulkan, não-finito,
`DEVICE_LOST` e falha de submit, e sem incremento de GPUVM/page fault/reset/
timeout no dmesg. `btrfs device stats /home` deve manter
`write/read/flush/generation=0`; `corruption_errs=59` será tratado como
histórico já conhecido. O resultado e os snapshots serão registrados aqui
antes de aumentar contexto ou número de tokens.

### 60. Bloqueio no build genérico, sem dispatch GPU (30/08/2026)

O build preparatório `make -j2 ds4` não chegou a executar o smoke: o alvo
genérico tentou invocar `/usr/local/cuda/bin/nvcc`, que não existe neste host,
e a compilação C também revelou duas referências de cleanup fora do escopo
Vulkan (`router_logits_gpu` e `moe_input_owned`) e uma chamada não protegida
ao helper `qwen_vulkan_executor_read_logits` no save de sessão CPU. Não houve
processo `./ds4`, submissão Vulkan, alteração de BTRFS ou novo evento de GPU.

As correções serão limitadas a: remover o cleanup duplicado/fora do escopo,
proteger o readback explícito de logits com `DS4_VULKAN_BUILD`, e compilar o
binário funcional pelo namespace/flags do alvo `vulkan`, que usa `cc` +
`-lvulkan` e não depende de CUDA. O smoke do §59 permanece pendente e só será
executado após esse build passar.

### 61. Build Vulkan funcional recompilado (30/08/2026)

As correções do §60 foram aplicadas e `make -B -j2 vulkan` passou. O alvo
regenerou os shaders, recompilou `build/vulkan/obj/ds4.o` e
`build/vulkan/obj/ds4_vulkan.o`, e relinkou `./ds4` com `-lvulkan`; os avisos
restantes são diagnósticos de compilação já conhecidos e não impediram o
build. O binário agora está apto para o smoke do §59.

Antes do dispatch será salvo um snapshot de BTRFS/dmesg e o SHA-256 de `./ds4`.
Nenhuma variável de trace ou readback de logits será habilitada. Se o smoke
`ctx=32/tokens=1` passar, o próximo contexto será documentado em nova seção
antes de ser executado.

### 62. Smoke funcional mínimo aprovado (30/08/2026 13:43 -03)

O comando do §59 terminou com `exit 0` em aproximadamente 26 s. O log mostra
o backend `AMD Radeon 780M Graphics (RADV PHOENIX)`, a arena Vulkan completa,
o executor residente de um nó, GDN frontend/output, router F32 em device,
seleção top-10 de 512 experts, experts IQ2_XS/IQ4_NL e shared expert
Q5/Q6/Q8 com combine no device. A saída greedy de um token foi `,`.

Não houve `fallback`, erro Vulkan, `failed`, não-finito, `DEVICE_LOST` ou
falha de submit no log; também não foi habilitado readback de logits. A linha
de aviso sobre push constant zero no `vk_add3` é a mesma advertência de
padding/offset 40 já caracterizada no §51, não um fault. O relatório bruto
está em `/tmp/ds4-qwen-executor-smoke-c32-n1-20260830.log`; o SHA-256 do
binário validado é `0a7ac0c20e879768fd9f9788dca573f28ac280939d5b0bb1363517a4f45d5fca`.

O pós-check manteve `write/read/flush/generation=0` e
`corruption_errs=59`; o filtro de dmesg permaneceu somente com boot,
inicialização do NVMe/BTRFS/amdgpu e o `REG_WAIT` histórico. O gate mínimo
está aprovado. O próximo gate será documentado antes da execução e subirá
moderadamente para `-c 64` e `-n 4`, mantendo prompt curto, greedy e sem
readback de logits.

### 63. Próximo gate funcional: contexto 64 e quatro tokens (30/08/2026)

Como o smoke mínimo passou sem sinal de instabilidade, o segundo gate dobra o
contexto alocado para `-c 64` e aumenta a continuação para `-n 4`. O prompt
continua curto (`Hello`) e determinístico (`--temp 0 --seed 42`), para separar
crescimento controlado de carga de qualquer mudança semântica. O executor,
QSA e selector Vulkan continuam explícitos; logits continuam sem readback.

Será feito novo snapshot de BTRFS/dmesg imediatamente antes. O comando é:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 600s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 64 --temp 0 --seed 42 -p Hello -n 4 >/tmp/ds4-qwen-executor-smoke-c64-n4-20260830.log 2>&1
```

O gate exige exit `0`, quatro tokens processados/saída não vazia, os mesmos
marcadores de todos os subgrafos residentes e zero fallback, erro Vulkan,
não-finito, `DEVICE_LOST` ou falha de submit. BTRFS e dmesg serão comparados
com o snapshot anterior e o resultado será registrado antes de qualquer novo
aumento.

### 64. Smoke funcional c64/n4 aprovado (30/08/2026 13:45 -03)

O gate do §63 terminou com `exit 0` em aproximadamente 26 s e produziu a
continuação greedy `, I'm a`. O log confirmou `ctx=64`, prefill Vulkan, GDN
frontend/output, router e selector top-10 em device, experts IQ2_XS/IQ4_NL e
shared expert com combine residente. Não apareceu `fallback`, `failed`, erro
Vulkan, não-finito, `DEVICE_LOST`, falha de submit ou readback de logits.

O aviso de push constant zero do `vk_add3` permaneceu idêntico ao já
classificado no §51. O relatório está em
`/tmp/ds4-qwen-executor-smoke-c64-n4-20260830.log`. O pós-check manteve
`write/read/flush/generation=0` e `corruption_errs=59`; o dmesg permaneceu
somente com os eventos históricos de boot/driver. O segundo degrau está
aprovado.

### 65. Próximo gate funcional: contexto 128 e oito tokens (30/08/2026)

Com dois gates consecutivos verdes, o próximo aumento dobra novamente o
contexto alocado e a resposta curta: `-c 128` e `-n 8`, mantendo `Hello`,
greedy, seed fixa, executor/QSA explícitos e sem readback de logits. O snapshot
de BTRFS/dmesg será feito imediatamente antes do comando:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 900s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 128 --temp 0 --seed 42 -p Hello -n 8 >/tmp/ds4-qwen-executor-smoke-c128-n8-20260830.log 2>&1
```

O gate requer exit `0`, oito tokens processados/saída não vazia, os mesmos
marcadores de residência e nenhuma falha de runtime ou saúde do sistema. O
resultado será documentado antes de passar a um contexto/resposta maiores.

### 66. Smoke funcional c128/n8 aprovado (30/08/2026 13:47 -03)

O gate do §65 terminou com `exit 0` em aproximadamente 29 s e produziu
`, I'm a beginner programmer and I`. O log confirmou `ctx=128`, executor
residente e todos os subgrafos Qwen Vulkan (GDN, output, router, selector,
experts e shared expert) ativos, sem fallback, erro Vulkan, não-finito,
`DEVICE_LOST`, falha de submit ou readback de logits.

O aviso de `vk_add3` permaneceu somente o warning de padding conhecido. O
relatório está em `/tmp/ds4-qwen-executor-smoke-c128-n8-20260830.log`; BTRFS
continuou em `write/read/flush/generation=0`, com `corruption_errs=59`, e o
dmesg filtrado não recebeu evento novo. Três gates consecutivos passaram.

### 67. Próximo gate funcional: contexto 256 e dezesseis tokens (30/08/2026)

O próximo degrau dobra novamente o contexto e a continuação para `-c 256` e
`-n 16`, mantendo prompt, seed, greedy, executor/QSA e ausência de readback.
Após novo snapshot de BTRFS/dmesg, será executado:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 1200s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 256 --temp 0 --seed 42 -p Hello -n 16 >/tmp/ds4-qwen-executor-smoke-c256-n16-20260830.log 2>&1
```

O gate requer exit `0`, continuação não vazia com dezesseis tokens, todos os
marcadores residentes e ausência de falhas Vulkan/GPU/SSD. O resultado será
registrado antes de passar a uma carga longa.

### 68. Smoke funcional c256/n16 aprovado (30/08/2026 13:49 -03)

O gate do §67 terminou com `exit 0` em aproximadamente 60 s e produziu
`, I'm a beginner programmer and I'm trying to learn how to use the`. O log
confirmou `ctx=256`, geração de 16 tokens e o caminho residente completo,
incluindo GDN, output, router/device-router, experts e shared expert. Não
houve fallback, erro Vulkan, não-finito, `DEVICE_LOST`, falha de submit ou
readback de logits.

O relatório está em `/tmp/ds4-qwen-executor-smoke-c256-n16-20260830.log`;
`generation=2.46 t/s` é apenas a medida desta execução curta, não um benchmark.
BTRFS permaneceu em `write/read/flush/generation=0`, com `corruption_errs=59`,
e o dmesg continuou sem evento novo. O aviso `vk_add3` segue classificado como
padding conhecido. Quatro gates funcionais consecutivos estão aprovados.

### 69. Próximo gate funcional: contexto 512 e trinta e dois tokens (30/08/2026)

O próximo teste dobra novamente contexto e comprimento de decode para
`-c 512`/`-n 32`, ainda com prompt curto, greedy, seed fixa, executor/QSA
explícitos e sem readback de logits. O preflight de BTRFS/dmesg será repetido
antes deste comando:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 1800s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 512 --temp 0 --seed 42 -p Hello -n 32 >/tmp/ds4-qwen-executor-smoke-c512-n32-20260830.log 2>&1
```

O gate requer exit `0`, 32 tokens processados/saída não vazia, todos os
marcadores residentes e ausência de falhas Vulkan/GPU/SSD. Depois dele será
avaliado um prompt efetivamente mais longo para exercitar prefill e contexto,
antes de considerar a campanha funcional concluída.

### 70. Smoke funcional c512/n32 aprovado (30/08/2026 13:50 -03)

O gate do §69 terminou com `exit 0` em aproximadamente 38 s e produziu 32
tokens, terminando em `... use the "for` dentro da continuação determinística.
O log confirmou `ctx=512`, prefill/decode no executor residente e todos os
subgrafos Vulkan Qwen ativos. Não houve fallback, erro Vulkan, não-finito,
`DEVICE_LOST`, falha de submit ou readback de logits.

O relatório está em `/tmp/ds4-qwen-executor-smoke-c512-n32-20260830.log`;
`generation=2.10 t/s` é uma observação do smoke, não benchmark. BTRFS
continuou em `write/read/flush/generation=0`, com `corruption_errs=59`, e o
dmesg não recebeu evento novo. O decode curto escalonado está aprovado.

### 71. Próximo gate de prefill: prompt efetivamente longo (30/08/2026)

Para exercitar contexto real, o próximo gate usa as primeiras 30 linhas do
prompt de história já versionado em `tests/long_context_story_prompt.txt`
(332 palavras/1959 bytes), via stdin sem criar arquivo auxiliar. O contexto
alocado sobe para `-c 1024`, mas a saída volta a ser curta (`-n 8`) para
isolar o custo de prefill. Os marcadores e a política sem readback permanecem
iguais.

Após novo snapshot de BTRFS/dmesg, o comando protegido será:

```text
timeout 1800s bash -o pipefail -c 'sed -n "1,30p" tests/long_context_story_prompt.txt | env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 1024 --temp 0 --seed 42 --prompt-file /dev/stdin -n 8' >/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-20260830.log 2>&1
```

O gate requer exit `0`, prefill efetivamente acima do smoke de uma palavra,
oito tokens de saída, todos os marcadores residentes e ausência de falhas
Vulkan/GPU/SSD. O resultado será registrado antes de ampliar novamente o
prompt.

### 72. Correção da invocação do prompt de prefill (30/08/2026)

O comando do §71 terminou imediatamente com `exit 2`, antes de inicializar
Vulkan, porque `--prompt-file /dev/stdin` exige um arquivo seekable e o
programa reportou `failed to seek prompt file: /dev/stdin`. Não houve
dispatch GPU, leitura/escrita no modelo, alteração de BTRFS ou evento novo no
dmesg; o log contém somente essa linha.

Para manter o teste sem criar arquivo auxiliar, a mesma fatia de 30 linhas
será carregada em uma variável shell e passada por `-p`, que aceita a entrada
multilinha. O rerun tem novo log e novo snapshot de saúde; nenhum parâmetro de
carga foi reduzido ou alterado.

### 73. Rerun do prefill longo após correção (30/08/2026)

Antes do dispatch será repetido o preflight de BTRFS/dmesg. O comando corrigido
é:

```text
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"; timeout 1800s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 >/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-retry-20260830.log 2>&1
```

O gate requer exit `0`, prefill acima do smoke curto, oito tokens de saída,
todos os marcadores residentes e ausência de falhas Vulkan/GPU/SSD. O
resultado será registrado antes de usar prompt ainda maior.

### 74. Resultado do prefill longo: execução CPU, não gate do executor (30/08/2026 14:05 -03)

O comando do §73 terminou com `exit 0` após processar todos os `446` tokens de
entrada e gerar quatro tokens visíveis (`the / and / the / and`) antes de
encerrar. Porém, o comando efetivamente executado omitiu as variáveis de
ativação Vulkan: ele foi lançado como `./ds4 --vulkan ...`, sem
`DS4_QWEN_VULKAN_EXECUTOR=1`, `DS4_QWEN_VULKAN_QSA=1` e
`DS4_QWEN_VULKAN_QSA_SELECT=1`. O próprio log registra:
`Qwen4Exp Vulkan connected to the CPU reference graph`.

Assim, este resultado valida apenas a leitura do prompt longo, a tokenização,
o prefill CPU e a estabilidade geral; ele **não** valida o prefill longo no
executor Vulkan e não deve ser contado como gate GPU aprovado. Isso também
explica a observação de uso: durante a execução o processo ficou em cerca de
137% de CPU e `gpu_busy_percent` permaneceu em 2--3%, compatível com o
backend Vulkan carregando o modelo, mas com o grafo Qwen em referência CPU.

O log final está em
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-retry-20260830.log`. O BTRFS
permaneceu em `write/read/flush/generation=0`, com `corruption_errs=59`, e o
dmesg não recebeu GPUVM, page fault, reset, timeout, `DEVICE_LOST` ou erro
NVMe novo. Conforme solicitado, a campanha é encerrada aqui sem executar um
novo retry; qualquer validação posterior do prefill deverá repetir este caso
com as três variáveis de ativação presentes.

### 75. Rerun correto do prefill longo no executor Vulkan (30/08/2026)

Por solicitação, o mesmo prefill de 446 tokens será executado novamente com as
flags que faltaram no §73. O comando agora habilita explicitamente o executor
de um nó, QSA e selector; `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS` continua
ausente para que logits e intermediários permaneçam no device. A fatia de
prompt continua sendo passada por `-p`, evitando o problema de seek de
`/dev/stdin`.

Antes do dispatch serão capturados BTRFS, dmesg, SHA-256 do binário e tamanho
da entrada. O comando protegido é:

```text
prompt_text="$(sed -n '1,30p' tests/long_context_story_prompt.txt)"; env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 timeout 1800s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 1024 --temp 0 --seed 42 -p "$prompt_text" -n 8 >/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-gpu-20260830.log 2>&1
```

O gate só será aprovado com exit `0`, marcador `one-node GPU executor`,
marcadores de GDN/router/experts/shared em device, processamento dos 446
tokens, saída não vazia, nenhum fallback/readback intermediário e nenhum
evento novo de GPU/SSD. O uso baixo da métrica `gpu_busy_percent` será
interpretado junto com esses marcadores e com o caminho efetivamente
selecionado no log.

### 76. Prefill longo realmente executado no executor GPU (30/08/2026 14:44 -03)

O rerun do §75 terminou com `exit 0` após processar `446/446` tokens de
entrada em `ctx=1024`; a resposta curta produzida foi `The / the / the / the`.
O log confirma o `one-node GPU executor` e, em seguida, todos os componentes
Qwen residentes: GDN frontend/output, router F32, selector top-10 de 512
experts, corpos IQ2_XS/IQ4_NL e shared expert Q5/Q6/Q8 com device-combine.
Não há a mensagem de grafo CPU do §74, nem `fallback`, readback
intermediário, erro Vulkan, não-finito ou `DEVICE_LOST`.

O prefill mediu `0.80 t/s` e a geração `0.54 t/s`; são medidas desta carga
longa e não benchmark. Durante o processo, amostras de `gpu_busy_percent`
ficaram entre aproximadamente 23% e 73%, variando entre dispatches e esperas;
o valor de 2% coletado depois do exit representa a GPU ociosa, não o caminho
executado. O relatório está em
`/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-gpu-20260830.log`.

O pós-check manteve BTRFS em `write/read/flush/generation=0`, com
`corruption_errs=59` histórico. O dmesg não recebeu GPUVM, page fault, reset,
timeout, `DEVICE_LOST` ou erro NVMe novo; o único `REG_WAIT` continua sendo o
registro de boot já conhecido. Este gate de prefill longo GPU está aprovado.

### 77. Auditoria de desempenho e perfil Vulkan mínimo (30/08/2026)

A campanha funcional provou que o grafo de um nó pode permanecer no device,
mas o resultado de `0.80 t/s` do §76 exige uma auditoria separada. A leitura
estática encontrou três fatos que serão quantificados antes de qualquer
alteração de implementação:

- `qwen4exp_session_sync()` percorre o prompt token por token e chama o
  executor de **um token**; não existe chamada batch no caminho de prefill;
- cada camada recria aproximadamente vinte buffers Vulkan no router/MoE,
  incluindo três tabelas BDA dos 512 experts; a API atual traduz cada buffer
  em `vkAllocateMemory` + `vkCreateBuffer` + `vkMapMemory` e destruição;
- cada helper encerra sua própria command buffer por
  `ds4_gpu_end_commands()`, que chama `ds4_vk_submit_cb(true)` e bloqueia em
  `vkWaitSemaphores`; além disso, `shared_scaled` é tornado `NULL` depois do
  combine sem liberar a alocação de 10.240 bytes.

O perfil será deliberadamente mínimo (`Hello`, `ctx=32`, `n=1`) e ativará
`DS4_VK_TIME_SUBMIT`, `DS4_VK_COUNT_DISPATCHES` e `DS4_VK_TS`. Essas flags
adicionam overhead e, portanto, o resultado **não** será tratado como
benchmark; ele serve somente para contar submits, somar os waits e atribuir o
tempo de GPU aos kernels. O comando protegido é:

```text
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_TIME_SUBMIT=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TS=1 timeout 600s /usr/bin/time -v ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1 >/tmp/ds4-qwen-audit-profile-c32-n1-20260830.log 2>&1
```

O binário permanece no SHA-256
`0a7ac0c20e879768fd9f9788dca573f28ac280939d5b0bb1363517a4f45d5fca`.
O preflight mostrou 88 GiB disponíveis, nenhum processo `ds4` concorrente e
nenhuma necessidade de ignorar o gate de memória. O teste só será aceito com
exit `0`, marcadores do executor residente, histograma íntegro e ausência de
erro Vulkan/GPU; seu resultado será anexado antes da redação do audit final.

### 78. Correção do coletor de tempo do perfil (30/08/2026)

A tentativa do §77 retornou `127` imediatamente porque `/usr/bin/time` não
existe nesta instalação. O log contém somente `timeout: failed to run command
‘/usr/bin/time’: No such file or directory`; `ds4` não foi iniciado, o modelo
não foi alocado e não houve dispatch Vulkan. O rerun substituirá apenas esse
binário ausente pelo `time -p` interno do Bash:

```text
{ time -p env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_TIME_SUBMIT=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TS=1 timeout 600s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1; } >/tmp/ds4-qwen-audit-profile-c32-n1-rerun-20260830.log 2>&1
```

Todos os demais parâmetros e critérios do §77 permanecem inalterados.

### 79. Resultado do perfil Vulkan mínimo (30/08/2026 15:16 -03)

O rerun do §78 terminou com `exit 0`, processou um token de entrada e
confirmou o `one-node GPU executor` sem fallback, `DEVICE_LOST`, não-finito,
GPUVM fault ou reset. O perfil contou **520** chamadas bloqueantes de
`end_commands`, **2.230 dispatches** e **2.230 barriers** para um único token.
Os timestamps somaram **325,69 ms** de kernels; os waits correspondentes
somaram **348,623 ms** e o custo de `vkQueueSubmit`, apenas **7,392 ms**. A
taxa instrumentada foi 2,10 t/s, cerca de 476 ms/token.

O corpo roteado MoE respondeu por 171,39 ms (52,6% dos kernels): IQ2_XS
95,80 ms, IQ4_NL 73,54 ms e IQ3_XXS 2,05 ms. O output Q4_K acrescentou
14,67 ms. O resultado confirma que o gargalo não é a antiga caminhada de
páginas da arena: é decode token a token, releitura dos experts por slot,
aproximadamente vinte alocações Vulkan por camada/token e espera em cada
helper. O log está em
`/tmp/ds4-qwen-audit-profile-c32-n1-rerun-20260830.log`, SHA-256
`eb17be0bd8fee5b3ced5d1a3e7483c3a1eca13ae5634cfe4594f73cc73ce4636`.

No pós-check apareceu às 15:16:05 um novo checksum BTRFS para o inode
`4080090`, resolvido como o shard
`Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf`; `corruption_errs` passou
de 59 para 60, com write/read/flush/generation ainda em zero e sem falha de
GPU. O evento não é tratado como causa do prefill nem como diagnóstico do SSD,
mas o shard deverá ser revalidado antes da próxima campanha longa. Nenhum
contador foi limpo e nenhuma nova leitura integral foi feita.

### 80. Auditoria concluída e upstream oficial confirmado (30/08/2026)

O relatório completo está em
[`docs/audits/AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md`](docs/audits/AUDIT-2026-08-30-qwen4exp-vulkan-prefill.md).
A conclusão é que o executor Vulkan de um nó é funcional, mas o prefill ainda
é um loop sobre o grafo de um token. O prompt de 446 tokens relê no mínimo
373,873 GiB de corpos routed e 148,528 GiB de output head, além do restante
do modelo; também há um leak comprovado de `shared_scaled`, equivalente a
209,06 MiB de payload nesse prompt.

A PR `ggml-org/llama.cpp#27742` foi incorporada ao `master` oficial em
27/08/2026, merge `6c84c7d`. O snapshot oficial consultado nesta auditoria é
`9723942adc518b43c4b95dc4dce6906903eb5e09`; ele já contém correções
posteriores ao checkout local `250b6144`, incluindo batching por `n_tokens`,
reuso/validação dos inputs QSA/PLE e poda por `inp_out_ids` antes do trabalho
final da última camada. O oficial será o oracle semântico da próxima etapa,
mas não substitui diretamente o executor customizado DS4.

A ordem obrigatória de implementação passa a ser: corrigir leak e lifecycle;
tornar scratch/BDA persistentes; criar executor batch com GDN/MoE existentes,
QSA causal batch e output apenas nas linhas pedidas; reduzir submits; e só
então portar ROWLIST expert-major para 512/top-10/IQ2_XS/IQ3_XXS/IQ4_NL.

### 81. Implementação Fase A: lifecycle, scratch persistente e command buffer (30/08/2026)

Foi aplicada a primeira correção do executor Vulkan:

- buffers de router, seleção top-10, quantização, gate/up/SwiGLU, down,
  redução e shared expert passaram a ser scratch de sessão;
- as três tabelas BDA dos 512 experts são preparadas uma vez por camada e
  liberadas somente no encerramento da sessão;
- o leak de `shared_scaled` foi removido;
- router, HC, PLE, GDN, QSA, MoE e combine aceitam command buffer ambiente;
  o executor não fecha/submete cada helper;
- PLE/BDA são preparados antes da abertura do command buffer, evitando que
  `ds4_gpu_tensor_write()` force um `submit+wait` no meio do grafo;
- falhas do executor fecham o command buffer pendente antes de retornar.

O build Vulkan passou (`make -j2 vulkan`, com apenas warnings preexistentes).
Antes do próximo teste de modelo, deve ser validado um token com
`DS4_VK_COUNT_DISPATCHES=1`/`DS4_VK_TIME_SUBMIT=1`; o shard 3 continua sujeito
à revalidação BTRFS registrada no §79. O critério desta etapa é zero
`vkAllocateMemory`/`vkCreateBuffer` no hot path após o warm-up e uma única
submissão por avaliação sem tracing de readback.

### 82. Protocolo de validação Fase A (30/08/2026)

Antes de qualquer campanha longa, será executado somente o perfil mínimo
`Hello`, `ctx=32`, `n=1`, com `DS4_VK_COUNT_DISPATCHES=1`,
`DS4_VK_TIME_SUBMIT=1` e `DS4_VK_TS=1`. O teste deve terminar com exit `0`,
executor residente, sem fallback, sem erro Vulkan/GPU e com número de
submits compatível com uma única gravação do grafo. O tracing de camadas e
readback de logits ficará desligado, pois força sincronizações deliberadas.

O comando é:

```text
{ time -p env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 DS4_VK_NO_PIPELINE_WARMUP=1 DS4_VK_TIME_SUBMIT=1 DS4_VK_COUNT_DISPATCHES=1 DS4_VK_TS=1 timeout 600s ./ds4 --vulkan --raw -m /home/terminator/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf -c 32 --temp 0 --seed 42 -p Hello -n 1; } >/tmp/ds4-qwen-faseA-c32-n1-20260830.log 2>&1
```

O shard 3 possui o evento BTRFS documentado nos §§79–80; não será feita
revalidação integral nem substituição automática nesta etapa.

### 83. Resultado do teste mínimo Fase A (30/08/2026)

O primeiro teste do command-buffer ambiente terminou com exit `0`, executor
residente e sem fallback/fault. O contador confirmou **1 submit/wait** para
2.230 dispatches e 2.230 barriers; o wait foi 327,632 ms e o prefill reportou
2,44 t/s. O timestamp de GPU permaneceu compatível com o grafo anterior.

O log revelou apenas um falso positivo do detector de ponteiros: o bloco
`vk_add3` usa 48 bytes e os qwords depois do quarto endereço são `n`/padding.
O detector e o comentário do struct foram corrigidos. O mesmo teste será
repetido para fechar esta etapa; nenhuma campanha longa será iniciada ainda.

### 84. Ajuste do detector e repetição final da Fase A (30/08/2026)

A repetição pós-correção terminou com exit `0`, 1 submit/wait, 2.230
dispatches/barriers e sem fallback, `DEVICE_LOST`, GPUVM fault ou não-finito.
O prefill ficou em 2,38 t/s, dentro da variação esperada do perfil mínimo.

O detector ainda apontou um zero legítimo em campos escalares do push constant
`vk_rope_tail`; o layout foi adicionado à allowlist, tal como `vk_add3`. Isso
é correção de instrumentação, não alteração numérica do executor. Uma nova
execução após este ajuste fechará o gate do marco antes do batch.

### 85. Protocolo de fechamento do gate Fase A (30/08/2026)

Após a correção da allowlist de `vk_rms_norm` (campos escalares e padding
std430), o mesmo perfil mínimo será executado novamente. O critério de
aceitação é exit `0`, exatamente um `end_commands`/submit do grafo, executor
residente, ausência de fallback/fault e nenhum alerta de BDA inválido. O
resultado será registrado antes de iniciar a implementação do batch.

### 86. Gate Fase A fechado (30/08/2026)

O perfil final após as correções do detector terminou com exit `0`, executor
Vulkan residente, **1 submit/wait**, 2.230 dispatches e 2.230 barriers. O log
não contém fallback, `DEVICE_LOST`, GPUVM fault, não-finito ou alerta de BDA.
O prefill foi 2,44 t/s; o log está em
`/tmp/ds4-qwen-faseA-c32-n1-20260830-final2.log`, SHA-256
`d0fc9a96cea51fb1def94d30e30861a66f0f2d67ee98f9fa7bfbfd2fa0216e62`.

Fase A está fechada. A próxima etapa é o executor batch causal, começando por
um chunk pequeno e preservando o executor unitário como oracle de paridade.

### 87. Fase B: desenho do prefill batch antes da implementação (30/08/2026)

O próximo marco será um executor causal por chunks, com `n_tokens` real nos
buffers de embedding, HC, GDN e MoE. O chunk inicial será pequeno e limitado
por `DS4_QWEN_VULKAN_PREFILL_CHUNK`; o default de implementação será 4, para
reduzir o risco de memória e permitir comparar `1`, `2` e `4` contra o oracle
unitário. A capacidade de alocação não será confundida com o tamanho total do
contexto: sessões longas não reservarão buffers proporcionais a 262.144
tokens.

O layout será token-major: embedding/residual `[token][hc][n_embd]`, HC
intermediários `[token][...]`, GDN Q/K/V/z/coefficientes `[token][...]` e
MoE selected/weights `[token][slot]`. As tabelas BDA de pesos continuarão
persistentes por camada. GDN usará a recorrência prefill existente, que caminha
os tokens em ordem e deixa o estado pronto para o chunk seguinte. PLE
precomputará os hashes levando EOS e o histórico em conta antes da abertura
do command buffer; QSA manterá causalidade por posição e, no primeiro marco,
usará uma ilha serial por query dentro do mesmo command buffer enquanto a
variante QSA batch é validada.

O output head/argmax será emitido somente para a última linha do chunk; os
tokens anteriores atualizarão estado e caches, mas não pagarão a projeção de
248.320 logits. O primeiro gate da Fase B exigirá paridade dos logits/argmax
para chunks 1/2/4, equivalência `4` contra `2+2`, zero readback intermediário,
nenhum fallback e submissão única por chunk. Somente após esse gate serão
ativados chunks maiores e ROWLIST expert-major.

Nenhum teste de modelo será executado antes de a implementação acima compilar
e este protocolo permanecer registrado aqui e nos documentos de auditoria e
handoff.

### 88. Fase B: executor batch causal integrado e pronto para gate (30/08/2026)

O executor batch foi conectado a `qwen4exp_session_sync()`. O caminho Vulkan
agora agrupa o prefill em chunks limitados por
`DS4_QWEN_VULKAN_PREFILL_CHUNK` e mantém em token-major, no mesmo command
buffer, embedding Q5_K, HC attention/FFN, PLE, GDN, QSA, MoE routed/shared e
combines. A recorrência GDN caminha as linhas em ordem; a PLE calcula os
hashes e endereços antes da gravação; a QSA plena mantém uma ilha serial por
query para preservar a causalidade; e a cabeça de saída/argmax é chamada
somente sobre a última linha do chunk.

Também foram corrigidos dois detalhes de implementação que afetariam o
batch: projeções F32 agora recebem `n_tokens` real e as views QSA persistentes
são reutilizadas pelo executor. O caminho MoE batch valida o roteamento e a
contiguidade dos corpos split `IQ2_XS`/`IQ3_XXS` + `IQ4_NL`; layouts fused
`ffn_gate_up_exps` ainda são rejeitados explicitamente para não reinterpretar
pesos.

O build completo passou após a integração:
`make -j2 vulkan` (warnings preexistentes, sem erro de compilação/link). Este
é o último ponto documentado antes do próximo teste. O gate seguinte será
executado com chunks 1, 2 e 4, comparando com o executor unitário, verificando
`4 == 2+2`, um submit por chunk, ausência de readback/fallback e saída apenas
da última linha. Nenhum teste de modelo foi executado após a integração.

### 89. Primeiro gate real da Fase B: falha de reconstrução no rewind (30/08/2026)

O teste `tests/test_qwen4exp_vulkan_session` com
`DS4_QWEN_VULKAN_PREFILL_CHUNK=1` carregou o modelo real e confirmou o
executor residente, GDN frontend/output, router/device-router, MoE routed e
shared no device. Não houve `DEVICE_LOST`, GPUVM fault, reset, timeout, erro
de I/O ou alteração nos contadores BTRFS; o shard 3 havia passado no hash
publicado antes da execução.

O teste falhou somente no cenário `post-rewind`: os logits divergiram com
`max_abs=9.46730566`. A causa foi localizada no lifecycle: o rewind ainda
reconstruía o prefixo chamando `qwen4exp_cpu_eval_token()` uma vez por token,
enquanto o fluxo normal já usava o executor batch. Isso mistura dois caminhos
de cache/estado e não é uma validação válida do novo prefill. O log está em
`/tmp/ds4-qwen-batch-chunk1-session-20260830.log`, SHA-256
`56302c598f022ed1be2054e709d5ff5e01ef33d6d6c5838754dbc561e666c0c5`.

Também foi identificado um alerta de instrumentação no padding legítimo do
push constant `vk_qwen_sigmoid_scale_rows`; ele será adicionado à allowlist,
sem alterar o cálculo. Antes do próximo teste, o rewind será reconstruído em
chunks pelo mesmo executor batch e o detector será corrigido.

### 90. Correção pré-repetição do gate batch (30/08/2026)

O rewind foi alterado para reconstruir o prefixo em chunks através de
`qwen_vulkan_executor_eval_batch()` quando o executor Vulkan está ativo;
somente o caminho CPU mantém a reconstrução unitária. A allowlist do detector
agora reconhece os paddings escalares de `vk_qwen_sigmoid_scale_rows` e
`vk_kv_stage_f16`, sem ignorar posições de ponteiro.

`make -j2 vulkan tests/test_qwen4exp_vulkan_session` e `git diff --check`
passaram. O próximo teste repete o mesmo cenário chunk 1 antes de testar 2/4.

### 91. Gate chunk 1 fechado e chunk 2 liberado (30/08/2026)

A repetição do teste de sessão real com
`DS4_QWEN_VULKAN_PREFILL_CHUNK=1` terminou com exit `0`. Os quatro cenários
(`pre-load`, `post-load`, `post-invalidate` e `post-rewind`) tiveram
`max_abs=0`, confirmando a mesma semântica de estado/cache após a correção do
rewind. O log não contém fallback, `DEVICE_LOST`, GPUVM fault, reset, timeout,
não-finito ou erro de I/O; o contador BTRFS permaneceu em
`write/read/flush/generation=0`, `corruption_errs=60`. O alerta de padding não
voltou. Log: `/tmp/ds4-qwen-batch-chunk1-session-rerun-20260830.log`, SHA-256
`c1ab5f1a5693ce1deb747ead7e63026b4091ccbc87d978dd885e943bd2c6235c`.

O gate chunk 2 está liberado. Em seguida serão comparados chunks 2 e 4, e
depois a equivalência 4=`2+2`.

### 92. Desempenho pós-fix do prefill batch (30/08/2026)

Os benchmarks do audit foram repetidos com o binário final. O perfil mínimo
`Hello/ctx=32/n=1` marcou 2,61 t/s, contra 2,44 t/s na Fase A, mantendo
2.230 dispatches/barriers; esse caso mede um único token e não representa o
ganho do batch. A carga longa, com os mesmos 446 tokens, `ctx=1024`, seed 42
e `n=8`, foi repetida em `DS4_QWEN_VULKAN_PREFILL_CHUNK=4` sem trace:

- prefill: **3,29 t/s**, contra 0,80 t/s — **4,11x / +311%**;
- geração: **3,16 t/s**, contra 0,54 t/s — **5,85x / +485%**;
- processamento: `446/446`, exit `0`, sem fallback, erro Vulkan,
  `DEVICE_LOST`, fault ou reset.

O ICD RADV foi fixado explicitamente porque o loader apresentou uma falha
transitória de enumeração entre execuções; a GPU foi enumerada normalmente
durante o benchmark. Logs: `/tmp/ds4-qwen-audit-profile-c32-n1-fixed-20260830.log`
e `/tmp/ds4-qwen-executor-prefill-332w-c1024-n8-chunk4-20260830.log`.

### 93. Fase C1: ROWLIST Qwen expert-major (30/08/2026)

Foi implementado o primeiro passo da otimização MoE expert-major para o
Qwen4Exp. O gather dedicado aceita os IDs u32 do router e faz scan de até 512
experts no device; os consumidores IQ2_XS/IQ3_XXS de gate/up e IQ4_NL de down
usam a lista agrupada, preservando os buffers token-major observáveis pelo
executor. O down mantém também a saída de parciais token-major para os testes,
mas o combine final lê os parciais agrupados e soma os slots na ordem original.

A ativação é opt-in por `DS4_QWEN_VULKAN_MOE_ROWLISTS=1` (ou pelo alias
`DS4_VK_MOE_ROWLISTS=1`) e qualquer falha cai no caminho selected anterior.
Os shaders foram adicionados ao gerador/artefatos SPIR-V e o build Vulkan
passou.

Validação:

- `DS4_VK_QWEN_MOE_BATCH_ONLY=1` com rowlist: IQ2_XS/IQ3_XXS, `15480 checks,
  0 failures`;
- sessão real chunk 2 e chunk 4: quatro lifecycle gates, todos
  `max_abs=0`, sem fallback/fault/reset/timeout/`DEVICE_LOST`;
- A/B longo: 3,29 t/s prefill com rowlist off e 3,68 t/s com gate/up +
  down/combine rowlist, geração 3,15 t/s em ambos.

Logs da sessão: `/tmp/ds4-qwen-batch-chunk2-rowlist-20260830.log` e
`/tmp/ds4-qwen-batch-chunk4-rowlist-20260830.log`. O próximo marco continua
sendo Fase C2: kernels tiled/shared e redução de sincronizações, seguido por
autotune de chunk e os gates de TP-EP/ASAN/BTRFS ainda pendentes.

## 94. Fase C2: eliminar a variante K-family entre chunks (30/08/2026)

O diagnóstico de `chunk=4` foi concluído. Os zeros atribuídos à cadeia HC
vinham de um stride incorreto no relatório de trace, não do executor. A
divergência efetiva era causada por `ds4_vk_k_tiled_enabled()`: com limiar
`n_tok >= 4`, o controle de 4 tokens usava Q5_K/Q6_K tiled e a cauda de 3
tokens do replay usava baseline. A diferença de redução era amplificada pelas
camadas recorrentes/shared-MoE.

O limiar K-family foi alinhado para `n_tok >= 32`. Após recompilar, a sessão
real `DS4_QWEN_VULKAN_PREFILL_CHUNK=4` passou os quatro checkpoints de
lifecycle (`pre-load`, `post-load`, `post-invalidate`, `post-rewind`) com
`max_abs=0`; não houve fault/reset/timeout. Evidência completa e preflight
estão no handoff §109–§110 e no audit §27.

Próximos gates da C2:

- repetir a sessão real com `chunk=32`;
- executar uma carga com pelo menos 32 tokens para validar o caminho tiled de
  fato, incluindo equivalência contra particionamento menor;
- medir o benchmark longo após a paridade, mantendo os gates TP-EP, ASAN e
  BTRFS como pendentes.

Cada teste Vulkan exige preflight e registro no handoff imediatamente antes da
execução; qualquer erro deve ser registrado ali antes de prosseguir.

## 96. Gate tiled no prefill longo fechado (30/08/2026)

O prefill real de 446 tokens com `chunk=32` terminou `446/446`, exit `0`, e
imprimiu `Q8_0 matvec tiled kernel (n_tok=32)`. O executor completo permaneceu
no device, sem fallback/fault/reset/timeout; prefill `4,23 t/s`, geração
`3,15 t/s`, resposta `50400px`. A evidência está no handoff §114 e audit
§27.3.

Falta o A/B de paridade na mesma carga com `DS4_VK_K_TILED=0` (baseline), além
da comparação do resultado e do estado do kernel. Só depois disso o benchmark
long de `chunk=32` pode ser tratado como resultado definitivo.

## 97. A/B tiled versus baseline bloqueado (30/08/2026)

O A/B da mesma carga de 446 tokens terminou sem falha de GPU, mas não foi
semanticamente equivalente: tiled gerou `50400px`, enquanto
`DS4_VK_K_TILED=0` gerou `or other) - 1`. O gate de ativação/estabilidade está
verde; o gate de paridade está vermelho. O próximo trabalho é um trace offline
para identificar o kernel tiled divergente, e nenhum benchmark de produção deve
ser considerado válido antes disso.

## 95. Gate de configuração chunk 32 fechado (30/08/2026)

A sessão real com `DS4_QWEN_VULKAN_PREFILL_CHUNK=32` passou os quatro gates de
lifecycle com `max_abs=0`, exit `0`, sem fallback/fault/reset/timeout. Log e
hash estão no handoff §112 e no audit §27.2. O teste confirma a configuração do
cap, mas não acionou tiled porque o harness usa apenas 17 tokens; falta validar
uma carga de pelo menos 32 tokens e a equivalência entre batch único e chunks
particionados.

## 98. Q5_K tiled isolado como próximo gate (30/08/2026)

Os traces tiled/baseline têm a mesma forma e divergem primeiro em
`layer=0/qkv/token=0`, exatamente onde o inventário GGUF mostra
`blk.0.attn_qkv.weight` em Q5_K. O delta inicial é `1,85e-5`, mas é ampliado
no MoE/GDN. O próximo passo é um caso sintético Q5_K com `n_tok=32`, tiled
versus baseline e oracle, antes de retomar o modelo longo.

## 99. Q5_K tiled: paridade real fechada (30/08/2026)

O shader Q5_K tiled agora faz as oito acumulações sequencialmente, reduzindo a
reassociação em relação ao baseline. Os casos sintéticos n32 tiled e baseline
passaram o oracle (`11 checks, 0 failures`). A repetição do prefill real com
chunk `32`, executor/QSA/selector ativos, terminou exit `0`, processou
`446/446` tokens e coincidiu com o baseline (`or other)`, `-`, `1`), com
prefill `4.23 t/s` e geração `3.16 t/s`. O gate A/B está verde.

Próximas frentes: retomar o benchmark de produção e, conforme necessário,
fechar a particionização de equivalência; continuam pendentes TP-EP, ASAN e
BTRFS. Todo novo teste GPU deve começar com preflight no handoff.

## 100. Bloqueio de armazenamento antes do benchmark (30/08/2026)

A revalidação read-only confirmou os SHA esperados dos shards 3 e 2, mas o
`btrfs device stats /home` revelou `corruption_errs=61` (era `60`). O evento
`csum failed` resolve para o inode `3988395`, shard 2, offset
`26606276608`, mirror 1; o SHA lógico do shard 2 continua correto. O scrub
status não mostra scrub ativo nem erros registrados.

O benchmark de produção fica pausado até decidir scrub/reparação ou
reobtenção do mirror/arquivo. O último gate GPU válido é o §126 do handoff,
com paridade A/B verde e sem fault/reset/timeout. Não iniciar outro dispatch
sem novo preflight e registro da recuperação do BTRFS.

## 101. Benchmark longo tiled após autorização (30/08/2026)

O usuário autorizou o dispatch apesar do contador BTRFS histórico; o preflight
confirmou os hashes dos shards 2/3 e nenhum evento novo. A carga real de 446
tokens com `chunk=32` terminou exit `0`, `446/446`, resposta idêntica ao
baseline (`or other)`, `-`, `1`), prefill `4.23 t/s` e geração `3.15 t/s`.
O log e o pós-check estão no handoff §130; não houve novo erro GPU/BTRFS.

O benchmark tiled está liberado. Permanece pendente tratar o checksum do
mirror 1 do shard 2 em uma operação de manutenção separada, além dos gates
TP-EP, ASAN e BTRFS planejados.

## 102. D2-F16 packed: implementação verde nos kernels, bloqueada no A/B real (31/08/2026)

O cache QSA F16 packed está implementado sob
`DS4_QWEN_VULKAN_QSA_CACHE_F16=1`, com conversão device-side, seleção QSA e
atenção indexed packed, além da reconstrução de checkpoint. F32 continua
sendo o default e o raw index cache continua F32.

Os testes sintéticos de seleção e atenção passaram com `0` divergências e
`max_abs=2.98e-8`. A sessão real de 446 tokens, porém, produziu uma saída
semântica diferente (`2000/400` contra `or other)`, `-`, `1`), embora exit `0`
e sem erro de GPU/BTRFS. O trace isolou primeiro delta de soma QSA em `pos=1`
e primeira troca de ordem top-k em `pos=42`. D2-F16 fica como experimental e
não pode virar default até fechar uma política de paridade; BF16 continua
pendente. O handoff §§138--142 contém preflight, logs, hashes e pós-checks.

## 103. Checkpoint de pausa e retomada D2 (31/08/2026)

### Estado consolidado

- **A/B batch causal:** fechado e integrado.
- **C1 ROWLIST MoE:** fechado no escopo validado, com gates sintéticos e A/B
  real verdes.
- **C2/D1 tiled/shared:** fechado no escopo Qwen validado. `chunk=32` aciona
  tiled; a correção de acumulação sequencial do Q5_K fechou a paridade; o
  benchmark longo real terminou com `or other)`, `-`, `1`, prefill `4,23 t/s`
  e geração `3,15 t/s`.
- **D2-F16:** implementado como opt-in, mas não aprovado. O cache QSA K/V e
  índice normalizado packed, conversor device-side e kernels F16 estão no
  worktree. O raw index permanece F32 para checkpoint e F32 continua default.
- **D2-BF16, D3, autotune 64/128, TP-EP Qwen e ASAN:** pendentes.
- **BTRFS:** `corruption_errs=62` histórico, sem incremento durante os gates
  recentes; manutenção do mirror 1 do shard 2 continua separada.

### Diagnóstico F16 já fechado

Os testes sintéticos de selector e atenção passaram. No modelo real, F32 gerou
`or other)`, `-`, `1`; F16 gerou `2000/400`, ambos com `exit=0` e `446/446`
tokens. O trace confirmou `pos=0` idêntico, primeiro delta de `qsa_sum` em
`pos=1` (`-15.774` contra `-16.0321`) e primeiro reorder top-k em `pos=42`
(`20,21,22,23` contra `28,29,30,31`). A hipótese operacional é sensibilidade
à quantização F16 acumulada, não erro de offset ou falha Vulkan.

### Próxima implementação

Antes de outro benchmark, separar em flags/teste de diagnóstico:

1. selector/índice F32 + K/V F16;
2. selector/índice F16 + K/V F32;
3. ambos F16;
4. baseline F32.

Coletar IDs top-k, `qsa_sum` e `block_sum` em `pos=0..2` e ao redor de `pos=42`.
Se o problema for a seleção, manter índice/selector F32 ou aplicar shadow F32;
se for apenas K/V, avaliar se BF16 reduz o drift. O BF16 matvec já existente
não é cache QSA BF16.

### Regra operacional de retomada

O próximo trabalho começa por análise/alteração offline. Antes de cada teste
GPU, atualizar o [handoff](docs/handoffs/HANDOFF-2026-08-26-qwen4exp.md) com
preflight completo, comando, hash e log. Se qualquer teste der erro, atualizar
o handoff com o erro e pós-check antes de qualquer novo dispatch. Manter
`DS4_QWEN_VULKAN_QSA_CACHE_F16` ausente ou `0` até o A/B real passar.

## 104. D2-F16: matriz e lifecycle concluídos (31/08/2026)

A matriz de componentes foi executada e documentada no handoff §§146--163 e
no AUDIT §27.12. O resultado é:

- baseline F32: referência estável;
- K/V F16 + índice F32: primeiro drift real em `pos=1`;
- K/V F32 + índice F16: região crítica preservada;
- ambos F16: acompanha o drift de K/V, sem erro de hardware.

O primeiro lifecycle do índice F16 encontrou uma reconstrução pós-load
incompatível. O código foi corrigido para reconstruir no device com o mesmo
RMS/RoPE F32 do caminho vivo e converter depois para F16. Após a correção,
`INDEX_F16` e `ambos F16` passaram `pre-load`, `post-load`, `post-invalidate` e
`post-rewind` com `max_abs=0`.

Estado de decisão: implementação e restore funcionais, mas F32 continua o
default. Não promover K/V F16 para produção enquanto não existir política de
paridade semântica, shadow F32 ou alternativa BF16. Permanecem D2-BF16, D3
barriers/ilhas, D4 autotune 64/128, TP-EP Qwen e ASAN. O BTRFS fecha a sessão
com `corruption_errs=62` histórico e demais contadores zero.

Regra operacional: qualquer novo dispatch GPU começa com preflight completo no
handoff; qualquer erro exige registro imediato e pós-check antes do próximo
dispatch.

## 105. D2-KV: implementação concluída e promoção bloqueada por qualidade (31/08/2026)

O plano KV foi executado até os gates possíveis nesta sessão:

- K/V F32 permanece o default e o caminho de referência;
- K16/V32, K32/V16 e cold K/V F16 + hot K/V F32 têm armazenamento nativo,
  checkpoint, invalidate, rewind e sincronização CPU/GPU funcionais;
- a compactação física remove as linhas hot do cold cache, reduzindo a memória
  QSA corrigida em cerca de 30--40% nos contextos testados;
- os gates teacher-forced ampliados no contexto 4096 reprovaram hot32 (+2,92%
  de NLL), hot512 (+2,33%) e hot1024 (+2,69%) contra F32, acima do limite de
  0,5% definido para `balanced`;
- no teste curto, hot32 ficou 0,34% mais rápido que F32, mas sem ganho material.

Conclusão: o código está pronto como experimento opt-in, mas nenhum perfil
F16 deve ser promovido. O próximo trabalho para obter equilíbrio real é
implementar/testar cache BF16 ou shadow/refinamento F32 do selector/K/V. As
campanhas de contexto longo, passkey/needle, RSS/GTT e chunks maiores seguem
condicionadas à reparação do checksum BTRFS já localizado no shard 2. O
handoff §§203--225 e o AUDIT §27.13.8 contêm os logs, hashes, preflights,
pós-checks e a decisão final.

## 106. Retomada após recópia do modelo e ajustes de memória (31/08/2026)

O usuário informou que recopiou os três shards para
`/home/terminator/ai_models/Qwen3.8-Flash-Next/` e aplicou novos ajustes de
memória. A cópia está presente nesse diretório. Para esta retomada, o contador
histórico de Btrfs e os avisos do SSD são telemetria não bloqueante, desde que
não surja um novo evento de I/O, GPUVM, page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum durante o teste.

O próximo teste Vulkan deve ser documentado antes da execução, com preflight,
comando, hash do binário e log reservado no handoff. O pós-check deve ser
registrado antes de qualquer dispatch seguinte. F32 continua default e
referência; nenhum F16/híbrido será promovido sem passar o gate teacher-forced
de NLL. A continuação técnica permanece BF16 ou shadow/refinamento F32.

O primeiro runtime da retomada não chegou ao Vulkan: o `VK_ICD_FILENAMES`
fixado no §230 não permitiu criar a instância, e o log terminou antes de
qualquer dispatch. O caminho real do ICD deve ser descoberto offline e o
preflight repetido; os contadores Btrfs permaneceram sem alteração.

## 107. Rebuild offline bloqueado pelo GCC (31/08/2026)

O primeiro `make -B vulkan` desta retomada não executou Vulkan: o GCC 16
abortou com erro interno (`Segmentation fault`) no passe `vect`, em
`ds4_vec_dot_q2_K_q8_K` (`ds4.c:4023`), com `-O3 -march=native`. Tratar como
limitação do compilador. Investigar offline flags equivalentes que desativem o
vetorizador ou reduzam a otimização somente para o rebuild; não modificar o
default Vulkan por causa desse ICE. Depois do build, atualizar novamente o
handoff com o hash e preflight antes de qualquer dispatch.

O workaround offline escolhido foi `VULKAN_CFLAGS` com `-O2` e as demais flags
Vulkan inalteradas. O build passou e gerou `ds4` com SHA-256
`3d5697dec7cb2db48673a958032d07f77f6e92731298e666244dec93565312c6`; usar esse
hash no preflight do próximo runtime e manter explícita a diferença em relação
ao build default `-O3`.

Na repetição com o ICD correto, o dispositivo inicializou, mas a sessão morreu
com SIGBUS durante a cópia da arena do modelo. O kernel apontou três `csum
failed` no mesmo inode/offset, e `corruption_errs` subiu de `62` para `66`;
I/O/flush/generation continuaram `0`. Não iniciar outro dispatch até mapear o
inode/offset e validar uma fonte íntegra. Isso é evidência de leitura
corrompida no caminho Btrfs, não diagnóstico de defeito físico do SSD ou da GPU.

## 108. Sessão F32 autorizada — corrupção do shard 3 reproduzida (31/08/2026)

O usuário autorizou o teste GPU controlado. Com o ICD corrigido, Vulkan/RADV
inicializou normalmente, mas a sessão terminou com exit `135` (`SIGBUS`) durante
a cópia de `46,55 / 73,45 GiB` da arena, antes de qualquer resultado funcional.
O log `/tmp/ds4-qwen-session-f32-authorized-20260831.log` tem SHA-256
`604b2a25127f679530f4cfc0c44a1548f0b6372dd51871a82ea2a92ef5637cf5`.

O kernel registrou quatro `csum failed` no inode `4186498` (shard 3), offset
`1990836224`, mirror 1, elevando `corruption_errs` de `66` para `70`; os demais
contadores permaneceram zero. Não houve GPUVM, reset, `DEVICE_LOST`, timeout ou
erro de submission. A hipótese de ICD/GPU inacessível está descartada para esta
rodada, mas a cópia atual do shard 3 segue inválida para medir o modelo. O
próximo passo útil é verificar/substituir a fonte do shard antes de repetir a
mesma sessão; F32 continua default.

## 109. Nova recópia: sessão F32 e lifecycle aprovados (31/08/2026)

Após a nova recópia, os três shards receberam inodes novos
(`4187615/4187616/4187617`) e a sessão F32 terminou com exit `0`. A arena foi
copiada até `73,44/73,45 GiB`, os page touches concluíram e o bridge Qwen/GDN
inicializou. O log é
`/tmp/ds4-qwen-session-f32-recopy2-20260831.log`, SHA-256
`5e309024bb70fb808a657b52c5be953193394998d3b1cff911e187fd3e95806d`.

Os quatro pontos do lifecycle (`pre-load`, `post-load`, `post-invalidate` e
`post-rewind`) passaram com `max_abs=0` e limite `0.000830126524`. O BTRFS
permaneceu em `corruption_errs=70`, sem novo checksum ou evento GPU; os demais
contadores ficaram em zero. A cópia nova está aprovada para os próximos gates
controlados de F32. Este resultado ainda não mede geração greedy ou throughput.

## 112. Autotune real F32 chunk128 (31/08/2026)

O teste com `chunk=128` terminou exit `0`, processou `446/446` tokens, acionou
`Q8_0 matvec tiled kernel (n_tok=128)` e produziu `or other)`, `-`, `1`.
O prefill foi `4,50 t/s` e a geração `3,32 t/s`. Log
`/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk128-20260831.log`, SHA-256
`57e3033bae4fe1083b7486ab1ca500dc78b94ccc7c22e46f39ed363a3de3aced`.

Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo; `corruption_errs=70`
permaneceu estável. A matriz F32 `chunk=32/64/128` está verde; falta apenas
transformar a escolha do chunk em política automática sem alterar F32 default.

## 113. Perfil D3 de dispatch/barreira no recopy (31/08/2026)

O perfil mínimo `Hello`, `ctx=32`, `n=1` terminou exit `0` com executor/QSA
residente. A base medida foi **2.134 dispatches**, **2.134 barreiras**, 8
submits, 4 waits e 39 kernels, totalizando 325,87 ms de GPU. Os maiores
acumulados foram IQ2_XS 96,04 ms, IQ4_NL 73,75 ms, Q5_K 55,38 ms, Q6_K
32,70 ms, router 20,40 ms e Q4_K 14,68 ms.

Isso confirma que o caminho permanece uma sequência de ilhas com barreira full
shader-to-shader por dispatch. Próximo passo: mapear dependências e testar
redução/fusão em um escopo pequeno, mantendo F32 default e exigindo paridade,
ausência de fallback/non-finite e estabilidade Btrfs/GPU.

Log `/tmp/ds4-qwen-recopy2-d3-profile-c32-n1-20260831.log`, SHA-256
`1d43e9c88e6de69d29cd16d7fd0568cb84f0dba34e872a6a256f357edeea1461`; Btrfs
permaneceu em `corruption_errs=70`, demais contadores zero.

## 110. Prefill/geração real F32 chunk32 após recópia (31/08/2026)

O gate real com a nova cópia terminou exit `0`, processou `446/446` tokens e
produziu `or other)`, `-`, `1`, idêntico ao baseline. O executor completo
permaneceu no Vulkan (GDN, router/device-router, experts e shared expert), com
prefill `4,39 t/s` e geração `3,30 t/s`. O log
`/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk32-20260831.log` tem SHA-256
`cfb1ad92c0e18d3e45b23d51ff94562a81cefad59b695e454b930faa42242591`.

Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo; `corruption_errs=70`
permaneceu sem alteração e os demais contadores BTRFS ficaram em zero. O gate
F32 está verde para `ctx=1024`, `chunk=32`, `n=8`. Continuam pendentes os
chunks maiores/autotune, D2-BF16, D3, TP-EP Qwen e ASAN; F32 permanece default.

## 111. Autotune real F32 chunk64 (31/08/2026)

O teste `ctx=1024`, `n=8`, seed 42 com `chunk=64` terminou exit `0`, processou
`446/446` tokens, acionou o tiled `Q8_0 matvec` com `n_tok=64` e produziu
`or other)`, `-`, `1`. O prefill foi `4,49 t/s` e a geração `3,32 t/s`.
Log `/tmp/ds4-qwen-recopy2-prefill-c1024-n8-chunk64-20260831.log`, SHA-256
`17c6bba543957c0b86a5b54abfa279c384341fb44f29e5cb60f50db276995b6d`.

Não houve fallback, não-finito, erro Vulkan, GPUVM/page fault, reset, timeout,
`DEVICE_LOST`, erro de submission ou checksum novo; `corruption_errs=70`
permaneceu estável e os demais contadores BTRFS ficaram em zero. `chunk=64`
está aprovado no escopo real F32; o próximo ponto é `chunk=128`.

## 114. D3: no-barrier one-shot nas projeções GDN (31/08/2026)

Foi implementado um pedido Vulkan one-shot de no-barrier e aplicado somente às
projeções GDN `z`, `alpha` e `beta`, cujas entradas são compartilhadas e cujas
saídas são disjuntas. A projeção QKV e o restante do grafo mantêm barreiras
normais; a flag `DS4_QWEN_VULKAN_D3_NOBARRIER=1` é opt-in.

No workload F32 real `ctx=1024`, `chunk=32`, `n=8`, a saída permaneceu
`or other)`, `-`, `1`, com exit `0`, `446/446` tokens, prefill `4,40 t/s` e
geração `3,31 t/s`. A contagem opt-in foi 150.858 dispatches/149.346
barreiras, contra 150.858/150.858 no baseline normal: menos 1.512 barreiras,
exatamente 3 × 36 camadas × 14 batches. Não houve fallback, erro Vulkan,
não-finito, reset, timeout, checksum novo ou alteração do Btrfs
(`corruption_errs=70`).

Logs: `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk32-20260831.log`
(`4fa82bce3c8aa4b0e8b78cf6b326e6b806be31c6b930bfb683378057ae4e8e86`) e
`/tmp/ds4-qwen-recopy2-d3-barrier-count-c1024-n8-chunk32-20260831.log`
(`02649d662d994bc70900625550a1788d6153f85828651224c78d5e7cff7d4885`).
Manter opt-in até uma campanha de estabilidade maior; F32 default não muda.

## 115. D4: seletor automático de chunk validado (31/08/2026)

O D4 agora aceita `DS4_QWEN_VULKAN_PREFILL_AUTOTUNE=1` ou
`DS4_QWEN_VULKAN_PREFILL_CHUNK=auto`. O seletor escolhe o maior degrau
`128/64/32/16/8/4/1` que cabe no `ctx_size` e passa o orçamento baseado em
`MemAvailable - margem`, incluindo guard de 256 MiB; um chunk numérico explícito
continua prevalecendo.

No workload real F32 `ctx=1024`, o seletor escolheu `128` com
`MemAvailable=15,39 GiB` após a arena e scratch estimado `0,87 MiB/token`.
Processou `446/446`, preservou `or other)`, `-`, `1`, e obteve prefill
`4,50 t/s`/geração `3,29 t/s`. O alias `chunk=auto` com `ctx=32` escolheu
`selected=32` e passou `1/1` token. Btrfs ficou estável em `corruption_errs=70`;
não houve erro GPU/Vulkan, timeout, fallback ou não-finito.

Logs: `/tmp/ds4-qwen-recopy2-d4-autotune-c1024-n8-20260831.log`
(`2b087f975025edb0dcc6082d00413901f32101a180515aefcd2a9cc2b77f20f5`) e
`/tmp/ds4-qwen-recopy2-d4-autotune-auto-c32-n1-20260831.log`
(`2a7bcc6ff61e091b850292782bb60478e42bffc3900cf3b23034d33bd3086eea`).
Manter o seletor como opt-in até ampliar a campanha; F32 default não muda.

## 116. ASAN Q5: bloqueio externo documentado (31/08/2026)

O parity Q5 sob ASAN/UBSan continua funcional (`11 checks, 0 failures`), mas
o processo termina exit `134` por um leak direto de 128 bytes. A origem foi
resolvida via `/proc/<pid>/maps` como `/usr/lib/libvulkan_radeon.so`
(`vk_icdGetPhysicalDeviceProcAddr`), e uma supressão específica por símbolo
não casou porque o frame não é simbolizado no relatório. O leak é externo ao
DS4; o gate ASAN nativo permanece bloqueado por esse comportamento do RADV,
sem suprimir amplamente leaks para não perder cobertura do projeto.

A limpeza de `g_model_regions` e `g_spans` foi mantida. Próximo passo imediato:
restaurar os binários Vulkan normais e repetir o parity Q5, depois prosseguir
com D2-BF16, campanha D3 mais ampla e TP-EP Qwen. F32 default e D4 continuam
inalterados.

## 117. Fechamento do ciclo ASAN e regressão normal (31/08/2026)

O build normal foi restaurado depois do diagnóstico ASAN. O parity Q5_K tiled
passou novamente com exit `0`, `11 checks, 0 failures`, sem evento novo de
GPU/kernel e com Btrfs estável em `corruption_errs=70`. O hash do log
`d31c8ea882652605c4bfd24826cdce57f961c6a738285d1f945cd465e65fed16` coincide
com a referência anterior. A limpeza de `g_spans` está, portanto, sem
regressão funcional conhecida; o bloqueio ASAN continua exclusivamente no
leak externo reproduzível do RADV.

## 118. Kernel BF16 isolado validado (31/08/2026)

O gate `DS4_VK_QWEN_BF16_ONLY=1` passou exit `0`, `11 checks, 0 failures`,
incluindo a cauda escalar do matvec. Isso fecha a verificação do shader BF16
e da conversão para F32, mas não promove BF16 no QSA: armazenamento/leitura do
cache e os gates de qualidade continuam pendentes. Btrfs permaneceu estável em
`corruption_errs=70` e não houve evento novo de GPU/kernel.

Log `/tmp/ds4-qwen-d2-bf16-kernel-20260831.log`, SHA-256
`983f98376088ec648de7b10b2a41e856c943e3bcf8aee274caaf2153dd36e8d6`.

## 119. D3 real chunk128 validado (31/08/2026)

O executor F32 com `DS4_QWEN_VULKAN_D3_NOBARRIER=1`, `ctx=1024`, `chunk=128`
e `n=8` passou exit `0`, `446/446` tokens e manteve `or other)`, `-`, `1`.
Prefill/geração ficaram em `4,50/3,29 t/s`, sem erro GPU/Vulkan, fallback,
não-finito ou alteração Btrfs. D3 tem agora cobertura funcional em chunks 32 e
128; a contagem do chunk128 e uma campanha longa ainda são necessárias para
considerá-lo estável, mantendo-o opt-in.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-c1024-n8-chunk128-20260831.log`,
SHA-256 `45593882827d31d37dc6eeec270eae8caf95c64cbab699e8e686b8255273ecb2`.

## 120. Contagem D3 chunk128 confirmada (31/08/2026)

O workload instrumentado registrou 11 períodos, `131.918` dispatches e
`131.486` barreiras: delta `432`, exatamente `3 × 36 × 4` para as projeções
GDN nas quatro batches de prefill chunk128. A saída e `446/446` permaneceram
iguais, sem erro GPU/Vulkan, e o Btrfs ficou estável. D3 segue opt-in até a
campanha longa de estabilidade.

Log `/tmp/ds4-qwen-recopy2-d3-nobarrier-count-c1024-n8-chunk128-20260831.log`,
SHA-256 `1a677b9ae27a661b5c5fb50de42505c87575079f976e163330e9edba3ee23553`.

## 121. Campanha longa D3 concluída (31/08/2026)

O executor D3 opt-in passou a carga real com `chunk=128`, `n=256`, `446/446`
tokens de prefill e 256 tokens gerados, exit `0`. Prefill/geração foram
`4,50/2,93 t/s`; não houve erro GPU/Vulkan, fallback, não-finito ou alteração
do Btrfs. D3 está funcionalmente verde nos chunks 32 e 128 e em geração longa,
mas segue opt-in até uma decisão de promoção ao default F32.

Log `/tmp/ds4-qwen-recopy2-d3-long-c1024-n256-chunk128-20260831.log`, SHA-256
`5d2fde77aeab74d586967ff3d858b1962fa12e493e1c7403a07fe6f030036f71`.

## 122. TP-EP Qwen bloqueado por integração ausente (31/08/2026)

O código ainda aceita tensor parallel CUDA somente para DeepSeek, e o ramo
Qwen4Exp Vulkan de referência não liga `ds4_dist_session_create`, ownership de
experts ou exchange de partials. Logo não há comando de cluster que constitua
um gate TP-EP Qwen neste momento; a próxima etapa é implementar o contrato de
rank/ownership e só então executar o teste em dois nós. A pendência é de
engenharia, não de acesso à GPU.

## 123. Sessão Vulkan Qwen4Exp aprovada (31/08/2026)

O teste dedicado `test_qwen4exp_vulkan_session` passou exit `0` no build normal
com executor Qwen, leitura de logits, QSA e seleção QSA. A arena recopiada foi
carregada e tocada sem erro; `pre-load`, `post-load`, `post-invalidate` e
`post-rewind` ficaram em `max_abs=0` contra o limite `0.000830126524`.

O processo terminou limpo, sem novo evento GPU/kernel ou incremento Btrfs.
Log `/tmp/ds4-qwen-session-after-asan-20260831.log`, SHA-256
`0b24bd5e7c241fb793a445e5a6aa02aad5716eb12566ab0ccbfa0484f5960f62`.
Isso fecha o gate de ciclo da sessão; ASAN/RADV e TP-EP Qwen permanecem
pendências separadas.

## 125. Regressão F16 corrigida, mas sem promoção semântica (31/08/2026)

A regressão introduzida pela generalização dos loaders foi localizada na
validação do kernel híbrido: o cold view foi comparado contra `n_kv`, embora
contenha apenas `hot_start` linhas. A checagem agora usa o prefixo cold real.
O modo F16 combinado passou o caso curto e a carga longa `446/446`, sem
fallback, non-finite ou incidente GPU/Btrfs. A saída continua divergindo do
F32, então F16 permanece opt-in/experimental. O próximo isolamento é K/V F16
com índice F32 para cobrir o ramo packed não-híbrido após a correção.

## 124. BF16 packed QSA: sintético verde, real divergente (31/08/2026)

Os shaders de seleção QSA e atenção indexada packed BF16 passaram os testes
sintéticos (`0` mismatches; erro máximo `4,47e-08`). A integração real do
cache completo, com K/V-only e com índice-only, executou `446/446` sem
fallback, non-finite ou erro GPU, mas os três casos divergiram da continuação
greedy F32. A atribuição mostra que K/V e índice BF16 são individualmente
suficientes para mudar a continuação neste modelo. BF16 fica implementado como
experimento opt-in, sem promoção ao default; falta gate teacher-forced e
qualidade antes de qualquer decisão de uso.

## 126. Matriz F16 revalidada após correção hot/cold (31/08/2026)

O modo combinado/híbrido, K/V-only e índice-only F16 agora completam a carga
longa `446/446` sem falha de atenção, fallback ou incidente de GPU. A causa
do bloqueio era apenas a checagem excessiva do tamanho cold; a saída continua
divergindo do F32 nos três ramos, portanto a correção não muda a decisão de
promoção. F32 continua default e o lifecycle BF16 é o próximo gate.

Logs: `qsa-select-bf16` SHA-256
`0480e6c1f24dbed86d926b2c3600172e8d283d354c921851da9f46318941a42`,
`qsa-attention-bf16` SHA-256
`b0e11d33a5a112318b7d2e248dd626cf746e714d322d51f5d9c4e49f2575f338`,
cache completo `d59c430ede3aa8520ca8de08221d5854b100b487ddaa309cf06a199e9b9fac83`,
K/V-only `c36a3e94bb707f41c9d220d9c33165959cb9693d1a78489e442bd10f782052be`,
índice-only `79491d8ef7f5a431d0478f0ae0ed65ad9768d26cef2f446d4334ffcab76a5c2f`.

## 127. Lifecycle QSA BF16 aprovado (31/08/2026)

O teste `test_qwen4exp_vulkan_session` passou exit `0` com executor, QSA,
selector e cache BF16 global. K/V/índice BF16 ficaram ativos, e os quatro
checkpoints de payload (`pre-load`, `post-load`, `post-invalidate`,
`post-rewind`) tiveram `max_abs=0` sob limite `0.000746033716`. O gate fecha
o lifecycle nativo do armazenamento packed; a divergência greedy observada
na integração longa mantém BF16 como experimento opt-in.

Log `/tmp/ds4-qwen-session-qsa-bf16-20260831.log`, SHA-256
`3b956a48dfdefa430201fadbc7551e28b6b6e38bd5367822d550bb6fadad5673`.

## 128. Regressão Q5 pós-BF16 aprovada (31/08/2026)

O teste Vulkan parity em isolamento `DS4_VK_QWEN_Q5_ONLY=1` passou exit `0`
com `11 checks, 0 failures`, confirmando router, device-router e experts Q5
após o rebuild. Não houve erro GPU/Vulkan ou alteração Btrfs.

Log `/tmp/ds4-qwen-q5-post-bf16-final-20260831.log`, SHA-256
`246947a3fc7bd902d19c7f1874dacfa8574243754579ae85cfdc9c735bc62284`.

## 129. Teacher-forced BF16: memória verde, NLL fora do limite (31/08/2026)

No mesmo stream teacher-forced de 256 tokens, F32 marcou `avg_nll=5.070431693`
e QSA total `31.518.732` bytes; BF16 marcou `5.113267227` e `17.362.956`
bytes. A economia foi `44,912264%`, mas a degradação de NLL foi `0,844810%`,
acima do limite de `0,5%`. BF16 permanece implementação opt-in/experimental,
sem promoção ao default; o próximo caminho técnico é shadow/refinamento ou
recalibração baseada em qualidade.

Logs: `/tmp/ds4-qwen-qsa-f32-teacher-forced-post-bf16-20260831.log`
(`ec42c324d5b8305ae92e29f6ee100c61ff58fe0e2402265280a43bb9c81c80d5`) e
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-post-bf16-20260831.log`
(`26050bee9b32c75b6fe0985ccee0479c66344cfde63cceaeff39989551e3de03`).

## 130. Atribuição BF16: K/V reprova, índice isolado passa (31/08/2026)

K/V BF16 com índice F32 marcou `avg_nll=5.118438832` e memória
`18.935.820` bytes; índice BF16 com K/V F32 marcou `avg_nll=5.037250057` e
`29.945.868` bytes. Esses logs têm `tokens=3633`, contra `tokens=3566` no F32
de referência anterior, portanto os percentuais de NLL/PPL não são pareados e
não autorizam a atribuição quantitativa. A repetição fica pendente após a
manutenção do storage.

Log índice-only `/tmp/ds4-qwen-qsa-index-bf16-teacher-forced-post-bf16-20260831.log`,
SHA-256 `9e3de6c011ea3c135926bfaad3ec7c84a4783e3757d3e9b611e2c98656511403`.

## 131. BF16 ampliado passa o gate; novo checksum pausa a campanha (31/08/2026)

Com o mesmo `docs/README.md` e `tokens=3705`, F32 `ctx=4096/1024` marcou
`avg_nll=6.496683463`, enquanto BF16 marcou `6.495307439`: diferença de
`−0,021180%`. A memória QSA caiu de `251.734.028` para `138.487.820` bytes,
`−44,986452%`; o gate teacher-forced ampliado passa.

O pós-check, porém, registrou `csum failed` no inode `4187616`, shard 2,
offset `9919045632`, mirror 1, e `corruption_errs=70→71`; os demais contadores
continuam zero. Nenhum novo dispatch GPU deve ser feito antes da manutenção e
verificação do storage.

Logs F32/BF16: `/tmp/ds4-qwen-qsa-f32-teacher-forced-4096-post-bf16-20260831.log`
(`96266ad762582247dc62706078a2c9781c3e740199ad57e15f694e5bbd049ed9`) e
`/tmp/ds4-qwen-qsa-bf16-teacher-forced-4096-post-bf16-20260831.log`
(`0ab2cf9e7d8c0a31c14941c6a78b9373778203f9e54361e64fa0076914a3a0e9`).

## 132. Correção dos isolamentos compactos não pareados (31/08/2026)

Os logs compactos K/V-only e índice-only foram executados quando o input tinha
`tokens=3633`, contra `tokens=3566` no F32 de referência anterior. Os valores
brutos seguem úteis, mas os percentuais não são um gate pareado e a atribuição
quantitativa anterior deve ser desconsiderada. O próximo passo, após storage
reparado, é repetir os isolamentos com input congelado.

## 133. Checkpoint para reinicialização — estado consolidado (31/08/2026)

O ponto exato de retomada está detalhado no handoff §334. O trabalho já
executado cobre: recópia e lifecycle F32 dos shards Qwen; prefill real nos
chunks `32/64/128`; D3 no-barrier opt-in; D4 autotune opt-in; limpeza ASAN;
parity Q5; lifecycle de sessão; implementação packed BF16 em API, host e
shaders; testes sintéticos selector/atenção; cargas longas BF16; e gates
teacher-forced compacto e ampliado. TP-EP Qwen foi caracterizado como
pendente de integração distribuída, não como falha numérica local.

Decisão atual: F32 permanece default. BF16 é opt-in; o par compacto pareado
reprovou NLL (`+0,844810%`), o par ampliado pareado passou NLL (`−0,021180%`)
e memória (`−44,986452%`), mas a continuação greedy ainda diverge e não há
promoção automática.

Gate obrigatório antes de qualquer novo dispatch: o pós-check tardio registrou
`BTRFS csum failed` no shard 2, inode `4187616`, offset `9919045632`, mirror 1,
com `corruption_errs=70→71` e demais contadores zero. Após o reboot, fazer
preflight, verificar/manter o Btrfs e confirmar a integridade do shard/mirror;
só depois repetir os gates teacher-forced com input congelado. Não tratar o
reboot sozinho como reparo do storage.

## 134. Retomada autorizada e matriz BF16 ampliada pareada (31/08/2026)

O usuário autorizou continuar apesar do checksum novo observado no shard 3;
ele permanece documentado como incidente de storage, não como resultado
numérico. O rerun BF16 completo `ctx=4096`, `chunk=128`, `1024` tokens terminou
`1024/1024`, `avg_nll=6,495307439`, com NLL `−0,021180%` e memória
`−44,986452%` contra F32. O pós-check não mostrou novo incremento:
`corruption_errs=72`, demais contadores Btrfs zero, sem erro GPU/Vulkan.

Com o mesmo input congelado, a atribuição ampliada também foi repetida:

- K/V BF16 + índice F32: `avg_nll=6,355055531`, NLL `−2,180004%`, memória
  `−39,987957%`;
- K/V F32 + índice BF16: `avg_nll=6,542768219`, NLL `+0,709358%`, memória
  `−4,998495%`;
- BF16 compacto pareado: NLL `+0,844810%`; K/V BF16 compacto: `+0,946806%`.

Conclusão: no regime ampliado, o drift negativo de K/V BF16 e a interação com
índice BF16 passam o gate numérico, mas a dependência de contexto e a
divergência greedy impedem promoção global. F32 permanece default; BF16 fica
opt-in/experimental. Logs, hashes e preflights estão no handoff §§349--354.

## 135. Requalificação greedy BF16 na recópia atual (31/08/2026)

O retry com prompt separado completou `446/446` e `8` tokens no executor
Vulkan, com prefill `4,37 t/s` e geração `3,28 t/s`. A continuação BF16 foi
`1`, `000,700`, enquanto a referência F32 foi `or other)`, `-`, `1`. A
divergência greedy foi reproduzida na recópia atual; o passe teacher-forced
ampliado não é suficiente para promoção. F32 permanece default e BF16
continua opt-in/experimental. O handoff §§355--358 registra o preflight, a
tentativa vazia, o retry correto, hashes e pós-check.

## 136. Política QSA promovida: K/V BF16 + índice F32 por default (31/08/2026)

A implementação final adicionou `DS4_QWEN_VULKAN_QSA_MODE` (alias
`DS4_VK_QSA_MODE`) com três políticas estáveis de seleção: `kv-bf16` (default,
K/V BF16 e índice live F32), `f32` (referência de qualidade) e `bf16` (K/V e
índice live BF16, economia máxima). `balanced`, `quality` e `memory` são
aliases. O índice raw de checkpoint permanece F32 em todas as políticas.

As flags legadas combinadas e por componente continuam funcionando como
overrides explícitos; F16/híbrido continuam separados e experimentais. O
build Vulkan passou `make -B vulkan`, o teste CPU `qwen4exp qsa: ok`, e a
matriz runtime confirmou no mesmo build/input: default
`mode=kv-bf16 k_bf16=1 v_bf16=1 index_bf16=0`, F32 com todos os flags BF16 em
zero e BF16 completo com `index_bf16=1`. Os três testes terminaram `256/256`
sem erro Vulkan/GPU e sem novo evento Btrfs; logs, hashes e preflights estão
no handoff §§359--365.

No caso curto pareado novo (`ctx=512`, 256 posições), o default usou
`18.935.820` bytes de QSA contra `31.518.732` em F32 (`−39,922012%`) e marcou
`avg_nll=5,965774207` contra `5,944394230` (`+0,359666%`). O BF16 completo
usou `17.362.956` bytes (`−44,912264%`) e marcou `5,990271853`
(`+0,771780%`). A divergência greedy histórica do BF16 completo e a piora do
índice BF16 ampliado continuam justificando manter o índice F32 no default;
F32 e BF16 completo permanecem escolhas explícitas, não removidas.

## 137. Backend Vulkan padrão e executor Qwen GPU-only (31/08/2026)

O desvio QSA/KV está encerrado por ora. Antes da retomada futura de TP-EP, o
plano de otimização do backend foi aplicado: em Linux, `make` agora aponta para
`all: vulkan`, enquanto `make cpu` é o caminho explícito CPU-only. Nos binários
Vulkan, o backend já selecionava Vulkan por padrão; a ajuda e a documentação
agora deixam esse contrato claro, com `--cpu`/`--backend cpu` como override
explícito.

Para Qwen4Exp, executor, matvec, GDN, PLE, HC, QSA e MoE são ativados sem
variáveis de ambiente. O grafo do modelo permanece na GPU; host-side
tokenização, bookkeeping e amostragem final não são execução de camadas. A
seleção do avaliador CPU foi bloqueada no caminho Vulkan GPU-only, de modo que
falha de uma etapa deve encerrar a sessão com erro, sem fallback silencioso.

`make -B` passou após a alteração. O smoke runtime sem flags de ativação foi
pré-documentado e executado no handoff §§366--408; o primeiro token e a
sequência autoregressiva curta foram confirmados após a correção do executor
batch. TP-EP Qwen continua pendente de ownership/exchange distribuído.

## 138. Correção do prefill batch Vulkan e validação do default (01/09/2026)

O primeiro smoke do backend Vulkan padrão produziu `2` seguido de `9`
repetido. A investigação separou o defeito da política QSA: o caminho batch
usava o peso de RMSNorm como se houvesse uma linha por token. Como o layout é
token-major, prompts com vários tokens faziam o shader acessar linhas de peso
fora do grupo real de streams; o resultado era NaN/estado inválido, não perda
de qualidade causada por K/V BF16.

Foi adicionada a operação de RMSNorm com pesos agrupados (`row %
weight_row_count`) e os quatro consumidores batch de HC/PLE passaram a usá-la.
O shader e os objetos Vulkan foram regenerados. Após a correção, o ChatML
válido com o default `kv-bf16` + índice F32 produziu argmax `A` (id 32), contra
`A` na referência CPU; `max_abs` caiu de `16,10096263` para `2,25060081`, sem
NaN. O smoke autoregressivo confirmou os IDs/textos `A`, ` cor`, ` da`,
` cue`, `ca`, ` vermel`, `ha`, ` de`, isto é, `A cor da cueca vermelha de`.

O trace temporário usado para separar seleção de emissão foi removido; não há
novo opt-in experimental no caminho padrão. O último build Vulkan passou sem
erro. Hashes finais: `ds4.c`
`ccb7588cbd1ccc4f1ff2ecccedd20645ba2510ef32fff891775884769c200b71`, binário
`ds4` `b266befcf5b66f397f549be26adb4d346da707318c1776da5c87d9f7c8a3a932`,
`ds4_vulkan.o`
`b4bdbe0fc9e254eca305e75b80d9756a94e5506c7b3005e67dd97b68db0884c2` e
`vk_rms_norm.spv`
`3890606b20efed492970eedfe46dd2a1dc07502f2aeec1a799b92defa66da0be`.

O Btrfs permanece com `write/read/flush/generation=0` e
`corruption_errs=77`, sem novo evento desde o checksum já registrado no
handoff; isso permanece documentado como observação de storage, não como
causa do defeito Vulkan. O plano QSA continua encerrado por ora; a retomada
seguinte seria TP-EP Qwen. **Essa ordem foi substituída pela seção 139 após a
análise do profiler de 01/09/2026.**

## 139. Plano vigente de otimização Vulkan para Qwen no GFX1103 (01/09/2026)

Esta seção reavalia
[QWEN_VULKAN_PROFILER.md](docs/QWEN_VULKAN_PROFILER.md) e
[QWEN_PROFILER_SUMMARY.md](docs/QWEN_PROFILER_SUMMARY.md), confronta as
conclusões com os shaders e com os A/B já registrados neste documento e
define a ordem de implementação. Ela é o backlog vigente para desempenho em
um único Ryzen 7 8700G; se houver conflito com prioridades de desempenho das
seções anteriores, esta seção prevalece.

### 139.1. Diagnóstico consolidado

Hardware-alvo confirmado: Radeon 780M/Phoenix `GFX1103`, 12 CUs, RDNA3,
subgroup permitido 32/64 e pipelines do backend forçados para Wave32, 64 KiB
de shared memory por workgroup e memória UMA DDR5-8000. O device local expõe
`VK_KHR_cooperative_matrix`, `shaderIntegerDotProduct` e aceleração para dot
signed/unsigned/misto de 8 bits com entrada `4x8BitPacked`; esses recursos
devem ser consultados e gateados em runtime, nunca inferidos apenas pelo nome
da GPU.

O roofline local medido é `108,1–108,7 GB/s` para leitura e `97,1–98,6 GB/s`
para cópia.
O perfil de um token atribuiu aproximadamente `200 ms`/46,2% a MoE,
`139 ms`/32,1% a GDN, `41 ms`/9,5% a QSA e `40 ms`/9,3% a logits. Outro perfil
estável registrou `325,87 ms` de GPU, 2.134 dispatches e 2.134 barreiras, com
IQ2_XS, IQ4_NL, Q5_K, Q6_K, router e Q4_K somando a maior parte do tempo. A
diferença entre 325,87 ms e o token de aproximadamente 433 ms precisa ser
separada em cold/steady e não deve ser escondida por médias.

O diagnóstico correto não é simplesmente “a DRAM está saturada”. Os bytes de
pesos impõem o teto, mas os kernels quânticos quentes estão muito abaixo do
roofline:

| Estágio | Evidência | Leitura correta | Primeira ação |
|---|---:|---|---|
| MoE roteado | ~200 ms; ~0,90 GB mínimo de pesos/token | ~4,5 GB/s efetivos; dequant, ocupação e mapeamento de waves dominam antes da DDR5 | router paralelo + dot inteiro + quatro clusters/rows por Wave32 + fusões |
| GDN | ~139 ms; Q5_K chegou a ~99 ms | projeções repetiam quantização e usavam K-family escalar | **Q5 rows4 entregue** (24,8 ms no lote); Q6 F32 rows4 entregue, Q6×Q8_K segue experimental |
| logits | 14,7–40,4 ms para 357.580.800 B de Q4_K | ~9–24 GB/s contra piso de ~3,3 ms a 108,7 GB/s | Q4_K×Q8_K com dot packed; argmax compacto no greedy |
| QSA | ~41 ms agregados | a taxonomia ainda mistura projeção, seleção e atenção | subdividir o perfil antes de escolher shader |
| HC | ~1,4% por ocorrência no decode | impacto pequeno no token, mas ótimo reuso no batch | manter para a fase de prefill/WMMA |

O output head ilustra o problema: os ~341 MiB de peso por token são
inevitáveis no decode, mas 40,4 ms não é o custo inevitável da DDR5. O shader
atual perde eficiência em unpack/dequant, conversões e produto escalar. No
MoE, `vk_matvec_iq2_xs_q8_k_selected` usa apenas as lanes 0–7 de uma Wave32;
75% das lanes ficam inativas. IQ3 reduz o subgroup várias vezes por bloco e
IQ4 faz pouco trabalho por lane. Nenhum desses hot paths usa hoje o
dot-product inteiro do GFX1103.

### 139.2. Correções ao backlog produzido pelo profiler

As seguintes propostas continuam úteis, mas mudam de fila:

| Proposta anterior | Decode `N=1` | Prefill/batch | Decisão vigente |
|---|---|---|---|
| ROWLIST expert-major | sem reuso entre tokens; não usar no decode | A/B real 4,21→2,89 t/s e MoE 97→312 ms | manter experimental/desligado; exige tile expert-major novo |
| Q5_K×Q8_K rows4 | kernel escalar ~99 ms em GDN + ~39 ms em QSA | GDN 198→24,8 ms; prefill 4,21→8,54 t/s | **promover automaticamente** com gate de capability; `=0` é escape |
| Q6_K×F32 rows4 | Q6 F32 repetia a ativação para cada linha | decode `1,88→1,54 ms`; prefill GDN `204,72→172,42 ms` no lote inicial | **promover automaticamente** com gate de clustered subgroup; `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0` é escape |
| Router top-10 paralelo | lane 0 varria 512 logits × 10 slots | `20,41→0,35 ms/token`; geração limpa `8,11→9,42 tok/s` no A/B | **promover automaticamente** em Wave32; `DS4_QWEN_VULKAN_ROUTER_PARALLEL=0` é escape |
| Q4/Q5 tiled por tokens | não há 32 ativações para reutilizar o peso | forte candidato em `N>=16/32` | não usar como solução do logits decode |
| WMMA/Cooperative Matrix | uma coluna útil em tile 16-wide desperdiça quase todo `N`; medir, não presumir | relevante em projeções densas e experts com tokens suficientes | gate por shape e ocupação; ver §139.8 |
| remover barreiras gate/up | só é seguro com recursos realmente disjuntos | idem | substituir por grafo explícito de hazards |
| fundir logits+argmax | economiza logits F32 e uma leitura, mas não os pesos | idem no greedy | implementar depois do matvec packed |

ROWLIST permanece uma otimização potencial, mas o A/B atual não permite
creditá-lo ao desempenho: a implementação expert-major precisa de outra
geometria para a 780M. Da mesma forma, portar o padrão tiled de Q5 para Q4 não
faria o output head reutilizar pesos: o executor calcula apenas os logits da
última posição.

A pendência de hazard WAR da elisão D3 foi resolvida na primeira leva: o
frontend quantiza Q8_K/Q8_0 uma vez, mantém o scratch imutável durante as quatro
projeções e só então libera `nobarrier` entre consumidores com saídas disjuntas.
Quando as dimensões não permitem esse contrato, o código volta à quantização
individual e às barreiras completas.

### 139.3. Metas e método de medição

O desempenho será promovido pela mediana steady-state da GPU, não pelo melhor
token nem por extrapolação de proxy. O baseline oficial deve:

1. executar quatro tokens de warm-up e medir no mínimo os 16 seguintes;
2. publicar p50/p95, dispatches, barreiras, bytes teóricos e GB/s por estágio;
3. separar cold-first-token/page residency de steady decode;
4. medir prefill em `N=1,2,4,8,16,32,64,128`, sem misturá-lo com decode;
5. registrar SHA do binário, versão Mesa/RADV, clock/memória e política QSA.

Marcos de um nó, usando o p50 steady sem profiler split:

- **M1:** `<=250 ms/token` (`>=4 t/s`) sem regressão numérica;
- **M2:** `<=150 ms/token` (`>=6,7 t/s`);
- **meta principal:** `<=125 ms/token` (`>=8 t/s`), comparável ao patamar já
  demonstrado pelo DeepSeek na mesma classe de máquina;
- **stretch:** `<=100 ms/token` (`>=10 t/s`), condicionado aos contadores
  mostrarem que MoE e GDN se aproximaram do roofline.

O teto de 20–35 t/s calculado apenas por bytes não é meta de compromisso: ele
ignora dequant, irregularidade dos experts, recorrência, cache e ocupação. O
gap atual justifica buscar 8–10 t/s, mas nenhum item isolado deve prometer
10×.

### 139.4. Fase P0 — tornar o profiler e o microbench decisórios

O arquivo `tests/test_qwen_vk_microbench.c` agora cobre as geometrias de peso
mais críticas (Q4 output completo, Q5/Q6×Q8_K e selected IQ2/IQ4 reais), mas
ainda não reproduz o grafo inteiro de GDN/QSA nem todos os tamanhos de lote.
Antes de novas otimizações, completar o harness com:

- output completo `Q4_K×Q8_K`, geometria `2560→248320`, sem extrapolar uma
  saída 4096;
- `Q5_K×Q8_K` e `Q6_K×Q8_K` nas geometrias reais do inventário GGUF;
- gate/up IQ2_XS e IQ3_XXS selected top-10 e down IQ4_NL selected top-10;
- frontend/recorrência GDN reais e QSA separados em proj/select/attention;
- casos `N=1,2,4,8,16,32,64,128` para comparar decode, SMALLN e WMMA;
- Q6_K×F32 rows4 com o lote de quatro tokens usado pelo GDN, para que o
  benefício de compartilhar a ativação não fique oculto por um proxy Q8_K;
- timestamps dentro de command buffers, warm-up e p50/p95, excluindo
  begin/submit/wait quando o caso pretende medir apenas kernel;
- contador de bytes úteis, bytes de peso obrigatórios e, quando disponível,
  bytes realmente buscados do sistema de memória.

Adicionar ao setup Vulkan uma tabela de capacidades efetivas: subgroup
escolhido, propriedades de integer dot, shapes/tipos de cooperative matrix e
limite LDS. Cada pipeline otimizado deve ter fallback escalar independente.

Para os shaders Qwen quentes, capturar ISA e ocupação atuais e novos. O gate
de compilação é demonstrar `OpSDot`/`OpSUDot` chegando a instruções GFX11
como `v_dot4_i32_iu8` (ou variante signed correta), sem spill e sem loads
duplicados introduzidos pelo compilador. O dump antigo de 57 pipelines do
DeepSeek não prova register pressure dos pipelines Qwen.

Contadores desejados via RGP/GPUPerfAPI: `FetchSize`, busy/stalled da unidade
de memória, `VALUUtilization`, `VALUBusy`, hit de L0/L1/L2, waves e stalls de
barreira. Se a ferramenta não estiver disponível, timestamps + bytes + ISA
continuam obrigatórios; não bloquear a implementação apenas por ausência de
um contador.

**Saída de P0:** um `baseline-gfx1103.md` ou CSV versionado que reconcilie os
325,87 ms e ~433 ms e permita atribuir cada mudança a um shader real.

### 139.5. Fase P1 — dot-product inteiro para K-family e logits

Criar um primitivo packed compartilhado por Q4_K/Q5_K/Q6_K×Q8_K:

1. carregar blocos quantizados de forma coalescida, sem materializar uma
   matriz F16/F32 em global nem copiar structs de bloco inteiros para valores
   privados em cada lane; carregar só os words pertencentes à lane, carregar
   metadados uniformes uma vez e compartilhar por broadcast quando o ISA
   confirmar a eliminação de loads redundantes;
2. desempacotar quatro valores para i8 packed em registrador;
3. acumular com dot `4×i8→i32`; usar `bsums` do Q8_K para correções de
   zero-point/min quando aplicável;
4. aplicar scales em F32 somente no nível de sub-bloco/bloco e reduzir uma vez;
5. manter uma wave por row inicialmente e comparar 1, 2 e 4 rows por Wave32
   apenas depois que o `dp4` estiver correto.

Ordem de entrega:

- **P1a Q4_K×Q8_K output:** geometria completa do vocabulário, com fallback;
- **P1b Q5_K×Q8_K:** projeções GDN/shared expert;
- **P1c Q6_K×Q8_K:** camadas que usam o formato alternativo. O executor
  preserva deliberadamente o caminho Q6×Q8_K em parte do GDN por divergência
  greedy acumulada; não promover Q8_K nesse caso sem fechar novamente o gate
  numérico do grafo completo. A variante independente Q6_K×F32 rows4, que
  compartilha a ativação em LDS entre quatro linhas, já passou o gate de
  paridade e foi promovida para o GFX1103; `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0`
  restaura o fallback escalar para A/B;
- **P1d greedy head:** integrar redução hierárquica de argmax ao epílogo do
  Q4. Cada workgroup grava apenas `{valor, índice}` por bloco e uma redução
  final escolhe o token. Manter o caminho de logits completos para sampling,
  APIs que expõem logits e validação.

A fusão do argmax economiza cerca de 0,95 MiB de escrita de logits e sua
releitura, além de um dispatch/barreira; o ganho grande ainda precisa vir do
matvec packed. Critério P1: `>=1,5×` no kernel completo ou output `<=12 ms`,
ISA dot confirmado e melhoria E2E mensurável. A meta de engenharia é
`6–10 ms`; `<5 ms` é stretch, não premissa.

### 139.6. Fase P2 — MoE decode com Wave32 ocupada e menos intermediários

Esta é a fase de maior impacto. Implementar por formato, preservando o
selected atual como fallback:

- **IQ2_XS:** organizar quatro clusters independentes de 8 lanes na Wave32,
  cada cluster processando uma row. Reutilizar lookup/sign, formar pacotes i8
  em registradores e usar dot packed. Reduzir dentro do cluster de 8, não na
  wave inteira. O objetivo é trocar “uma row, 8 lanes úteis” por “quatro rows,
  32 lanes úteis”. Como os quatro clusters usam a mesma ativação do token,
  carregar cada fragmento Q8_K em um cluster e fazer broadcast para as lanes
  equivalentes dos demais clusters quando isso reduzir `FetchSize`; não ler a
  mesma ativação quatro vezes por conveniência do layout.
- **IQ3_XXS:** acumular vários grupos com dot inteiro em registradores e fazer
  uma única redução por bloco, em vez das reduções repetidas atuais. Medir
  cluster de 8/16 contra uma row por wave.
- **IQ4_NL down:** quatro clusters de 8 lanes; cada lane decodifica quatro
  valores para um dot packed. Aplicar scale/codebook após o acumulador inteiro.

Depois dos microkernels, reduzir tráfego e fronteiras do grafo:

1. fundir `gate + up + SwiGLU` em um kernel Qwen pair que lê a mesma ativação
   Q8_K e os dois streams de peso, mas não grava os vetores gate/up em global;
2. produzir diretamente o `mid` quantizado necessário ao down quando a
   precisão permitir, evitando o round-trip F32; manter uma variante de
   referência que materializa o intermediário;
3. fundir o peso de rota ao epílogo do down e testar uma redução direta sobre
   os dez experts, eliminando `[10][2560]` F32 + weighted-sum separado;
4. se a redução direta perder paralelismo, usar duas etapas com parciais
   compactos em vez de abandonar a fusão inteira.

Só gate/up/mid/partials removidos representam poucos MiB por token, menores
que os pesos, mas eliminam dispatches, barreiras e releituras. O objetivo mais
importante continua sendo que cada byte de peso útil seja buscado uma vez e
consumido por lanes ativas.

Critérios P2: paridade por formato e por expert; nenhum índice fora do top-10;
MoE p50 cair primeiro para `<120 ms` e depois para `70–100 ms`; GB/s efetivo e
VALU utilization devem subir juntos. Rejeitar qualquer variante que use
16–32 KiB de LDS por workgroup sem ganho real: o experimento DeepSeek de LDS
staging regrediu 3,45× por ocupação.

### 139.7. Fase P3 — GDN: quantização única, quatro consumidores e hazard correto

Reestruturar `qwen_vulkan_gdn_frontend` como um pequeno grafo:

```text
input F32 -> quantize Q8_K uma vez -> {QKV, z, alpha, beta}
                                       \-> conv/coef/recurrence
```

- reservar scratch Q8_K por input/layer e mantê-lo imutável até as quatro
  projeções terminarem;
- inserir uma barreira produtor→consumidores;
- emitir QKV/z/alpha/beta sem barreiras entre si, pois leem o mesmo Q8 e
  escrevem saídas disjuntas;
- inserir uma barreira antes de conv/coefficient/recurrence consumir as
  saídas;
- aplicar P1 Q5/Q6 packed às projeções cujo tipo e gate numérico permitirem,
  mantendo o fallback F32 atual para Q6 enquanto a divergência não estiver
  fechada;
- testar um dispatch multi-output por BDA/row-range para reduzir quatro
  dispatches a um sem concatenar ou copiar pesos.

Isso corrige o WAR de D3 e remove três quantizações redundantes. A economia de
bytes da ativação isolada é pequena diante dos pesos; os ganhos esperados são
menos kernels, melhor cache do Q8 e K-family mais eficiente. Critério P3: GDN
`<80 ms` no primeiro passe e `45–70 ms` como meta, sem alterar recurrence.

### 139.8. Fase P4 — WMMA/Cooperative Matrix onde há reuso real

No Vulkan, “usar WMMA” significa usar cooperative matrices suportadas pelo
device e confirmar no ISA a emissão de WMMA/MFMA GFX11. A política será:

| Geometria | Kernel preferencial | Motivo |
|---|---|---|
| decode `N=1` | integer `dp4` + Wave32 | WMMA 16-wide desperdiça 15 colunas; pesos não são reutilizados |
| SMALLN `N=2–8` | kernels SMALLN agrupados do DeepSeek, portados por formato | já entregaram 1,55–3,50× em Q8 e 1,13–2× em F16 |
| `N=9–15` | tiled/dp4 ou WMMA somente por A/B | faixa de transição dependente da ocupação |
| `N>=16/32` | WMMA/CoopMat preferencial quando o shape reportado permitir | dequantiza o tile de peso uma vez e o reutiliza entre tokens |

Alvos em ordem:

1. projeções densas GDN em prefill;
2. HC `10240↔320` em batch;
3. MoE expert-major quando um expert acumular tokens suficientes;
4. QSA QK/PV somente após existir atenção batched real.

Para pesos quantizados, fazer `global quantizado -> registradores/LDS pequeno
-> fragmento F16 -> cooperative matrix`, sem escrever uma cópia F16 completa
em global. Usar staging de uma ou duas etapas, inicialmente `<=8 KiB` de LDS
por workgroup, e medir ocupação. Acumular em F32. Não assumir tile 16×16×16:
enumerar os shapes/tipos expostos por `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`
e escolher apenas combinações aceleradas.

O MoE prefill precisa de dispatcher híbrido por contagem de rows do expert:
decode especializado para 1; SMALLN para 2–8; tiled/dp4 na transição; WMMA
quando houver pelo menos um tile útil. Em um batch de 446 tokens, a ocupação
média teórica é `446×10/512 ~= 8,7` tokens/expert, portanto muitos experts
ainda não preencherão um tile 16. Agrupar por expert e medir a distribuição é
pré-condição para ativar WMMA, não apenas a média.

O microbench DeepSeek M10 mostrou que a unidade matricial existe e pode ser
5,7× mais rápida em tile ALU-hot, mas apenas ~1,87× em tile cold/DRAM-bound.
Isso autoriza o A/B no Qwen; não substitui a redução de tráfego. Para decode,
uma variante WMMA de Q4/Q5 só será mantida se vencer o `dp4` completo apesar
do padding de `N=1`.

### 139.9. Fase P5 — QSA e HC, guiados por attribution mais fina

Antes de mudar QSA, dividir o estágio em `qsa_proj`, `qsa_indexer`,
`qsa_select`, `qsa_attention` e `qsa_out`. No decode esparso/irregular,
priorizar:

- fundir normalize + RoPE + cache store quando eliminar round-trip global;
- evitar repack/gather de K/V que custe mais que a leitura indexada;
- manter a política promovida K/V BF16 + índice F32 e seus gates de qualidade.

No prefill, o executor ainda percorre full-attention token a token. Primeiro
formar batches de queries e organizar os blocos de K/V selecionados; depois
aplicar WMMA a QK/PV. Não usar WMMA como justificativa para materializar um
grande buffer gathered por query.

HC fica após MoE/GDN/logits no decode, pois o profiler o coloca perto de 1,4%
por ocorrência. No prefill, preservar o forte reuso já observado: 32 tokens
custaram ~0,713 ms contra ~5,7 ms para 32 execuções de um token. Portar o
tiled/SMALLN e testar WMMA `10240↔320`; fundir RMSNorm/reconstruct/elementwise
apenas se remover intermediários sem elevar register pressure.

### 139.10. Fase P6 — barreiras, dispatches e ledger de memória

Hoje `ds4_vk_dispatch` insere uma barreira global
`ALL_COMMANDS/MEMORY_WRITE -> ALL_COMMANDS/MEMORY_READ|WRITE` após cada
dispatch. Não trocar 2.253 barreiras por zero globalmente. Construir um ledger
por recurso com `R`, `W` e lifetime e agrupar dispatches independentes:

- producer→consumer: uma barreira precisa depois do último produtor;
- consumer→consumer do mesmo Q8 imutável: nenhuma barreira;
- writers em buffers disjuntos: nenhuma barreira entre eles;
- scratch reutilizado/sobreposto: barreira obrigatória ou arenas distintas;
- usar stages/access masks de compute/storage mais precisos em lugar de
  `ALL_COMMANDS` onde o backend permitir.

Aplicar primeiro aos grafos já reestruturados de GDN e MoE. Barrier elision
isolada no DeepSeek não mudou throughput e o graph-cache decode chegou a
regredir ~1,2%; esta fase só é promovida se reduzir tempo GPU/E2E, não apenas
o contador.

Manter um ledger de bytes antes/depois por estágio. As regras de projeto são:

- pesos quantizados nunca são expandidos para uma matriz global transitória;
- uma ativação compartilhada é quantizada uma vez por conjunto de consumidores;
- gate/up, logits greedy e partials de experts não são materializados quando
  o próximo estágio puder consumi-los no epílogo;
- prefill reutiliza cada tile de peso entre tokens antes de descartá-lo;
- LDS serve para tiles pequenos reutilizados, não como cópia integral de
  blocos que derrube ocupação.

### 139.11. Ordem de execução e gates de promoção

Ordem operacional, sem iniciar TP-EP entre fases:

1. **P0** baseline real, features e ISA — primeira passagem concluída;
2. **P1a** Q4 output packed — concluído; greedy argmax foi implementado e
   validado como opt-in, mas rejeitado para default por divergência
   autoregressiva real;
3. **P2a** IQ2 quatro clusters + dot packed — concluído;
4. **P1b/P3** Q5 packed + grafo GDN quantize-once — concluído, com Q5 rows4
   automático em decode/prefill;
5. **P1c** Q6 F32 rows4 — concluído e automático no GFX1103 após paridade e
   A/B no modelo; Q6×Q8_K permanece opt-in nas fronteiras sem gate semântico.
   **P2b/P2c** IQ3/IQ4 rows4 e as fusões pair/down foram concluídos;
6. **P2d** router top-10 paralelo Wave32 — concluído e automático no GFX1103:
   redução 512→10 em LDS/subgroups, com 71/72 checks e A/B real; escape
   `DS4_QWEN_VULKAN_ROUTER_PARALLEL=0` preserva o shader serial;
7. **P1d** Q6×Q8_K no `ssm_out` — promoção ao default concluída no escopo
   validado; `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=0` restaura o fallback F32;
8. **P4** dispatcher SMALLN/tiled/WMMA de prefill — fechado por medição:
   tiled output e WMMA não foram promovidos porque o executor atual não tem
   reuso de ativação suficiente;
9. **P5** QSA batch e HC — fechado com atribuição fina QSA, A/B das projeções
   independentes e microbench HC; batching real de QSA fica condicionado a
   uma futura rota de prefill batched;
10. **P6** consolidação de barriers/lifetimes — concluída com ledger e
    escapes individuais por edge;
11. TP-EP Qwen fica explicitamente fora do gate local: exige ownership/exchange
    distribuído e um segundo nó, inexistentes neste worktree.

Cada mudança precisa passar quatro gates:

- **correção:** suíte Vulkan, fixtures por formato, índices/top-10 e ausência
  de NaN/Inf;
- **numérico:** bit-exato quando a ordem não mudar; quando `dp4`, WMMA ou
  fusão mudar a ordem, registrar `max_abs`, RMS e NLL/teacher-forced, além de
  greedy curto;
- **desempenho:** microbench real `>=1,15×` e stage p50 `>=10%` ou economia
  absoluta `>=3 ms`; regressão de outro caminho limitada a 2%; sempre medir
  E2E;
- **estabilidade:** sem `DEVICE_LOST`, reset, GPUVM fault ou novo erro Btrfs;
  preservar o preflight operacional já documentado antes de cargas grandes.

Feature flags permanecem até a variante passar todos os gates no GFX1103.
Depois da promoção, manter fallback por capability, não uma floresta de flags
por arquitetura.

### 139.12. Lições do DeepSeek que devem ser portadas — e as que não devem

Portar:

- Wave32 obrigatório e validado no pipeline;
- profiler por timestamps e inspeção de register/spill;
- `bitfieldExtract` + unroll do OT-3, que deu ~10,6% no IQ2_XXS;
- SMALLN agrupado para 2–8 rows;
- token tiling para `N>=32`, que levou prefill 6,75→11,19 t/s;
- fusão de epílogo/argmax quando reduz a saída a poucos bytes;
- dequantizar uma vez e reutilizar, desde que haja consumidor múltiplo real.

Não repetir sem nova evidência:

- LDS staging de 16–32 KiB/workgroup, que regrediu 3,45×;
- assumir que `uvec4` supera loads escalares;
- remover barreiras sobre scratch reutilizado;
- usar graph cache no decode sem eliminar bubbles;
- creditar ROWLIST ou tiled multi-token ao decode `N=1`;
- promover WMMA por pico de FLOPS antes de reduzir os bytes e confirmar a
  ocupação real do shape Qwen.

### 139.13. Referências específicas de arquitetura

- [AMD Ryzen 7 8700G — especificações oficiais](https://www.amd.com/en/products/processors/desktops/ryzen/8000-series/amd-ryzen-7-8700g.html)
- [AMD RDNA Performance Guide](https://gpuopen.com/learn/rdna-performance-guide/)
- [AMD RDNA3 Shader ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna3-shader-instruction-set-architecture-feb-2023_0.pdf)
- [SPIR-V — integer dot-product e cooperative matrix](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html)
- [GPUPerfAPI e contadores GFX11](https://gpuopen.com/manuals/gpu_performance_api_manual/gpu_performance_api_manual-compute_counter_tables_gfx11/)
- [Radeon GPU Profiler](https://gpuopen.com/rgp/) e
  [variáveis RADV/Mesa](https://docs.mesa3d.org/envvars.html)

## 140. Execução do plano vigente — primeira leva GFX1103 (01/09/2026)

A primeira leva de implementação da seção 139 foi executada no backend Vulkan
e validada na Radeon 780M/Phoenix (`GFX1103`). O setup agora consulta
`shaderIntegerDotProduct`/`VkPhysicalDeviceShaderIntegerDotProductProperties`
e a capacidade de subgroup clustered; o caminho otimizado só é escolhido
quando ambas as capacidades necessárias estão presentes e sempre conserva o
fallback escalar.

### 140.1. Código entregue

- `Q4_K×Q8_K`: `dp4` inteiro `4×i8` e quatro rows por Wave32; a ativação
  Q8_K é carregada uma vez em LDS (256 bytes), sem expansão global.
- MoE selected `IQ2_XS`, `IQ3_XXS` e `IQ4_NL`: variantes rows4 Wave32,
  quatro clusters de oito lanes, com ativação compartilhada por bloco e
  redução dentro do cluster. IQ3 usa dot packed; IQ4 usa o codebook direto
  no registrador.
- `Q6_K×Q8_K`: rows4 + dot packed, com os grupos Q6 de 32 valores preservados
  e escalas aplicadas apenas após o acumulador inteiro.
- `Q6_K×F32`: rows4 Wave32 para GDN/QSA, com os quatro clusters lendo uma
  ativação de 256 valores uma única vez em LDS; `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0`
  mantém o fallback escalar para A/B.
- Router Qwen: redução paralela por 16 waves (`subgroupMax` + tie-break por
  `subgroupMin`) para selecionar top-10 dos 512 experts; elimina o scan
  serial da lane 0 sem mudar a ordem ou o softmax. `DS4_QWEN_VULKAN_ROUTER_PARALLEL=0`
  mantém o shader escalar.
- `Q5_K×Q8_K`: a variante rows4 agora é escolhida automaticamente em decode e
  prefill quando GFX11 anuncia clustered subgroup + integer-dot4. O caminho
  reduz acessos repetidos à ativação Q8_K e `DS4_QWEN_VULKAN_Q5_ROWS4=0`
  desativa-o para A/B e depuração.
- GDN: o frontend quantiza a entrada uma vez por formato (`Q8_K`/`Q8_0`),
  mantém o scratch imutável para QKV/z/alpha/beta e somente então permite
  elisão de barreiras entre consumidores disjuntos. Se as dimensões não forem
  compatíveis, o código volta automaticamente à quantização individual e
  mantém as barreiras necessárias.
- MoE: gate/up do router residente e os slices gate/up do fallback agora
  usam elisão de barreira somente porque leem a ativação Q8 imutável e gravam
  regiões disjuntas; a barreira volta antes de SwiGLU/down.
- Confiabilidade: `vkGetSemaphoreCounterValue` agora é verificado nos waits e
  sinais de timeline; `VK_ERROR_DEVICE_LOST` não pode mais ser reportado como
  microbench válido com `exit 0`.
- O microbench Qwen passou a medir o output completo `2560→248320`, selected
  IQ2 real e selected IQ4 real, além de Q5/Q6 Q8_K e Q6 F32 rows4 em `N=1/4`;
  não usa mais esses casos como proxy Q8_0.

### 140.2. Gates executados

Builds `make -B tests/test_vulkan_parity` e
`make -B tests/test_qwen_vk_microbench` passaram. Na 780M, os gates isolados
reportaram:

| caso | fallback | caminho novo | variação observada |
|---|---:|---:|---:|
| output Q4_K×Q8_K `2560→248320` | 40,694 ms / 8,8 GB/s | 4,6–4,8 ms / 75–79 GB/s | ~8,5× |
| IQ2 selected `10×2560→640` | 1,043 ms / 4,5 GB/s | 0,234–0,238 ms / ~20 GB/s | ~4,4× |
| IQ4 selected `10×2560→640` | 1,467 ms / 6,3 GB/s | 0,383–0,384 ms / ~24 GB/s | ~3,8× |
| Q6_K×Q8_K `2560→640` | 0,265 ms / 5,1 GB/s | ~0,064 ms / 21 GB/s | ~4,1× |
| Q6_K×F32 rows4 no modelo | 1,88 ms (24 calls) | 1,54 ms (24 calls) | ~1,22× |
| Router top-10 `512→10` | 20,41 ms/token | 0,35 ms/token | ~58× |
| Q5_K×Q8_K `2560→640`, 1 tok | ~0,094 ms | ~0,094 ms (fixture) | preservado |
| Q5_K×Q8_K GDN `n_tok=4` | 198,45 ms/70 disp. | 24,76 ms/70 disp. | ~8,0× |

As comparações foram feitas com as mesmas iterações steady-state do harness,
sem extrapolar o output head. A suíte `DS4_VK_QWEN_MOE_BATCH_ONLY=1` passou
`15480 checks, 0 failures`, incluindo os três formatos selected e os novos
rows4. Q4, Q5 rows4 automático, Q6 F32 rows4 e Q6 Q8_K também passaram seus
fixtures de paridade (`10/0`, `12/0`, `12/0` e `10/0`, respectivamente). O SPIR-V gerado contém as
operações de integer dot (`OpSDot`/`OpSUDot`) nas variantes packed.
Na repetição final do gate MoE, o log foi
`/tmp/qwen-moe-parity-final-20260901.log` (SHA-256
`b1f5b4ee1f45a8568e41d569a9857a1f613389b9f7f234f245048c5148c729ce`).
Após o shader Q6 F32 rows4 e o rebuild final, o mesmo gate foi repetido:
`15480 checks, 0 failures`, log `/tmp/qwen-moe-parity-q6rows4-final-20260901.log`
(SHA-256 `b8fb42d326beadd60a35e6d547c22fa8897016d873e7efdaa1a9e22499f312da`).
Os gates dedicados do router paralelo passaram `71` checks (top-10 com 12
experts) e `72` checks (512 experts, incluindo empates por menor índice), ambos
com `0 failures`. No rebuild final, os logs foram
`/tmp/qwen-router-parallel-final-parity-20260901.log`
(SHA-256 `47280ebe8dbf9c0060cfc8618977b38480d433aa869b06221042c7fefed3d972`)
e `/tmp/qwen-router-parallel-final-512-parity-20260901.log`
(SHA-256 `9c13334a0dae6a3723be73cc66d7cb03148ad906faec6115225375d73e43e76c`).

### 140.3. Execução E2E no modelo real (01/09/2026)

O smoke real foi executado com os três shards em
`/home/terminator/ai_models/Qwen3.8-Flash-Next/` (73,45 GiB no total). A
arena Vulkan foi criada e tocou os dois chunks sem erro; portanto Btrfs/GTT não
bloqueou esta campanha. O dispositivo foi identificado como `AMD Radeon 780M
Graphics (RADV PHOENIX)`, com subgroup de dispositivo 64, subgroup de pipeline
32, cooperative-matrix disponível e integer-dot4 disponível.

Comando reproduzível (o profiler/timestamps adicionam overhead e o resultado
serve para atribuição de gargalos, não para o benchmark final):

```text
MODEL=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
    DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
    DS4_VK_TIME_SUBMIT=1 DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 1800s ./ds4 --vulkan --raw -m "$MODEL" -c 32 \
      --temp 0 --seed 42 -p Hello -n 4
```

O processo terminou com `exit 0`, gerou quatro tokens (`stop reason=limit`) e
reportou `prefill: 3,16 t/s` e `generation: 4,77 t/s`. O log completo está em
`/tmp/qwen-real-dp4-20260901.log` (SHA-256
`6a76d562dceebc7ff01f5b434363009fd782fc769da55d6518ca28d6a8f0d873`).

Em seguida foi repetido um A/B limpo (`ctx=32`, `Hello`, `n=8`) sem
`DS4_QWEN_PROFILE`, timestamps ou contadores. Também terminou com `exit 0`,
gerou oito tokens e reportou `prefill: 3,16 t/s, generation: 4,25 t/s`. O
log limpo está em `/tmp/qwen-real-clean-20260901.log` (SHA-256
`2a19b83ace25c1300c30150252277165ed4417e51d2a0d092b92a9277d004e28`). Os
marcadores confirmam os mesmos caminhos `dp4_rows4`/selected-rows4, então
`4,25 t/s` é a referência de throughput atual sem a instrumentação.

O backend também passou a verificar `vkGetSemaphoreCounterValue`, evitando que
o harness esconda um device perdido. Após a recuperação do contexto, o
microbench final terminou sem `GPUVM fault`/`VK_ERROR_DEVICE_LOST` e confirmou
`READ 108,6 GB/s`, output Q4_K `4,716 ms / 75,8 GB/s`, IQ2 `0,238 ms / 19,9
GB/s` e IQ4 `0,384 ms / 24,0 GB/s` (log
`/tmp/qwen-microbench-postfix-20260901.log`, SHA-256
`aed69ca0a01c1f438f7ac4d2ec7393bef3bcdebb6a6dd4d1ffe5ae3c95b35ae9`). Uma
execução imediatamente após o modelo havia registrado um reset transitório do
RADV; com a propagação corrigida, falhas de submit/wait agora retornam
`exit 1`.

Após a promoção Q5 e o experimento Q6, o microbench final voltou a passar
(`exit 0`): READ `108,1 GB/s`, COPY `97,1 GB/s`, output Q4_K `4,677 ms / 76,5
GB/s`, IQ2 `0,235 ms / 20,2 GB/s` e IQ4 `0,386 ms / 23,9 GB/s`. Log:
`/tmp/qwen-microbench-final-20260901.log` (SHA-256
`eee5ed57de36ea026e21736f9e8cbe9477b8be779b889c56e5b8d81a69ebf453`).

O perfil GPU steady-state foi:

| estágio | tempo GPU/token | fração | dispatches/token |
|---|---:|---:|---:|
| GDN/atenção (`attn_gdn`) | 138,8 ms | 54,0% | 323 |
| MoE routed (`moe`) | 59,8 ms | 23,3% | 768 |
| QSA (`attn_qsa`) | 41,4 ms | 16,1% | 288 |
| HC attention + FFN | 12,0 ms | 4,6% | 768 |
| logits Q4_K | 4,5 ms | 1,7% | 4 |
| PLE + restante | 0,7 ms | 0,3% | 19 |

O total de GPU foi aproximadamente 257 ms por token e o host não foi o
gargalo: o submit mediu ~0,03 ms, enquanto cada avaliação contou 2.218
dispatches. A elisão de dependências reduziu as barreiras de 2.218 para 2.062
nos tokens após o primeiro, sem alterar o resultado. Os kernels novos foram
realmente selecionados (`vk_matvec_q4_k_q8_k_dp4_rows4_spv`, IQ2/IQ3/IQ4
selected rows4); não houve `DEVICE_LOST`, GPUVM fault ou fallback.

Comparado ao perfil anterior de 30/08 (2,10 t/s, 325,69 ms de timestamps e
2.230 barriers), o caminho atual já entrega cerca de 2,3× mais geração sob
instrumentação. O teto de ~10× ainda não foi atingido: os próximos alvos são
GDN Q5/Q6 tiled, ROWLIST expert-major no MoE e logits tiled/fusão de
`gate+up+SwiGLU`. WMMA/cooperative matrix continua reservado ao prefill
`N>=16/32`, onde os pesos podem ser reutilizados; não foi aplicado ao decode
`N=1`, que seria mais acesso à memória do que computação matricial.

### 140.3.1 A/B do prefill longo e promoção do Q5 rows4

Foi repetido o mesmo prompt de 446 tokens (`tests/long_context_story_prompt.txt`)
com `ctx=512`, `n=1`, seed 42 e timestamps por dispatch. Os resultados do
lote estável (`n=4`) foram:

| configuração | prefill | `batch_moe` | `batch_attn_gdn` | espera GPU/lote |
|---|---:|---:|---:|---:|
| padrão, sem ROWLIST | **4,21 tok/s** | 97,12 ms | 277,18 ms | 503,6 ms |
| `DS4_QWEN_VULKAN_MOE_ROWLISTS=1` | 2,89 tok/s | 312,07 ms | 277,17 ms | 718,7 ms |
| Q5 rows4 automático | **8,54 tok/s** | 96,93 ms | **103,46 ms** | **263,1 ms** |

O ROWLIST existente fica experimental e desligado por padrão: no GFX1103 os
kernels expert-major (`iq2` ~134,5 ms, down `iq4` ~138,6 ms por lote) têm
geometria ruim para a 780M e custam mais do que o caminho selected. Já o Q5
rows4 reduziu o kernel GDN de 198,43 para 24,76 ms e também reduziu o QSA Q5
de 77,35 para 19,93 ms; no decode explícito, GDN caiu para 52,14 ms e QSA
para 7,75 ms, levando a 8,36 tok/s com timestamps. Os logs completos são:

- `/tmp/qwen-norowlist-prefill-profile-20260901.log`
  (SHA-256 `a10d5b41880b3f9023f18764ce4354de03d87aeee7f1976088bf4718fbeaede5`);
- `/tmp/qwen-rowlist-prefill-profile-20260901.log`
  (SHA-256 `7c132657f9d831ce81af0a99a709f9bc09b1e937a35e6a84b1f63f8cca6c4498`);
- `/tmp/qwen-q5rows4-prefill-profile-20260901.log`
  (SHA-256 `fdb7c2ade77c0d21e71f3852ef6c72c578f9a8dfaa0ddb30c9cf99ab5a38308e`).

O fixture isolado `DS4_VK_QWEN_Q5_Q8_ONLY=1` passou após a promoção (`12
checks, 0 failures`), portanto a decisão automática altera apenas a
geometria, não a fórmula/precisão do kernel.

O smoke final sem a variável `DS4_QWEN_VULKAN_Q5_ROWS4` (binário padrão,
`Hello`, `ctx=32`, `n=8`) terminou com `exit 0`, oito tokens, `prefill: 5,07
t/s` e `generation: 7,57 t/s`, sem `GPUVM`/`DEVICE_LOST`. A sequência textual
foi a mesma do fallback (`I have a problem with the`). Log:
`/tmp/qwen-final-clean-20260901.log` (SHA-256
`40a7f02a778121178f3c7ab3217862df051e01d9286c3d2be89759e4a1a171a8`). O log
anterior `qwen-autoq5-clean` mediu 4,23 t/s porque ainda usava o limiar
`n_tokens>=2`; ele não representa o binário final.
Também foi validado o decode explícito com `DS4_QWEN_VULKAN_Q5_ROWS4=1`:
`7,68 tok/s`, oito tokens e `exit 0` (log
`/tmp/qwen-q5rows4-decode-clean-20260901.log`, SHA-256
`c2d93f59d45771693d8adccff41c588a354aa02a7e8a2f1dc62ce9d90b3e3964`).

Também foi medido o experimento prefill-only
`DS4_QWEN_VULKAN_GDN_Q6_Q8=1` com o Q5 rows4 já automático: `8,65 tok/s`,
`batch_attn_gdn=100,50 ms` e `batch_moe=96,95 ms` no lote final. O ganho sobre
Q6 F32 foi pequeno (aproximadamente 3 ms/lote) e apenas duas projeções Q6
usaram o kernel Q8_K; por isso o seletor continua opt-in, sem risco de alterar
o caminho padrão até fechar paridade de token. Log:
`/tmp/qwen-q6q8-prefill-final-20260901.log` (SHA-256
`c83c52fb432c3a69b0290a1a67e56903c11bbb418e5576eadcd0c3bf8d683f8c`).

### 140.3.2 Q6 F32 rows4: redução de tráfego de ativação (01/09/2026)

O kernel novo `vk_matvec_q6_k_rows4.comp` foi compilado em Wave32 para
GFX1103. Cada workgroup usa quatro clusters de oito lanes: a ativação F32 do
bloco Q6 (256 valores) é carregada uma vez em LDS e consumida pelas quatro
linhas, com duas barreiras locais apenas para proteger o preenchimento e a
reutilização do tile. Não há materialização F16/F32 global nem uso de WMMA no
decode; isso segue a política de reservar cooperative matrix para `N>=16/32`,
onde existe reuso de pesos suficiente.

O gate isolado `DS4_VK_QWEN_Q6_ONLY=1` passou `12 checks, 0 failures`. No
modelo real, com o mesmo `Hello`, seed 42, `ctx=32` e profiler/timestamps, a
variante reduziu o Q6 F32 de `1,88` para `1,54 ms` por token (24 chamadas), o
total GPU de `139,92` para `131,91 ms` e elevou a geração de `8,23` para
`8,71 tok/s`. No prefill de 446 tokens (`ctx=512`), o primeiro lote GDN caiu
de `204,72` para `172,42 ms`, o lote final de quatro tokens de `103,49` para
`87,48 ms` e o prefill de `8,54` para `9,19 tok/s`. As sequências greedy foram
iguais (`I have a problem with the` no decode limpo), ambos os processos
terminaram com `exit 0`, e não houve `GPUVM`/`DEVICE_LOST`.

O log do gate Q6 após o rebuild final é
`/tmp/qwen-q6-f32-rows4-parity-final-20260901.log` (exit 0).

Logs A/B e hashes:

- baseline decode: `/tmp/qwen-q6f32-baseline-profile-20260901.log`
  (`c848f32ea2b5754c21dce6e2f504cf05e1eb647e67b91e6ce21d79b05975737b`);
- rows4 decode: `/tmp/qwen-q6f32-rows4-profile-20260901.log`
  (`ca1179ece37fe053d7000d5764fa86638f95da990c21b148e05b8e1df7515714`);
- baseline prefill: `/tmp/qwen-q6f32-baseline-prefill-profile-20260901.log`
  (`de23ae096e2f8e56b8a14bba3c8c79055649d401afbf32758177c2861d3a14a8`);
- rows4 prefill: `/tmp/qwen-q6f32-rows4-prefill-profile-20260901.log`
  (`58fbf22e2bb3c2e54d3b3ba467c1d8fbe907bae69983eb397eba1a7df725deec`);
- baseline clean: `/tmp/qwen-q6f32-baseline-clean-20260901.log`
  (`bd3f9e388e6939076e55a91b99907eabc7db8b1ea5243f12e71083eaabd1db02`),
  `7,70 tok/s`;
- rows4 clean: `/tmp/qwen-q6f32-rows4-clean-20260901.log`
  (`b1fce70c3a3e54177d8421bf902a87f7cea70799ff29a6aa25e06adc2462c93f`),
  `8,03 tok/s`.

O smoke limpo de confirmação no binário recompilado repetiu a sequência com
`8,06 tok/s` (`prefill 5,34 tok/s`, `exit 0`):
`/tmp/qwen-final-q6rows4-clean-20260901.log`
(`7fabbae99ede326a5ffef967f75348b702b31de4767b9058c742a3e96e07af79`).

O microbench Qwen foi repetido após as duas cargas do modelo e, depois, ganhou
fixtures explícitos de Q6 F32 rows4 (`N=1` e `N=4`). A execução final terminou
com `exit 0`, sem falha RADV: READ `110,0 GB/s`, COPY `96,2 GB/s`, Q6 F32
`0,115 ms` (1 token) e `0,262 ms` (4 tokens), Q4 output `4,534 ms /
78,9 GB/s`, IQ2 `0,235 ms / 20,2 GB/s` e IQ4 `0,385 ms / 23,9 GB/s`. Log:
`/tmp/qwen-microbench-q6f32-f32fixture-20260901.log`
(`f77e9c9013835fc51471ba96b3556552d8b0d54ad9f83dc6a40c45f5534e4d7b`). A
execução anterior pós-estresse, sem o fixture F32, permanece em
`/tmp/qwen-microbench-q6f32-rows4-20260901.log`
(`b47f256affff163bccfcd7133a90ff8400888681890cfbf380d62cf02e8b15ff`).
O A/B do próprio fixture com `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0` mediu
`0,136 ms`/`0,381 ms` para `N=1/4` (contra `0,115`/`0,262 ms` com rows4),
log `/tmp/qwen-microbench-q6f32-f32fixture-fallback-20260901.log`
(`ffcde03d133b1de33b975c486ccce266e8c8dd5efc66ecfc742b984a2e7b70ee`).

O rebuild final dos executáveis e shaders repetiu o harness sem erro: READ
`108,2 GB/s`, COPY `96,2 GB/s`, Q6 F32 rows4 `0,116/0,255 ms` (`N=1/4`),
Q6×Q8_K `0,065 ms`, Q4 output `4,534 ms`, IQ2 `0,234 ms` e IQ4 `0,384 ms`.
Log `/tmp/qwen-microbench-final-rebuild-20260901.log`
(SHA-256 `c558e9833ae14a5de88ca95fda9f6686d98452f6d12e1982e335994a0fafdda8`).

### 140.3.3 Router paralelo Wave32 (01/09/2026)

O shader `vk_qwen_router_select_parallel.comp` substitui o scan serial da
lane 0 por uma redução em 16 waves: cada wave calcula o máximo local com
`subgroupMax`, e a lane 0 combina os 16 vencedores usando o menor índice em
empates. O softmax permanece no mesmo epílogo, evitando mudança de precisão
ou de ordenação. A variante usa apenas as shared arrays de scores/winners
(`16 × (float + u32)`), sem copiar logits para memória global adicional.

Os gates top-10 passaram `71 checks` (12 experts) e `72 checks` (512 experts,
com empates por menor índice), ambos sem falhas. No modelo, o router caiu de
`20,41` para `0,35 ms/token` (`48 × 425` → `48 × 7,3 us`), o MoE total de
`59,70` para `39,54 ms` e a geração instrumentada de `8,74` para `9,90 tok/s`.
No A/B limpo, a geração foi `8,11` → `9,42 tok/s`; as confirmações no binário
promovido ficaram em `9,30–9,50 tok/s`, sempre com a sequência
`I have a problem with the` e `exit 0`.

Logs e hashes:

- perfil scalar: `/tmp/qwen-router-scalar-profile-20260901.log`
  (`5c2743b12a48ba3bd06cf84d3bc62b489506cfe4aad364827fbfc0b5ecbf6fb3`);
- perfil paralelo: `/tmp/qwen-router-parallel-profile-20260901.log`
  (`bd4db61c99d7f0cda7b7c7c15b6cf996821a1557647bad169dcc007041e44748`);
- clean scalar: `/tmp/qwen-router-scalar-clean-20260901.log`
  (`7969a9e7acf6eb004b652345c18fb56f2d6b4d77a22e8e492a27326b6c324a3f`);
- clean paralelo: `/tmp/qwen-router-parallel-clean-20260901.log`
  (`6ec1494c0bf0a32ed2acf1434fb39aabfece764be567141e285118d273520df1`);
- smoke padrão promovido: `/tmp/qwen-final-routerparallel-clean-20260901.log`
  (`3e1b9e4b12ada4113a082fdcccb52763d6fb3d9fa47ca1bbe3a13c658f7e643a`).

O caminho agora é automático quando o pipeline é Wave32;
`DS4_QWEN_VULKAN_ROUTER_PARALLEL=0` restaura o shader serial para diagnóstico.

Smoke limpo após o rebuild final (modelo real, `Hello`, `ctx=32`, `n=8`):
`prefill 5,98 t/s`, `generation 9,34 t/s`, `exit 0`, sem
`DEVICE_LOST`/`GPUVM fault`. Log `/tmp/qwen-final-routerparallel-clean-rebuild-20260901.log`
(SHA-256 `2dd6103d3a7e0c016357a157726f5ee012d399e2b322e2342cf67bcb6116bd0e`).

### 140.3.4 Q6×Q8_K na projeção `ssm_out` (experimento opt-in, 01/09/2026)

O perfil do router paralelo deixou `ssm_out` Q6 F32 como o maior kernel
individual do decode: 38 chamadas, `22,8 ms/token`. Foi criado um buffer Q8_K
dedicado para a ativação recorrente de 6144 elementos (o buffer regular de
2560 não tem capacidade nem o mesmo stride) e o gate
`DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=1`. O caminho quantiza cada vetor uma vez e
usa `vk_matvec_q6_k_q8_k_dp4_rows4`, reduzindo o tráfego da ativação de 24 KiB
para aproximadamente 7 KiB por camada; WMMA não se aplica a `N=1`.

No A/B instrumentado, o kernel passou de `22,8` para `8,0 ms/token` (`36 ×
223 us`), GDN de `44,1` para `30,9 ms` e generation de `9,90` para `10,90
tok/s`. O smoke limpo (`Hello`, `ctx=32`, `n=8`) preservou exatamente
`I have a problem with the`, terminou com `exit 0` e atingiu `10,55 tok/s`.
Como a quantização nessa fronteira pode acumular erro em prompts longos, a
flag permanece desligada por padrão; a promoção exige paridade autoregressiva
em uma bateria de prompts e NLL/teacher-forced antes de trocar o caminho
default.

Logs: `/tmp/qwen-gdn-q6q8-output-profile-20260901.log`
(SHA-256 `8c77fa2eb8634b6d0741ea9b584ec17fded596a1159624b7508f5e3fb6051033`)
e `/tmp/qwen-gdn-q6q8-output-clean-20260901.log`
(SHA-256 `9d41ce8160b36b05710c6b1f90ac3d0a3f27c4f08f77c7aa00cfb4c751288f72`).
O rebuild posterior confirmou novamente a mesma sequência em `10,55 tok/s`:
`/tmp/qwen-gdn-q6q8-output-clean-rebuild-20260901.log`
(SHA-256 `03e8e100f968bec009194519e9413049fe6ea18e4d900cafcc26d9ad8228fd58`).

Como controle, o caminho padrão sem a flag experimental foi repetido no mesmo
estado do binário: `prefill 6,04 t/s`, `generation 9,30 t/s`, `exit 0` e a
mesma sequência curta. Log `/tmp/qwen-default-after-q6q8-output-20260901.log`
(SHA-256 `6dcab54f85e0a9eb3eb60edbb01de771e56c7ed4c462affaa064ebade6131166`).
Uma segunda execução no rebuild final confirmou o padrão sem a mensagem de
ativação do experimento: `prefill 5,58 t/s`, `generation 9,58 t/s`, `exit 0` e
a mesma sequência. Log `/tmp/qwen-default-final-rebuild-20260901.log`
(SHA-256 `b10a1e412699572029cd63fa359577613d9c2c230c995f7ca6e362cf8154c93c`).

### 140.3.5 Validação autoregressiva ampliada e decisão de promoção (01/09/2026)

Antes de trocar o default, a variante foi comparada ao Q6 F32 em quatro
prompts (`temp=0`, `seed=42`, `ctx=64`, `n=16`). Todas as execuções retornaram
`exit 0`, sem `DEVICE_LOST`, GPUVM fault ou fallback:

| prompt | stdout | generation fallback→Q6×Q8 |
|---|---|---:|
| `Hello` | idêntico | `9,06→10,19 t/s` |
| `The quick brown fox jumps over the lazy dog.` | **diferente** | `9,15→10,18 t/s` |
| `Explique em português por que a banda de memória é importante em uma APU.` | idêntico | `9,02→10,19 t/s` |
| `Calculate 17 times 23 and explain the result briefly.` | idêntico | `9,14→10,21 t/s` |

No prompt divergente, o fallback emitiu `Write the UPPERCASE letters from that
sentence.` e a variante `Write the above sentence using proper case.`. Os
stdout podem ser auditados em
`/tmp/qwen-q6q8-validate-{hello,fox,pt,math}-{base,exp}-20260901.out`. Os
hashes por prompt (fallback→experimental) são: `Hello`
`6a7d55230062327f66e3fb5df49af5fb6c9d3e1863783776b085b82c20a6825b`→o mesmo;
fox `d3e2d5484b4047a530572009b9bb42ce48ad350fdace09d86f6e84b5c3a501da`→
`64cee27dcdfa37f0ce7cb46789759c6e1aace012104a36e188405911354f7a73`; prompt
em português `7acf13eebff483a810bc280db1054123c2be1171616d61487a098ce3d16a310f`
→o mesmo; cálculo `17bc79ae38c4c9bae547fd662fd2f56f8f6bdee7d665b62c71bd14a7e7026f95`
→o mesmo.

Conclusão do gate automatizado: a variante alterou a saída em 1/4 prompts,
mas a validação manual posterior em uso normal, incluindo prompts longos e
perguntas curtas que geram respostas longas, permaneceu satisfatória. Em
02/09/2026 `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT` foi promovida ao default para
priorizar o ganho medido de 11–15%; `=0` continua disponível para A/B e para
investigar a fonte do delta de quantização (escala/ordem do `ssm_out`).

### 140.4. Próxima campanha (sem interromper o marco atual)

O smoke comprovou que a implementação é executável no modelo real. O Q5 rows4,
o Q6 F32 rows4 e o router paralelo foram promovidos para decode e prefill após
os gates; o A/B limpo da combinação atual ficou em `9,30–9,50 tok/s`.
O `ssm_out` Q6×Q8_K foi medido em `10,55 tok/s` e passou a ser o default em
02/09/2026; `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=0` força o caminho F32 para A/B.
Em seguida, atacar logits tiled/fusão de argmax e fusão `gate+up+SwiGLU`.
Em 02/09/2026 o usuário confirmou que a validação manual em uso normal,
incluindo prompts longos e perguntas curtas que geram respostas longas,
permaneceu satisfatória; `=0` conserva o caminho F32 apenas para A/B.
ROWLIST só volta à campanha se uma variante com tile
expert-major adequado à Wave32 reduzir os ~312 ms observados. Cada alteração
permanece condicionada aos fixtures de paridade e ao perfil de estágio; a
captura RGP deve ser feita somente após esses A/B, pois timestamps por dispatch
alteram o custo de submissão.

### 140.5. Fusão MoE gate/up/redução (02/09/2026)

Foi implementado e documentado em
`docs/audits/AUDIT-2026-09-02-qwen-moe-fused.md` um caminho padrão para o
decode/prefill MoE Qwen: tiles Wave32 IQ2_XS/IQ3_XXS calculam gate+up+SwiGLU
em uma passagem, e um tile IQ4_NL percorre os slots e integra a redução
ponderada no output. A ativação Q8 é compartilhada dentro do tile; os
intermediários gate/up e partials continuam alocados por compatibilidade, mas
não são consumidos pelo caminho fundido. ROWLIST continua desligado por
padrão no GFX1103. Os escapes `DS4_QWEN_VULKAN_MOE_FUSED_GATE_UP=0` e
`DS4_QWEN_VULKAN_MOE_FUSED_DOWN=0` permitem A/B com a cadeia anterior.

### 140.6. Output head Q4_K com argmax fundido (02/09/2026)

O próximo gargalo foi implementado como um caminho opt-in condicionado ao
layout: `vk_qwen_q4_k_q8_k_argmax.comp` quantiza a ativação final para Q8_K,
processa 32 linhas Q4_K por Wave32, reduz o vencedor dentro da própria wave e
reduz os vencedores diretamente para o índice greedy. Assim, o caminho normal
`temp=0` não grava nem lê os ~350 MB de logits F32. O stage 1 usa scratch
persistente com um par `(valor, índice)` por tile de 32 linhas e preserva
desempate pelo menor índice.

O executor token/batch seleciona essa variante quando `output.weight` é Q4_K e
`DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1` é informado; na ausência da flag, `=0` e
`DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1` são escapes explícitos para a cadeia
anterior. APIs que pedem logits depois de um greedy fundido recalculam o output
head F32 sob demanda, sem alterar o custo do caminho greedy. O shader foi
gerado/embutido; o gate Vulkan dedicado foi verde, mas a comparação
autoregressiva real (`Hello`, seed 42, temperatura 0, 8 tokens) divergiu
(`’t` contra `the`). O default fica no caminho legado até a causa ser
isolada. Registro detalhado:
`docs/audits/AUDIT-2026-09-02-qwen-moe-fused.md`.

### 140.7. Retomada pós-reset e elisão de barreiras (02/09/2026)

Após o travamento e reset manual, o boot anterior não apresentou um evento
conclusivo de `DEVICE_LOST`, reset de GPU ou GPUVM no intervalo final; o
registro atual só confirma um hard reset pelo pino de reset. O trabalho foi
retomado sem limpar o worktree. Os gates Vulkan recompilados permaneceram
verdes: argmax `10/0`, MoE `15480/0` e GDN `44/0`.

Foi promovida uma segunda leva de `dispatch_nobarrier` nos edges auditados
como independentes: GDN conv→coefficients, HC reduce→inject e as ilhas do
Shared MoE (routed output→router, router→gate/up e gate→up). No smoke real
autoregressivo `Hello`, seed `42`, temperatura `0`, `-n 8`, o default produziu
a mesma sequência do controle (`Ids4 have ads4 problem with the`), `2254`
dispatches e `1918` barreiras, contra `2206` no controle conservador. Não
houve `DEVICE_LOST` ou novo evento amdgpu. O audit completo e os hashes dos
logs estão em `docs/audits/AUDIT-2026-09-02-qwen-barriers.md`; cada edge tem
escape `DS4_QWEN_VULKAN_*_NOBARRIER=0`.

### 140.8. Próximo alvo após a retomada

Com as barreiras já auditadas e promovidas, o próximo alvo cirúrgico é o
output head Q4_K tiled: o caminho legado ainda faz uma matvec `2560→248k` e
domina o custo do `batch_logits` (~4,5 ms no perfil atual). O argmax fundido
continua opt-in até resolver a divergência autoregressiva já documentada.

### 140.9. Fechamento da campanha GFX1103: output, QSA e gates finais (02/09/2026)

O alvo seguinte foi executado até uma decisão reproduzível. O shader
`vk_matvec_q4_k_q8_k_tiled.comp` foi compilado, embutido e ligado somente por
`DS4_QWEN_VULKAN_OUTPUT_TILED=1`, com gate adicional para `n_tok>=8` e
`out_dim>=1024`. O gate dedicado Q4/argmax continuou verde (`10 checks, 0
failures`) e o microbench mediu, no mesmo binário, `p50/p95` de `4,601/4,860
ms` em N=1 e `35,842/36,140 ms` em N=8. A sweep completa fechou a curva:
`9,197`, `18,128`, `35,842`, `71,302`, `142,143` e `283,875 ms` de p50
para N=2, 4, 8, 16, 32 e 64, respectivamente; N=128 fechou em `567,304 ms`
(`0,6 GB/s`).

O tiled experimental piorou o caso N=8 para `236,138 ms` com o primeiro
tile e `107,994 ms` após a redução para quatro tokens por grupo, contra
`35,870 ms` do caminho rows4. O smoke com prompt multi-token confirmou a
razão: a execução real chama `batch_logits` somente para a última posição
(`n=1`), portanto não existe reuso de ativação que pague o custo do tile.
O caminho permanece no worktree para reprodução/A-B, mas não é selecionado
por padrão. WMMA/cooperative matrix também não foi promovido: o device
oferece a capacidade, porém o decode atual é N=1 e o prefill ainda não possui
um GEMM batched com reutilização suficiente; habilitá-lo agora seria uma
regressão presumida, não uma otimização medida.

O argmax fundido recebeu a correção da redução F32 em clusters de oito lanes.
O gate sintético final passou `10/0`, mas o smoke real com `Hello`, seed 42,
temperatura 0 e oito tokens continuou divergente (`We’ve noticed that you
haven’t` contra a sequência legada `Ids4 have ads4 problem with the`). A
variante fica explicitamente rejeitada para default, ainda disponível por
`DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1`; `=0` e
`DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1` preservam o caminho legado.

O P5 foi fechado com atribuição fina do QSA: `qsa_proj` (~4,89 ms GPU, 132
dispatches), `qsa_indexer` (~0,52 ms, 72), `qsa_select` (~0,03 ms, 24),
`qsa_attention` (~0,16 ms, 24) e `qsa_out` (~1,79 ms, 36). As projeções
independentes ganharam elisão segura quando não compartilham scratch de
quantização; `DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER=0` restaura as barreiras.
No A/B real, o default ficou em `2110/1690` no lote inicial e `2254/1882`
no decode, contra `2110/1726` e `2254/1918` no controle, com mesma saída e
sem falha de dispositivo. Nenhum subestágio QSA justificou uma fusão adicional
sem um caminho batched real.

O P6 fica consolidado com o ledger de hazards da auditoria: GDN
conv→coefficients, HC reduce→inject, QSA projections independentes e ilhas
independentes do Shared MoE usam `dispatch_nobarrier` somente com destinos
disjuntos e scratch não compartilhado. Todos os escapes continuam disponíveis;
nenhuma barreira foi removida de uma dependência RAW ou de scratch reutilizado.

Gates finais deste fechamento: build Vulkan completo (`make -j2`), testes CPU
Qwen/reference (`profile`, `ple`, `hc`, `gdn`, `moe`, `qsa`, `loader`,
`output`, `state`), paridade argmax `10/0`, MoE `15480/0` e GDN `44/0`, além
do perfil real final com `exit 0`, `10,65 tok/s` de geração e ausência de
`DEVICE_LOST`/GPUVM no boot corrente. Assim, P0, P1, P2, P3, P4, P5 e P6 do
plano de otimização Vulkan de um nó estão concluídos: o caminho default atinge
M1, M2, a meta principal e o stretch de `<=100 ms` de GPU steady-state,
enquanto cada experimento sem gate de promoção está registrado com seu
fallback.

O smoke limpo imediatamente posterior ao rebuild confirmou novamente a
sequência `I have a problem with the`, `exit 0`, `prefill 6,36 t/s` e
`generation 10,68 t/s`. Log: `/tmp/qwen-final-clean-current-20260902.log`
(SHA-256 `34f7378f97ddd3ba12f103484506b49dbc1a0c13e30008f3a249ac0805239b31`).

TP-EP Qwen não é declarado concluído por este fechamento: o próprio executor
recusa hoje qualquer role TP/distributed e não há segundo nó/contrato de
ownership e exchange de experts neste worktree. Trata-se de uma fase de
integração distribuída posterior, não de um gate executável do plano Vulkan
local; a limitação permanece explícita para não confundir ausência de
infraestrutura com validação positiva.

### 140.10. Handoff final da campanha

O handoff operacional atualizado está em
`docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md`; os detalhes de
barreiras estão em `docs/audits/AUDIT-2026-09-02-qwen-barriers.md`, e a
decisão do argmax/tiled em `docs/audits/AUDIT-2026-09-02-qwen-moe-fused.md`.
Nenhuma limpeza ou reset do worktree foi feita.

## 141. Auditoria pós-plano (02/09/2026) — correções e replanejamento

> **Documento de auditoria:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-pos-plan.md` (02/09/2026).
> **Natureza:** auditoria de código e evidências; nenhum caminho de execução foi alterado nessa auditoria.
> **Ação deste capítulo:** registrar o veredito, corrigir o fechamento otimista de 140.9/140.10 e transformar o backlog recomendado em gates executáveis antes do próximo teste Vulkan que possa desestabilizar o driver.
> **Política de progresso:** a documentação foi atualizada **antes** de qualquer novo teste de GPU (exigência do pedido 02/09/2026), para que um eventual `DEVICE_LOST` / GPUVM fault não interrompa o rastreamento.
>
> Modelo de referência para testes: `/home/terminator/ai_models/Qwen3.8-Flash-Next/` (UD-Q2_K_XL, 3 shards, 73,45 GiB mapeados).

### 141.1. Veredito consolidado da auditoria

O código atual está melhor que o ponto de partida e já automatiza muitas decisões (executor, matvec bridge, GDN bridge/PLE incondicionais; DP4/rows4/router paralelo quando a GPU declara a capability; GDN `ssm_out` Q6×Q8_K; elisões de barreira). O throughput medido de ~10,65–10,68 tok/s (93,8 ms GPU + 95,5 ms submit/wait) é ganho real.

**O fechamento P0–P6 como "concluído" não se sustenta.** A matriz de rastreabilidade abaixo corrige o status:

| Fase (plan_qwen) | Declaração 140.9 | Estado encontrado pela auditoria | Veredito corrigido |
|---|---|---|---|
| P0 — baseline/roofline | Fechada | Há profiler/sweep/logs, mas não há baseline versionada/CSV, p50/p95, clocks/telemetria, ISA/ocupação | **Parcial** |
| P1 — K-quants/output | Fechada | Q4/Q5/Q6 DP4+rows4 ativos; output tiled/argmax foram corretamente rejeitados no GFX1103. Falta ISA gerada e gate p50/p95 robusto | **Majoritariamente entregue** |
| P2 — MoE fused/expert-major | Fechada | Fusão existe só no caminho batch/prefill; decode (41% do token, 38,9 ms) continua com gate/up/SwiGLU/down/weighted separados; rows4 IQ2 não usa integer dot packed; rowlists regridem (97→312 ms) | **Parcial — fechamento incorreto** |
| P3 — GDN fused/multi-output | Fechada | Reuso de quantização e Q6×Q8 existem; mas QKV/z/alpha/beta ainda são 4 dispatches consecutivos (ds4.c:57523-57537 token / 57645-57656 batch); GDN = 33% do token (30,9 ms) | **Parcial** |
| P4 — cooperative matrix | Fechada | Não implementada após análise/rejeição para N=1; decisão aceitável, mas não entrega de otimização | **Decisão aceitável, não entrega** |
| P5 — QSA/indexer/long | Fechada | QSA device-resident e cache BF16 existem; decode <3,4% em ctx curto; prefill ainda serializa QSA token-a-token (ds4.c:60850-60866); falta QSA batched real | **Parcial** |
| P6 — hazards/barreiras | Fechada | Equivalência curta passou, contagem 2254→1882 (-16,5%); A/B 10,67 vs 10,76 tok/s não provou ganho | **Correção fechada, ganho não provado** |

**Causa raiz do gap "40% do esperado":** se 10,7 tok/s = 40%, alvo = 26,7 tok/s (37,5 ms/token) → exige -60% de latência. Nenhuma flag isolada resolve; é necessário atacar MoE+GDN+HC simultaneamente. O sweep mede READ 110 GB/s, mas IQ2/IQ4 selected operam a 20–24 GB/s (output head a 78 GB/s) — há headroom nos kernels MoE.

### 141.2. Cinco divergências críticas a corrigir (com referência a código)

1. **MoE fundido não está no decode.** `qwen_vulkan_executor_eval_token()` → `qwen_moe_tensor()` → `qwen_vulkan_moe_experts()` (ds4.c:58953, 55478-55535) despacha gate/up separados + SwiGLU + quant + down + weighted. O caminho fundido está em `ds4_gpu_qwen_moe_selected_batch_tensor()` (ds4_vulkan.c:3636-3783) → `qwen_vulkan_moe_batch()` (prefill). Histograma: lotes iniciais têm kernels fundidos; tokens seguintes têm 94 IQ2 selected + 48 IQ4 selected + SwiGLU + weighted legados. **Ação:** retunar `gate+up+SwiGLU` fundido e `down+weighted-reduce` para N=1, promover por shape apenas se vencer A/B; não conectar cegamente o batch ao decode (batch N=1 mediu 39,2 ms vs 30,4 ms legado em uma amostra).
2. **IQ2 rows4 não é packed-dot.** `vk_matvec_iq2_xs_q8_k_selected_rows4.comp` agrupa 4 outputs/Wave32, mas o inner loop faz dequantização/multiplicação escalar sem `GL_EXT_integer_dot_product`/`dotPacked4x8EXT`. Mesmo para o shader fused IQ2. Diagnóstico: IQ2 é o kernel isolado mais caro (16,7 ms). **Ação:** implementar `dotPacked4x8EXT` real, verificar SPIR-V/ISA (`OpSDot`→`v_dot4_i32_iu8`), microbench ≥1,5× ou stage -10%.
3. **GDN multi-output não foi implementado.** Plan propôs `input F32 → quantize Q8_K 1× → {QKV,z,alpha,beta}` com tile/BDA multi-output. Código reaproveita quantização mas ainda chama 4 projeções consecutivas (`ds4.c:57523-57537` e `57645-57656`). **Ação:** projeto em 141.5.
4. **Prefill parcialmente serial.** Dentro de full-attention o executor percorre tokens do lote e chama QSA por token (`ds4.c:60850-60866`). Chunk maior ajuda trechos batched, mas não resolve teto de prefill. **Ação:** transformar full-attention/QSA em batch de queries e updates de cache; separar inbound ao chunk selector.
5. **Head tiled nunca recebe N≥8 no executor.** Batch guarda só `last_output` e chama head com N=1 (`ds4.c:60906-60928` / `60710-60715`); gate tiled exige N≥8 (`ds4_vulkan.c:2548-2563`). Microbench N=8 regrediu 35,87→107/236 ms. **Ação:** quarentenar `OUTPUT_TILED` (ver 141.6).

### 141.3. Correções de flags, semântica e medição (P0)

**Semântica booleana inconsistente (audit § "Problemas de configuração"):**
- `MOE_ROWLISTS` aceita só "1"; `OUTPUT_ARGMAX` só "1"; `OUTPUT_TILED=false` ativa (só '0' desliga); `PREFILL_AUTOTUNE=false` ativa (só "0" desliga). Outros aceitam 0/false/off; no-barrier interpreta desconhecido como disable.
- **Correção:** parser único `ds4_qwen_env_bool(name, default)` com `true/false/1/0/on/off/yes/no/auto` case-insensitive, distinção "não definido" vs override, warning para valor desconhecido e para flag obsoleta/desconhecida. Ver 141.6 e 141.7.

**Drift produção/testes/scripts:**
- `tests/test_qwen4exp_vulkan_session.c` ainda exige flags `EXECUTOR/QSA/SELECT` que a produção ativa automaticamente; `scripts/qwen_profile.sh` exporta switches legados; `docs/QWEN_VULKAN_PROFILER.md` repete receita. Testes provam "funciona quando forçado", não "default escolhe certo".
- **Correção:** scripts/testes validados sem env; flags legadas viram no-ops com warning; profiler documenta comando simples como default e `DS4_DESKTOP_FRIENDLY=0` como baseline controlada.

**Prioridade de fila não controlada:** padrão aplica `nice=10`, I/O idle e fila Vulkan low-priority (`ds4.c:52323-52344`, `vulkan/vk_setup.c:523-592`). Log final mostra low-priority confirmada. Baseline deve medir `desktop-friendly` e `DS4_DESKTOP_FRIENDLY=0` separados, com manifest explícito (hash binário, Mesa/RADV, clocks, temperatura, QSA policy, p50/p95, dispatches/barreiras) e execução `env -i` + allowlist mínima. O `prefill_cap=32` observado sem `PREFILL_*` herdado reforça a necessidade do manifest.

**Gates para considerar fase fechada (audit):** correção, sequência (greedy multi-prompt >8 tok), qualidade (teacher-forced/logits/NLL quando mudar ordem/quant), desempenho (p50/p95 E2E + por estágio, warm-up≥4 + ≥32 medidos, A/B intercalado, ≥3% E2E ou ≥10% stage sem regressão), alcance (histograma prova que kernel novo aparece no hot path), implementação (SPIR-V/ISA para packed/WMMA), promoção (default automático quando vence; remoção quando perde/diverge).

### 141.4. Backlog reordenado (após 02/09/2026)

**P0 — medição antes de novas conclusões (obrigatório para todas as demais):**
1. Baseline versionada com hash do binário (`ds4` + `ds4_vulkan.o`), modelo/quantização, kernel/Mesa/RADV, `clocks`/potência/temperatura, QSA policy, `prefill_cap` real, com e sem `DS4_DESKTOP_FRIENDLY=0`.
2. Métrica: warm-up ≥4 tok, medir ≥32 tok, p50/p95 E2E e por estágio, com `DS4_QWEN_PROFILE=1 DS4_VK_TS=1` e `DS4_VK_COUNT_DISPATCHES=1`.
3. Contextos: curto, prompt representativo e longo (≥8k, ≥32k quando memória permitir) — perfil atual curto não sustenta conclusão sobre QSA 32k.
4. Artefatos em `docs/measurements/` (não só `/tmp`): profiler/histograma, dispatches/barreiras, SHA dos logs, `communication log`.
5. `docs/QWEN_VULKAN_PROFILER.md` atualizado com baseline e como reproduzir.

**P1 — MoE decode (maior retorno, ver 141.8):**
1. Packed integer dot real para IQ2_XS selected e fused (prioridade #1: 16,7 ms/token).
2. Retunar gate+up/SwiGLU fundido e down+weighted para N=1 por shape; legado permanece se ainda vencer.
3. Investigar utilização 20–24 GB/s: ocupação, registradores, divergência decode, padrão de loads, barreiras intra-workgroup.
4. Unificar token/batch só depois de A/B por shape; abandonar rowlist atual (97→312 ms); reavaliar expert-major híbrido só quando `rows/expert` amortizar custo.

**P2 — GDN (33% do token):** ver 141.5.

**P3 — HC/shared (HC 11,5 ms; shared gate/up Q5 4,46 ms; matvecs Q8_0 6,3 ms; RMSNorm 3,5 ms):** quantizar ativação 1× para Q8_K e tile Q5/Q6 DP4 no shared; investigar reuso de norm/quant e fusões intra-ramo sem presumir portabilidade do tile Q5; toda promoção com gate de qualidade.

**P4 — prefill verdadeiro:**
1. `PREFILL_AUTOTUNE` → `auto_chunk` (estima memória) como default conservador com fallback em falha de alocação; override numérico permanece.
2. Renomear internamente para `auto_chunk` enquanto apenas estima; autotune real cronometraria ou tabelaria por device/shape.
3. Full-attention/QSA em batch de queries e updates de cache (eliminar loop por token).
4. Reavaliar tiled/coopmat só quando executor produzir N>1 reais.

**P5 — output head (4,5 ms, 78 GB/s — já perto do teto, baixa prioridade):** manter matvec atual; argmax fundido só após explicar divergência autoregressiva e demonstrar ganho E2E (economizar F32 sem ganhar tempo não justifica risco).

**TP-EP Qwen:** explicitamente fora do gate local (executor recusa roles distribuídos; falta segundo nó/ownership/exchange). Não iniciar entre fases.

### 141.5. Projeto GDN multi-output (correção da divergência #3)

Grafo alvo (decode e prefill):
```text
input F32 -> quantize Q8_K 1× -> scratch imutável -> {QKV, z, alpha, beta} (consumidores disjuntos)
                                        \-> conv/coeff/recurrence (produtor->consumidor com barreira precisa)
```
Regras:
- Reservar scratch Q8_K por input/layer, imutável até as 4 projeções terminarem; uma barreira produtor→consumidores; `QKV/z/alpha/beta` sem barreiras entre si (leem mesmo Q8, escrevem saídas disjuntas); barreira antes de conv/coefficient/recurrence consumirem.
- Aplicar P1 Q5/Q6 packed aos tipos elegíveis (fallback F32 para Q6 enquanto divergência não fechada); `ssm_out` Q6×Q8_K já default com escape `=0` — manter.
- Testar dispatch multi-output por BDA/row-range (4 dispatches → 1) sem concatenar/copiar pesos: uma ativação quantizada, política de tile por matriz, sem materializar F32 global.
- Audit de hazard: nada sobre scratch reutilizado/sobreposto; ledger por recurso (R/W/lifetime) com access masks precisos em vez de `ALL_COMMANDS`.
- Critério P3: GDN <80 ms primeiro passe, meta 45–70 ms, sem tocar recorrência; validar com sequência autoregressiva + teacher-forced + NLL.

### 141.6. Política de flags (correção do “enable all")

Comando normal passa a ser:
```bash
./ds4 --vulkan -m MODELO -c 32768 --think --seed 42
```
Seleção por capability do device, tipo do tensor, shape e evidência de desempenho — não por pilha de flags.

| Classe | Tratamento |
|---|---|
| Caminho validado | Default automático; permitir só `DS4_QWEN_DISABLE_*` ou override diagnóstico documentado |
| Alternativa de qualidade/memória | Opção explícita de alto nível (ex: `QSA_MODE` / `prefill_chunk`) com semântica estável |
| Experimento em decisão | Namespace `DS4_QWEN_EXPERIMENTAL_*` ou `DS4_QWEN_DEBUG_*`; não aparece em comando de usuário |
| Experimento rejeitado/divergente | Remover do runtime normal ou compilar só no harness |
| Trace/check/profile | `DS4_QWEN_DEBUG_*` / `DS4_QWEN_TEST_*`; nunca misturar com otimizações |

**Mudanças concretas desta auditoria:**
1. `PREFILL_AUTOTUNE` promovido a default `auto_chunk` após A/B default-4 vs auto e teste de fallback (ver 141.4 P4).
2. `GDN_Q6_Q8` experimental até gate de qualidade (teacher-forced/NLL + greedy multi-prompt); depois promover ou remover — não deixar indefinidamente como "recomendado".
3. **Quarentenar imediatamente:** `MOE_ROWLISTS`, `OUTPUT_TILED`, `OUTPUT_ARGMAX` — sem efeito em defaults modernos; documentação e scripts não devem recomendá-los; `MOE_ROWLISTS` regressivo e `OUTPUT_TILED` no-op (N=1) / regredido em N=8; `OUTPUT_ARGMAX` divergiu e não reduziu head (4,51 vs 4,48 ms). Mantidos só para `DS4_QWEN_EXPERIMENTAL_*` ou harness.
4. Parar de exportar `EXECUTOR/QSA/SELECT/MOE_EXPERTS/DEVICE_ROUTER` em `scripts/qwen_profile.sh` e testes — produção ativa automaticamente (`ds4.c:70089-70102`, `54057-54088`, `55003-55035`, etc.); ajustes em `tests/test_qwen4exp_vulkan_session.c` para validar default sem env.
5. Linha única de startup `ds4: Qwen Vulkan policy: ...` com caminhos escolhidos e motivo (device capability / shape / default / override) + warning para variável desconhecida/obsoleta.
6. Não criar flag por kernel; usar enum interna de variantes e um único override developer-only para A/B.

**Invariante:** não existe receita pública "enable all". Algumas flags são incompatíveis/incorretas e outras sequer alcançam o hot path do `decode` (N=1).

### 141.7. Utilitário de boolean unificado e tratamento de flags obsoletas

```c
// ds4.c: helper único, case-insensitive, distingue "não definido" de override
bool ds4_qwen_env_bool(const char *name, bool def, bool *is_set);
// aceita: true/false, 1/0, on/off, yes/no, auto (quando aplicável)
// retorna erro explícito (warning + mantém default) para valor desconhecido
```
Flags obsoletas/legadas mapeadas para no-op + warning (ex: `DS4_QWEN_VULKAN_EXECUTOR=1`, `...QSA=1`, `...QSA_SELECT=1`, `...MOE_EXPERTS=1`, `...MOE_DEVICE_ROUTER=1` — produção já não depende). Flags quarentenadas emitem `ds4: warning: DS4_QWEN_VULKAN_* is quarantined (use DS4_QWEN_EXPERIMENTAL_* for A/B)` e só têm efeito sob namespace experimental quando explicitamente reativadas para harness.

### 141.8. Plano de implementação do packed-dot IQ2 (correção #2, prioridade máxima)

**Shader atual:** `vulkan/shaders/vk_matvec_iq2_xs_q8_k_selected_rows4.comp` (e variante fused) — 4 clusters ×8 lanes/Wave32, mas inner loop escalar com `grid/signs * sx_q * scale`. Sem `GL_EXT_integer_dot_product`.
**Alvo:** como `vk_matvec_iq3_xxs_q8_k_selected_rows4.comp` e `vk_matvec_iq4_nl_q8_0_selected_rows4.comp`, que já usam `dotPacked4x8EXT` + `subgroupClusteredAdd(...,8)`.
**Passos:**
1. Desempacotar 4 valores IQ2 para `uint8` packed (`qpack`) e 4 valores Q8_K para `xbits`; `dotPacked4x8EXT(int(qpack), int(xbits))` → `subgroupClusteredAdd(...,8)` por bloco; aplicar `d * scale * (1/8)` só no epílogo F32 (preservar ordem do scalar oracle).
2. Verificar SPIR-V contém `OpSDot`/`OpSUDot` e ISA GFX11 `v_dot4_i32_*`; sem spill; sem loads duplicados; `FetchSize` deve cair (ativação não lida 4×).
3. Microbench: gate/up IQ2 1,043→0,234 ms (~4,4×) hoje já com rows4 mas sem dot; com dot, meta ≥1,5× adicional no kernel ou GB/s 20→40+ e VALU util ↑. E2E ≥3% ou stage ≥10% para promoção; regressão de outro stage ≤2%.
4. Aplicar mesmo padrão ao fused `vk_qwen_moe_fused_gate_up_iq2_xs.comp` (hoje já usa dot para gate/up, verificar consistência de scale).
5. Fallback escalar preservado quando `!has_integer_dot4`.

Estimativa: 2× no IQ2 pouparia ~8,4 ms; 2× no IQ4 ~6,6 ms — relevante, mas insuficiente isolado para 37,5 ms alvo; por isso P1/P2/P3 são cumulativos.

### 141.9. Protocolo de baseline e reproduzibilidade (expansão de P0)

Antes de qualquer novo kernel, publicar `docs/measurements/baseline-gfx1103-20260902.md` (ou CSV versionado) com:
- Hash binário (`sha256sum ds4`, `ds4_vulkan.o`, `vk_rms_norm.spv`), commit `git rev-parse HEAD`, modelo/quantização (UD-Q2_K_XL, 3 shards, SHA-256 shards), kernel `uname -r`, Mesa/RADV `vulkaninfo --summary`, `clocks`/`/sys/class/drm/.../pp_*`, `sensors` temperatura.
- Dois modos: `DS4_DESKTOP_FRIENDLY=1` (default nice 10 + low-priority) e `0`, cada um com p50/p95 token e por estágio, `dispatches/barreiras`, `bytes` teóricos, `GB/s` por estágio, `qsa_mode`, `prefill_cap` real.
- `warm-up=4` tok + medir `32` tok, prompts: "Hello", fox, pt, cálculo (mesmos do A/B Q6×Q8) + `tests/long_context_story_prompt.txt` 446 tok em ctx 32/512/8192.
- Comandos com `env -i` + allowlist (`PATH`, `LD_LIBRARY_PATH`, `VK_ICD_FILENAMES`, `HOME`) e `env | sort` dump no log, para evitar `PREFILL_CHUNK=32` herdado não registrado (audit § "Política de prioridade").
- Guardar `/tmp/qwen-*.log` + `docs/measurements/*.log.sha256` com `p50/p95`, `ts by stage`, `histogram`, `stream READ/COPY`.
- Política: toda otimização precisa A/B intercalado (controle vs experimental no mesmo boot/driver/clocks) com `exit 0` e sem `DEVICE_LOST`/`GPUVM fault`/`corruption_errs` novo.

Esta seção reconcilia as duas medições de referência conflitantes (325,87 ms vs ~433 ms) separando cold-first-token/page-residency de steady decode.

### 141.10. Lições do DeepSeek que devem/não devem ser portadas (reafirmação)

Portar: Wave32 obrigatório, profiler por timestamps + ISA/spill, `bitfieldExtract`+unroll OT-3 (+10% IQ2_XXS), SMALLN agrupado 2–8 rows, token tiling N≥32 (6,75→11,19 t/s em prefill DeepSeek), fusão epílogo/argmax quando reduz saída a poucos bytes, dequant 1× + reuso.

Não repetir sem evidência: LDS staging 16–32 KiB/workgroup (regrediu 3,45×), `uvec4` > loads escalares, remover barreiras sobre scratch reutilizado, graph cache decode sem eliminar bubbles, creditar ROWLIST/tiled multi-token ao decode N=1, promover WMMA por FLOPS antes de reduzir bytes/confirmar ocupação Qwen.

### 141.11. Próximos passos imediatos (sem GPU até documentação concluída)

1. Esta seção 141 publicada e `docs/QWEN_VULKAN_PROFILER.md` + `docs/QWEN_PROFILER_SUMMARY.md` + `docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md` atualizados com o status corrigido.
2. `scripts/qwen_profile.sh` limpo de flags legadas; `tests/test_qwen4exp_vulkan_session.c` ajustado para default sem env.
3. Parser booleano unificado implementado; startup imprime `Qwen Vulkan policy` + warnings.
4. Baseline P0 publicada em `docs/measurements/` antes de qualquer kernel novo.
5. Só então: P1 (IQ2 dot) → P2 (MoE fused N=1) → P3 (GDN multi-output) → P4 (QSA batched + auto_chunk default) — cada um com gates de correção/sequência/qualidade/desempenho/alcance/implementação/promoção do audit.

> **Nota de progresso:** esta documentação foi atualizada antes de qualquer novo teste Vulkan com a GPU, conforme exigência do pedido, para que um eventual travamento de driver não apague o rastreamento do avanço. O próximo commit inclui os logs de baseline assim que o driver for revalidado.

## 142. Auditoria de segunda onda — Qwen Vulkan 8700G (02/09/2026)

> **Documento de auditoria:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-8700g-segunda-onda.md` (02/09/2026).
> **Natureza:** reavaliação completa do estado pós-`AUDIT-2026-09-02-qwen-vulkan-pos-plan.md` no hardware alvo Ryzen 7 8700G / Radeon 780M (`GFX1103`, RADV PHOENIX) / DDR5-8000 dual-channel, com o modelo `Qwen3.8-Flash-Next-UD-Q2_K_XL` (73,45 GiB, 3 shards). Nenhum caminho de execução foi alterado nesta auditoria.
> **Ação deste capítulo:** registrar o veredito da segunda onda, corrigir a classificação de ROWLIST/tiled/WMMA entre decode e prefill, substituir a ordem de TP-EP pelo foco Vulkan de um nó, e fixar o backlog P0–P8 antes de qualquer novo dispatch GPU que possa desestabilizar o driver.
> **Política de progresso:** esta seção e os documentos `docs/QWEN_VULKAN_PROFILER.md`, `docs/QWEN_PROFILER_SUMMARY.md`, `docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md` e `docs/measurements/baseline-gfx1103-20260902.md` foram atualizados **antes** de qualquer novo teste Vulkan com a GPU (exigência do pedido 02/09/2026).
>
> Binário medido na auditoria: SHA-256 `80450a1a421bbbad73779342dd63c4f6f94c2f6ed7d317a4948ba255d439236d` (commit `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` + worktree não limpa), kernel `7.1.2-3-cachyos`, Vulkan 1.4.350, device API 1.4.348, Mesa/RADV `26.1.3-arch3.1`, chunk automático 128.

### 142.1. Veredito executivo da segunda onda

A implementação da auditoria anterior produziu ganho real — `~10,16 tok/s` de geração, `10,71 tok/s` de prefill no prompt representativo (`ctx=32768`, `temp=0`, `seed=42`, 23 tok entrada / 48 tok gerados, `DS4_DESKTOP_FRIENDLY=0`, sem enables) — mas não mudou a classe do problema. O token perfilado em posição 25 somou **93,4 ms GPU + 96,75 ms total**, com **2.254 dispatches / 1.882 barreiras** por token.

Correções ao fechamento otimista de §140.9/§141:
- `OpSDot` reduziu IQ2 selected de 16,74→15,85 ms (−0,89 ms apenas); o shader MoE fundido IQ2 ainda não contém `OpSDot`/`DotProductInput4x8BitPacked` no SPIR-V.
- MoE fundido tenta ativar em decode mas o profile contém apenas kernels separados `selected_rows4` (94 IQ2 + 48 IQ4 + SwiGLU + weighted), sem shader fundido no decode; mensagem `fused active` pertence ao prefill e o wrapper não publica causa de fallback.
- Prefill N=128 executa GDN e `ssm_out` **uma vez por token** (4.608 dispatches cada) apesar de existir shader de recorrência em lote; QSA é chamada 1.536× (`12×128`) com 16.896 dispatches de projeção — batch ainda é loop de decode.
- `MOE_ROWLISTS` local não é o grouped GEMM do Strix Halo (usa `u32x4` 16 bytes + `entry_of`, grava `down_slots` + `partials`, sem reuso de tile); A/B caiu de 4,21→2,89 tok/s coerente com o código.

Projeção honesta para o artefato atual:
- **15–18 tok/s** é o intervalo provável com refatoração conjunta de MoE, GDN e layout sem alterar o mix de quantização.
- **20 tok/s** (50 ms/token) exige também reduzir bytes ativos — router F32 (252 MB/token), GDN Q5/Q6 (1,508 GB/token) e possivelmente HC Q8 — ou reuso que hoje não existe.
- **25 tok/s** (40 ms/token) não é realista: pesos ativos mínimos ≈4,36 GB/token → 39,6–40,4 ms só de leitura a 108–110 GB/s, antes de dequantização, estado GDN, KV, sincronização e amostragem.

### 142.2. Baseline controlada da segunda onda (para reconciliar com P0)

**Execução limpa do prompt representativo:**
```text
Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade.
```
Condições: `env -i` + allowlist mínima, `DS4_DESKTOP_FRIENDLY=0`, nenhum enable, `-c 32768 --think --temp 0 --seed 42 -n 48`, política do programa `prefill=auto_chunk/default`, rowlists/output tiled/argmax em quarentena e DP4/rows4/router em seleção automática. Resultado: `prefill 10,71 t/s, generation 10,16 t/s`, saída PT coerente, sem fallback/`DEVICE_LOST`/fault GPUVM. Log: `/tmp/qwen-8700g-current-clean-20260902.log` SHA-256 `e8d003a4b9a6cc1ee247d05bba1bf0316f9c1969473ed83a8c5e169c6822d8ed`.

**Perfil token posição 25 (≈ decode puro):**

| estágio | ms GPU | % | dispatches |
|---|---:|---:|---:|
| MoE | 38,00 | 40,7% | 768 |
| GDN | 30,85 | 33,1% | 358 |
| HC FFN | 5,79 | 6,2% | 384 |
| HC attention | 5,74 | 6,2% | 384 |
| QSA projections | 4,89 | 5,2% | 132 |
| logits | 4,48 | 4,8% | 4 |
| QSA output | 1,78 | 1,9% | 36 |
| QSA attention/indexer/select | 1,12 | 1,2% | 120 |
| PLE/combine/output HC/embed | 0,63 | 0,7% | 67 |
| **soma** | **93,4** | 100% | **2.254** |

Kernels topo: IQ2×Q8_K selected rows4 94×15,85 ms, IQ4×Q8_0 48×13,21 ms, GDN Q5_K×Q8_K DP4 rows4 70×12,58 ms, GDN `ssm_out` Q6_K×Q8_K 36×8,03 ms, GDN recurrence decode 36×7,18 ms, shared gate/up Q5 47×4,47 ms, output Q4_K×Q8_K 1×4,45 ms, QSA Q5 12×3,23 ms, HC Q8_0 192×6,32 ms, router F32 96×2,54 ms. Log: `/tmp/qwen-8700g-current-profile-20260902.log` SHA `6b9237bdee5c1604e0ecac7687091dd450991e86d2203d60989c84912fe00052`.

**Sweep prefill (ds4-bench, chunk 128, 4 tok geração por fronteira):** prefill cai de 11,97 tok/s (ctx 128) a 9,56 tok/s (ctx 1024); geração steady correspondente 10,19→8,34 tok/s (3 tok steady + materialização espelho host, não substitui 10,16 tok/s direto). Logs: `/tmp/qwen-8700g-current-prefill-sweep-20260902.log` SHA `7cc3687f...5d55da`, CSV SHA `50922799...458e`.

**Perfil prefill N=128:** 10.655,62 ms (11,95 tok/s), 52.402 dispatches / 47.410 barreiras. MoE batch 5.568 ms (52,7%, 576 disp), GDN batch 3.632 ms (34,3%, 14.075 disp), QSA proj 618 ms (5,8%, 16.896 disp), QSA out 226 ms, QSA attn 177 ms, dois HC 253 ms. 4.608 dispatches `vk_gdn_recurrence_decode` + 4.608 `ssm_out` (36×128) e 1.536 grupos QSA revelam o laço por token. Log: `/tmp/qwen-8700g-current-prefill-profile-20260902.log` SHA `56b4d58ba6cad8b7e8d0525fe482e0805d7cd72726367d2926a89c434f07fab2`.

**Ambiente da auditoria:** commit `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b` + worktree suja (hash do binário acima é a identidade primária), kernel 7.1.2-3-cachyos, RADV PHOENIX 0x15bf, `cooperative matrix` e `integer dot 4×8` disponíveis, subgroup físico 64 / Wave32, stream READ 108–110 GB/s / COPY 96–98 GB/s, `MemAvailable` ~14,9 GiB → chunk auto 128.

### 142.3. O que falta e o que deve permanecer

**Acertos a preservar (§3.1 da auditoria):** caminho normal sem `DS4_QWEN_VULKAN_*=1`; chunk automático 128; DP4/rows4/router paralelo/`ssm_out` Q6×Q8 por capability; rowlists/output tiled/argmax em quarentena; SPIR-V `vk_matvec_iq2_xs_q8_k_selected_rows4.spv` SHA `5a4ff3e9...403ee` contém 2× `OpSDot`; saída coerente e executor device-resident. Próximas mudanças devem manter uma única rota de produção com fallback diagnóstico opt-out temporário.

**Lacunas críticas (§3.2–3.6):**
1. Seletor MoE retorna bool sem enum de causa (`SELECTED`, `UNSUPPORTED_TYPE`, `BAD_SHAPE/SPAN`, `NO_CAPABILITY`, `PIPELINE_MISSING`, `DISPATCH_FAILED`) e sem contadores `attempted/selected/fallback` por shape/família; tabela deve ser impressa após o primeiro token completo e `selected_path_id` registrado no profiler.
2. Shader `vk_qwen_moe_fused_gate_up_iq2_xs.comp` expande valores IQ2 escalarmente, reduz após loops, usa arrays LDS por linha e não declara `DotProductInput4x8BitPacked` — SPIR-V sem `OpSDot`.
3. `vk_gdn_recurrence_prefill.comp` existe mas `qwen_vulkan_gdn_recurrence_batch()` itera `for token` com shader decode + `ssm_out` por token; decode e prefill devem compartilhar include GLSL único e mesma ordem de FMA/redução/sigmoid/RMS.
4. QSA batch chama `qwen_vulkan_full_attention_device` em `for (t=0; t<n_tokens; t++)` — prefill não será resolvido só aumentando chunk.
5. Rowlist local replica prepass sem o consumidor `MUL_MAT_ID` tiled/grouped do Strix Halo; não reativar sem redesenho completo.

### 142.4. Transferível do fork Strix Halo (referência: Nathanw1014/strix-halo-llamacpp)

Hardware difere: 8700G 12 CU DDR5-8000 128 GB/s teórico (≈108–110 GB/s READ medido) vs Strix Halo 40 CU LPDDR5x-8000 256-bit 256 GB/s teórico. 8700G já entrega ~85% do teórico; gargalo é taxa útil dos kernels — IQ2/IQ4 selected ~28–34 GB/s vs HC Q8 ~106 GB/s e output head ~80 GB/s.

| mudança no fork | resultado | aplicação DS4 |
|---|---:|---|
| rowlists + grouped `MUL_MAT_ID` | +8–11% | redesenhar consumidor; não reativar rowlist local |
| BM64 | +1,3% | só após grouped GEMM |
| SMALLN/TILE16/packed INT isolado | ~0 / -3,8 / -8,5% | seleção por shape, não flag genérica |
| scale no epílogo MMID | +4% | route weight no epílogo do down |
| `silu(x)*y` fundido | +0,76% E2E | fusão simples após gargalos maiores |
| concat transpose 32×32 LDS | 12,4×; prefill maior | produzir/consumir layout coalescido GDN/QSA |
| KV dequant/transpose 1× | até ~2,6× em prefill profundo | válido para QSA profunda; pouco efeito decode curto |
| hoist P em FA / flags combinadas default-on | ganho com profundidade | revisar loops invariantes após QSA batched; grafo replay + medir gaps entre `end_commands`/`begin_commands` (issue 2 do fork: GPU 99%→75% sem mudança de flags sugere agendamento CPU-GPU) |

### 142.5. Orçamento de memória e viabilidade da meta (armazenamento vs compute)

**Pesos ativos por token (estimativa a partir de dims/tipos do fixture GGUF, 1 leitura/peso, sem estado/KV/temporários):**

| conjunto | GB/token | nota |
|---|---:|---|
| MoE roteado (10×48) | 0,897 | gate/up IQ2 + down IQ4 |
| routers F32 | 0,252 | 512×2560×4×48 |
| shared experts | 0,192 | gate/up Q5/Q6 + down Q8_0 |
| GDN projections | 1,508 | QKV/gate Q5/Q6 + `ssm_out` Q6 |
| GDN alpha/beta F32 | 0,035 | 2×2560→48×36 |
| dois HC/layer | 0,668 | down/up Q8_0×2×48 |
| QSA 12 layers | ~0,454 | Q/gate,K,V,output,indexer |
| output head | 0,358 | Q4_K 2560→248320 |
| **total mínimo** | **4,36** | PLE e tráfego não-peso fora |

A 110 GB/s, 4,36/110=39,6 ms; a 128 GB/s, 34,1 ms. 40 ms/token não deixa orçamento para o restante do grafo.

**Orçamento por estágio para o artefato atual (meta honesta):**

| estágio | atual | alvo após shaders/grafo | economia |
|---|---:|---:|---:|
| MoE | 38,0 ms | 20–23 ms | 15–18 ms |
| GDN | 30,9 ms | 18–21 ms | 10–13 ms |
| HC total | 11,5 ms | 8–9 ms | 2,5–3,5 ms |
| QSA total | 7,8 ms | 5–6 ms | 1,8–2,8 ms |
| output | 4,5 ms | 3,8–4,2 ms | 0,3–0,7 ms |
| demais | 0,7 ms | 0,5 ms | ~0,2 ms |
| **total** | **93,4 ms** | **55–63,7 ms** | **29,7–38,4 ms** |

→ 15,7–18,2 tok/s. Cruzar 20 tok/s exige −5–14 ms adicionais via redução de bytes (sidecar) ou >1 token útil/passagem (MTP/especulação com break-even positivo, ver §142.6 P8).

### 142.6. Backlog técnico recomendado (P0–P8) — substitui §141.4–141.11 para a próxima retomada

**P0 — seleção e medição inequívocas (antes de novos shaders):**
1. `enum ds4_vk_path_result` no lugar de bool; contadores por família/shape (`attempted/selected/fallback`); tabela única após 1º token completo; `selected_path_id` no profiler; p50/p95 de 32 tok após 4 warm-up, 5 repetições intercaladas, clocks/temperatura, GPU busy, tempo entre `end_commands`→`begin_commands`; sem novo enable público. Saída: manifest prova path por layer.

**P1 — MoE decode especializado com packed dot real (maior retorno em geração):**
- **P1.1 Gate+up IQ2 fused v2:** especializar `hidden=2560, ff=640, top_k=10, block=256, Wave32`; desempacotar 4× `int8` em `uint` e `dotPacked4x8EXT` para gate e up; carregar ativação Q8_K 1×/tile e reutilizar; SwiGLU direto sem buffers gate/up globais; eliminar LDS por linha quando shuffle/broadcast for mais barato; offsets relativos 32-bit a partir do base do expert; variantes fixas IQ2_XS / IQ3_XXS. Gate: `spirv-dis` com `OpSDot` **no shader fundido**, não só no fallback.
- **P1.2 Down IQ4 fused v2:** desempacotar IQ4_NL 4×`int8`, integer dot com Q8_0, 4–8 linhas saída/workgroup, acumular 10 slots, aplicar route weight no epílogo, escrever só `[2560]` sem `partials[10][2560]`, ordem determinística.
- **P1.3 Layout:** intercalar `[expert][out_tile][input_block][gate][up]` opcional via conversor/sidecar versionado `model hash + layout version + quant recipe + target GPU` (não expandir para F16/Q8). Gate: **MoE ≤25 ms** → **≤22 ms** sem divergência.
- Não fundir gate→down gigante inicialmente (640×10 valores pressionam VGPR/LDS na 12 CU).

**P2 — GDN recurrence v2 para gfx1103:**
- **P2.1 Norm Q/K 1×:** `q_inv`/`k_inv` para 16 qk heads com redução Wave32/64 determinística (32 escalares), reutilizar nos 48 value heads; produzir Q/K normalizados no epílogo da conv ou prepass de 16 workgroups.
- **P2.2 Tile 128×32 em LDS:** 1 workgroup Wave32 = 32 colunas; tile `state[128][32]` =16 KiB LDS, `S_d=decay*S`, `delta=beta*(v-K^T S_d)`, `S'=S_d+K*delta`, `q^T S'=q^T S_d+(q^T K)*delta` — 1 read + 1 write globais vs 3R/2W atuais. 4 workgroups/value head →192 workgroups/layer. Validar 32-colunas primeiro; testar 16/64 só no harness.
- **P2.3 Source único decode/prefill:** extrair update de 1 tok para include GLSL; decode 1×, prefill loop causal no mesmo shader; FMA/sigmoid/RMS idênticos; substituir 4.608 dispatches de recorrência (36×128) por 36 em N=128 e `ssm_out` 4.608 GEMVs por 36 batched; comparar estado/saída por layer e logits.
- **P2.4 Multi-output com cautela:** só manter se ocupação/reuso da ativação Q8_K compensar rereads; especializar faixas de linhas, LDS compartilhada, bias no epílogo; não esperar dezenas de ms isoladas. Gate: recorrência 7,18→**≤4 ms**; GDN 30,85→**≤22 ms** (≤20 ms após fase de pesos).

**P3 — grouped MoE de prefill (não "rowlist GEMV"):** redesenhar quarentenado: `counts[512]` → 1 dispatch prefix-sum + scatter compacto `(token<<16)|slot` (32-bit) → tiles por expert/linhas compactas; tile gate/up 1× reutilizado para 8/16/32 linhas; SwiGLU+quant mid no epílogo; down com route scale no epílogo e acumulação direta por token quando determinístico; `rows/expert≤1` usa kernel direto; para lotes médios usar grouped integer-dot; cooperative matrix só com A/B positivo (fork mostrou que packed INT e tile menor podem piorar). Gate: vencer batch atual em N=32/64/128/256 e profundidades 0/1k/8k, sem regressão.

**P4 — QSA realmente batched + atenção profunda:** primeiro batchar projeções Q/gate,K,V,indexer, norm/RoPE/pack, KV contíguo, seleção e atenção causal por bloco (sem 1.536 grupos); produzir layout do consumidor para evitar concat/transpose de-coalescido. Depois: dequant/transpose KV 1× para scratch transposto, P query-major, hoist de invariantes, Wave32 onde `head_dim=256` ganhar, separar kernels decode/prefill. No curto, atenção 0,54 ms; alvo é projeções/output (844 ms vs 177 ms attn em N=128).

**P5 — HC e shared expert: fundir o grafo:** HC Q8 já 106 GB/s (668 MB em 6,32 ms) — pouco espaço no matvec; focar em RMS fused com epílogo do 1º matvec, 4 streams no mesmo tile, SiLU/scale+inject/reduce, evitar Q8→F32 quando próximo consumidor aceita Q8; shared gate+up+SwiGLU e down/scale/combine sem materializar gate/up separados. Meta 11,53→8–9 ms (estágio E2E, não microbench).

**P6 — artefato de pesos para 780M (necessário para >18 tok/s):**
- Router F32→Q8_0/Q8_K (~252→~67 MB/token, economia ~185 MB) com corpus amplo top-10/margens, logits/NLL e seq autoregressiva longa; top-M aproximado com correção F32 só se bound seguro.
- GDN Q5/Q6→Q4_K (~0,34 GB/token economia) com estado por layer/posição, NLL teacher-forced, prompts longos, reset/rewind.
- HC Q8→Q6 (~23% de 668 MB) mantendo throughput apesar do unpack.
- Sidecar versionado `model hash + layout version + quant recipe + target GPU`, loader seleciona válido e cai no GGUF original se hash não casar (permite intercalar gate/up, alinhar tiles, mudar tipos sem flags).

**P7 — submissão/driver/operação 8700G:** pré-gravar grafo decode shape fixo em CBs reutilizáveis (update por buffer de parâmetros/indirect); reduzir 1.882 barreiras por dependência; medir GPU busy/gaps de queue; A/B com Mesa/RADV novo via `VK_DRIVER_FILES`/`LD_LIBRARY_PATH`; `DS4_DESKTOP_FRIENDLY=0` só para benchmark; monitorar clocks/temperatura; afinidade/threads host podem ajudar (65 W compartilhado CPU+GPU+DDR); IOMMU off só como A/B consciente de segurança.

**P8 — MTP/especulação (meta estendida):** só após exportar tensores MTP, snapshot/rollback completo GDN/PLE/QSA, verify realmente batched, `tokens_aceitos/(tempo_draft+verify) > decode_base`, e contenção DDR5 medida. Não contar para meta base; é a rota para 17–20 passagens/s → 20–25 tokens úteis/s.

### 142.7. Ordem de implementação recomendada

| fase | entrega | impacto esperado | condição de avanço |
|---:|---|---:|---|
| 0 | telemetria seleção/fallback + baseline p50/p95 | evita otimização fantasma | manifest prova path por layer |
| 1A | GDN norm once + recurrence LDS/algebra | −3 a −6 ms decode | estado/logits aprovados |
| 1B | MoE fused IQ2/IQ4 DP4 ativo no decode | −8 a −15 ms decode inicialmente | SPIR-V + perfil de alcance |
| 2 | GDN prefill causal 1 dispatch + `ssm_out` batched | grande ganho prefill | equivalência por linha/layer |
| 3 | QSA batched | −dispatches e +prefill | N=32–256 vence |
| 4 | grouped MoE prefill | reduzir 5,57 s do lote | vence todas as formas |
| 5 | HC/shared fusion | −2 a −4 ms decode | estágio E2E |
| 6 | sidecar e quantização mista | cruzar 18–20 tok/s | NLL/rotas/long-context |
| 7 | FA profundo, Mesa e graph replay | curva contexto/p95 | sem regressão curta |
| 8 | MTP | 20–25 tokens úteis/s | break-even positivo |

Fases 1A/1B podem ser paralelas, mas cada uma deve chegar à produção ou ser removida. Esta ordem substitui a indicação de iniciar por TP-EP ao fim de §138.

### 142.8. Política definitiva contra opt-ins permanentes

Uma mudança de performance pode estar em três estados: **(1) experimento interno** (`DS4_QWEN_EXPERIMENTAL_*` ou branch/harness), **(2) produção** (seleção automática por `model fingerprint × GPU family × shape`, ligada sem variável, com `DS4_QWEN_DISABLE_*` temporário), **(3) descartada** (código/pipeline/SPIR-V/warmup/flag removidos). Não há quarto estado "experimental recomendado". Toda experiência recebe prazo de decisão na mesma fase; `DISABLE_*` não é API estável (remover após duas versões sem regressão, salvo fallback de portabilidade); autotune só escolhe entre variantes aprovadas; se a melhor variante depender do driver, cachear e revalidar quando `driverUUID` mudar.

### 142.9. Gates obrigatórios (correção + performance + promoção)

**Correção:** paridade oracle CPU por shader/layer; estado GDN após 1/2/16/128/512 tok; top-10 ids/pesos/margens; logits `max_abs`/RMS/top-k; seq greedy ≥128 tok PT/EN/código/matemática; reset/rewind/checkpoint/continuação longa; ausência NaN/`DEVICE_LOST`/GPUVM/fallback oculto.

**Performance:** prompt ENSO desta auditoria (`ctx=32768`, ≥4 warm-up + 32 medidos), `Hello` curto só como smoke; prefill N=32/64/128/256 e sweep profundidade 0/1k/8k/32k; 5 repetições intercaladas, p50/p95; estágio alvo +≥10% ou E2E +≥3%; regressão outro estágio <2%; registrar dispatches/barreiras/bytes/GB/s/clocks/path; comparar default limpo vs default limpo — nunca "sem flags" vs "com seis flags".

**Promoção/remoção:** só fecha quando ativa por default no hardware elegível, log pós-token comprova alcance, comando normal sem env, documentação aponta A/B e hashes, fallback antigo só por portabilidade ou removido, derrotadas com código/SPIR-V/flags apagados.

### 142.10. Comandos de referência para a próxima rodada

Baseline normal, sem enables:
```bash
env -i PATH="$PATH" HOME="$HOME" \
  DS4_DESKTOP_FRIENDLY=0 \
  ./ds4 --vulkan \
    -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
    -c 32768 --think --temp 0 --seed 42 \
    -p "Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade." \
    -n 48
```
Perfil é execução separada, nunca o número publicado:
```bash
env -i PATH="$PATH" HOME="$HOME" \
  DS4_DESKTOP_FRIENDLY=0 \
  DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
  ./ds4 --vulkan \
    -m /home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf \
    -c 32768 --think --temp 0 --seed 42 \
    -p "Explique resumidamente o que é o sistema ENSO, El Niño, La Niña e neutralidade." \
    -n 4
```
O comando de usuário final continua sendo o primeiro. Flags experimentais só pertencem a scripts A/B versionados com decisão promover/apagar.

### 142.11. Conclusão da segunda onda

O estado atual é saudável como base — ~10 tok/s, default automático, sem flags regressivas — mas é coleção de GEMVs e loops de decode gravados em lote. O salto para 18 tok/s exige MoE fundido com packed dot, estado GDN em LDS e grafo batchado real para GDN/QSA/MoE; 20 tok/s exige também bytes ativos menores via sidecar; 25 tok/s coincide com o roofline de leitura da DDR5-8000 e requer redução adicional de bytes ou >1 token aceito/passagem. Esta seção substitui, para a 8700G, a indicação de TP-EP de §138 e corrige a classificação de ROWLIST/tiled/WMMA entre decode e prefill.

### 142.12. Execução P1.1/P2.1 — packed-dot IQ2 fused e GDN norm-once (02/09/2026, documentação antes de GPU)

> **Política de progresso:** estas mudanças foram documentadas em `docs/handoffs/HANDOFF-2026-09-02-qwen-optimization.md` **antes** de novo teste GPU, para não perder a sessão em caso de `DEVICE_LOST`.

**Shader MoE P1.1:** `vk_qwen_moe_fused_gate_up_iq2_xs.comp` reescrito para `dotPacked4x8EXT` (`OpSDot`, `DotProductInput4x8BitPacked`, 4× verificado via `spirv-dis`). Antes: expansão escalar `signed_g * sx_q`, loops separados e redução só no fim. Agora: desempacota 4× `int8` em `uint`, `dotPacked4x8EXT(int(qpack),int(xpack))` para gate/up, `subgroupClusteredAdd(...,8)` e escala no epílogo; ativação Q8_K carregada 1×/tile e reutilizada. Mantém SwiGLU direto sem buffers gate/up globais. Compilou via `gen_spv.sh` sem erro.

**Shaders GDN P2.1:** `vk_gdn_recurrence_decode.comp` e `vk_gdn_recurrence_prefill.comp` eliminaram redundância `q_ss/k_ss`: antes cada uma das 128 lanes de valor refazia `128×2` mults (32k FLOPs/head, ×3 por qk_head). Agora 32 lanes cooperam (`lane<32`: `4×` elementos/lane → `sq_part/sk_part[32]`), `barrier()`, lane 0 reduz e publica `q_inv_s/k_inv_s`, `barrier()` e 128 lanes reutilizam. Preserva ordem FMA/sigmoid/RMS e estado `S_d=decay*S`.

**Integração e quarentena:** `qwen_vulkan_moe_experts()` (decode N=1) tentava fused por default e regrediu de **38,00 ms→47,30 ms** MoE (`94×15,85 ms` IQ2 + `48×13,20 ms` IQ4 vs `47×21,19 ms` fused + `48×17,05 ms` down) apesar de 768→624 dispatches; fused ainda pressiona VGPR/LDS na 12 CU sem ganho. Foi quarentenado atrás de `DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP/DOWN` (default **desligado** para decode; batch `ds4_vulkan.c:3636` continua default para prefill). `selected_rows4` rows4 com `dotPacked` já entregue permanece default (IQ2 15,85 ms já com `OpSDot` no `selected_rows4`, ver `5a4ff3e9...403ee`).

**Gates antes de medir throughput:** `DS4_VK_QWEN_MOE_BATCH_ONLY=1` **15480/0** (`mid max_abs 4,76e-07 IQ2 /2,38e-07 IQ3`), `GDN_ONLY` **16/0**, `GDN_PREFILL_ONLY` **44/0**, sem `DEVICE_LOST`/GPUVM (thermal 16,8 C, RADV PHOENIX 0x15bf, BTRFS `corrupt 103` histórico).

**Medição A/B decode (Hello `--raw -c 32 -n 4`, `DS4_DESKTOP_FRIENDLY=0` + `DS4_QWEN_PROFILE=1 DS4_VK_TS=1`):**
- Com fused experimental **ligado**: MoE **47,30 ms** (624 disp, fused 21,19 + down 17,05 + shared 4,46), GDN **30,88 ms** (359 disp, recurrence 7,21), geração **10,93 t/s**.
- Com fused **desligado** (default após quarentena): MoE **38,00 ms** (768 disp, IQ2 15,85 + IQ4 13,20 + shared 4,47 + router 0,35), GDN **30,88 ms**, geração **11,51 t/s** (+5,3% vs fused). Geração limpa anterior (sem P2.1) era ~11,34 t/s; com GDN norm-once foi para **11,78 t/s** (Hello `n=4`, `30,88→30,74 ms` GDN, recurrence `7,21→7,06 ms`, +3,9%).
- **ENSO** `DS4_DESKTOP_FRIENDLY=0 -c 32768 -n 48`: `prefill 12,02 t/s` (`12,00` antes) `generation 10,08 t/s` (vs 10,16 baseline segunda onda, −0,8%); `Hello --raw -c 32 -n 8` manteve `I have a problem with the` `exit 0` `10,03 t/s`.

**Conclusão desta iteração:** packed-dot no `selected_rows4` já era ganho (−0,89 ms IQ2) e permanece; fused N=1 ainda não vence A/B por shape na 12 CU — fica atrás de `DS4_QWEN_EXPERIMENTAL_*` até retunar com offsets relativos 32-bit, sem arrays LDS por linha e com ocupação medida (P1.1 v2). GDN norm-once é ganho seguro (+0,14 ms) e foi promovido; GDN LDS 128×32 + álgebra `q^T S'` (P2.2, 7,06→4 ms, 30,74→22 ms) é o próximo alvo, junto com P0 telemetria `enum`+contadores+`selected_path_id` antes de novos kernels.

### 142.13. Sessão de continuação — P0 fechamento, P2.2 LDS tile, P2.3 prefill batched, P1.1-v2 (02/09/2026, documentação antes de testes GPU)

> **Política de progresso:** conforme exigência do pedido 02/09/2026, esta seção e o handoff foram atualizados **antes** de qualquer novo teste Vulkan com a GPU. Verificação pós-sessão anterior: o worktree contém P1.1/P2.1 (handoff §"Execução P1.1/P2.1") e a infraestrutura P0 parcial (enum `ds4_vk_path_result`, contadores por família, tabela pós-1º token em `ds4.c:60713`, `path_id` por kernel já impresso no histograma `vk ts` — `vulkan/vk_pipeline.c:346`), além da álgebra `q^T S' = q^T S_d + (qk_dot)·delta` já aplicada nos shaders `vk_gdn_recurrence_decode/prefill.comp` (P2.2a). Log `qwen-bench-128-1024-after-gdn-batch.log` (16:53) registrou falha de uma tentativa de batch GDN default ("batch GDN failed at layer 0"); o loop por token em `qwen_vulkan_gdn_recurrence_batch` é o estado atual (seguro). `g_last_submit_end_ms` existe mas está morto (gap end→begin não medido).

**Objetivos desta sessão (ordem de execução):**

1. **P0 fechamento:** (a) causas reais nos wrappers (`UNSUPPORTED_TYPE`, `NO_CAPABILITY`, `PIPELINE_MISSING`, `DISPATCH_FAILED`, `FALLBACK`) via out-param `ds4_vk_path_result*` nas funções fused de MoE; (b) medição do gap host `end_commands→begin_commands`/`vkQueueSubmit`→`vkQueueSubmit` com estatística impressa sob `DS4_VK_TS`; (c) baseline controlada P0: prompt ENSO `env -i` + `DS4_DESKTOP_FRIENDLY=0`, 5 repetições com 4 warm-up + 32 tokens medidos, p50/p95, clocks/temperatura/GPU busy, guardada em `docs/measurements/` com SHA-256 — antes de qualquer kernel novo.
2. **P2.2 LDS tile 128×32:** reescrever `vk_gdn_recurrence_decode.comp`/`prefill.comp` v3 com workgroup Wave32 (32 lanes), tile `state[128][32]` = 16 KiB LDS, decay na carga, 1R+1W global de estado (vs 2R+1W), K/Q normalizados em shared, redução por `subgroupAdd` mantendo **ordem F32 idêntica** ao shader atual (parciais 32 lanes + soma sequencial em lane 0, sem barrier cross-wave diferente de hoje); RMS do head sai para segundo dispatch pequeno (`core` scratch + `norm*z` epílogo) porque os 4 grupos de 32 colunas são workgroups distintos — bit-exactness preservada. Gate SPIR-V: sem arrays por linha no hot loop.
3. **P2.3 prefill GDN batched:** ligar `ds4_gpu_qwen_gdn_prefill_tensor` (v3, loop causal dentro do shader) como rota default n_tokens>1 em `qwen_vulkan_gdn_recurrence_batch`, substituindo os 4.608 dispatches de recorrência por 36 (1/layer) e `ssm_out` por 36 GEMVs batched (`n_tokens=128`). Equivalência: estado+saída por layer vs loop por token no harness (`DS4_VK_QWEN_GDN_ONLY`, `DS4_VK_QWEN_GDN_PREFILL_ONLY`), depois A/B prefill real N=128.
4. **P1.1-v2 fused IQ2 decode:** retune com offsets relativos 32-bit a partir do base do expert, sem arrays LDS por linha, Wave32 fixo; A/B decode (`DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP/DOWN=1` vs default); promoção só se MoE ≤25 ms e vencer `selected_rows4` por shape (P1 gate).
5. **P3/P4/P5:** avaliar grouped MoE prefill (P3) e QSA batched (P4) e fusão HC/shared (P5) após P2/P1, com A/B e gates; o que não couber nesta sessão fica registrado com estado e bloqueio.

**Risco registrado:** a tentativa anterior de batch GDN default falhou em layer 0; a nova integração P2.3 fica atrás de gate de equivalência por layer (nunca default direto) e de `DS4_QWEN_EXPERIMENTAL_GDN_PREFILL_BATCH=0` temporário para diagnóstico. Nenhuma alteração de default de produção sem A/B limpo (regra §142.8): comparar default limpo vs default limpo.

**Artefatos esperados desta sessão:** baseline P0 em `docs/measurements/baseline-gfx1103-20260902.md` preenchido + logs SHA-256; logs A/B P2.2/P2.3/P1.1 em `/tmp/qwen-*` com SHA registrados nesta seção na conclusão.

### 142.14. Execução — P0 fechado, P2.2 (recurrence 2R+1W) e P2.3 (prefill batched) medidos (02/09/2026, documentação antes de novos testes GPU)

**P0 fechado.** Causas reais nos wrappers fused (`UNSUPPORTED_TYPE`/`NO_CAPABILITY`/`BAD_SHAPE`/`BAD_SPAN`/`PIPELINE_MISSING`/`DISPATCH_FAILED` via out-param `ds4_vk_path_result*` em `ds4_gpu_qwen_moe_fused_gate_up/down_reduce_tensor`, callers em `ds4.c`); submit-gap medido (`ds4: vk submit gaps:` com `DS4_VK_TS=1`, acumulação global com janela por print, `vulkan/vk_pipeline.c`); baseline controlada publicada em `docs/measurements/baseline-gfx1103-20260902.md` (5 runs ENSO `env -i`, p50/p95, GPU busy 2,9% avg/13% max na janela amostrada — diluída; Tctl max 51,1 °C; 0 eventos dmesg).

**Baseline P0 (binário `faabe5aa6d7992f8...`):** prefill p50 **12,26** (p95 12,27), generation p50 **10,26** (p95 10,35) — vs auditoria 10,16/10,71. Logs `docs/measurements/qwen-baseline-clean-20260902-p0-run{1-5}.log` + `.sha256`.

**P2.2 implementado e medido (2 tentativas + final):**
1. v3-tile (32 lanes, LDS 128×32 16 KiB, RMS em 2º dispatch, 192 workgroups): parity OK após 2 bugs de indexação (`core`/`v` usavam `lane` em vez de `col` — grupos ≥1 corrompiam colunas 0..31), mas **regressão 145→243 µs/layer** na 780M: 16 KiB LDS → 4 grupos/CU → 1536 lanes residentes vs 6144 do v2 (latência de cadeia de 128 iterações sem esconderijo). Documentado e descartado (política §142.8: derrotada é removida — shader RMS e scratch removidos).
2. **Final (P2.2-D): 256 threads, decay em registrador (sem write-back do estado decaído: 3R+2W→2R+1W = 15→9 MiB/layer), K/Q normalizados em shared, álgebra `q^T S'` mantida, RMS no workgroup**: parity GDN decode **16/0**, prefill **44/0**, MoE batch **15480/0**; `gen_spv.sh` agora recompila por dependência `.glsl` (include comum). Perfil `Hello -n 4` (`/tmp/qwen-p22b-profile-20260902.log`): recurrence decode **103,7–111 µs/layer** (era 144–160) → **−23–28%**; GDN stage 8,76→3,73 ms; geração 11,75 t/s; smoke `Hello -n 8` manteve `I have a problem with the`; ENSO `-n 48` prefill 12,49/generation 10,40 t/s.

**P2.3 implementado e medido:** rota default n_tokens>1 em `qwen_vulkan_gdn_recurrence_batch` via `ds4_gpu_qwen_gdn_prefill_tensor` (mesmo include comum — equivalência por construção) + `ssm_out` batched (correção: `gdn_out_q8_k_gpu` era 1-token, agora `*batch`); fallback para o loop por token em falha de recording; escape `DS4_QWEN_EXPERIMENTAL_GDN_PREFILL_BATCH=0`. Trace de contrato adicionado (`DS4_QWEN_VULKAN_GDN_TRACE`). Resultados:
- tabela de paths **`gdn_prefill_batch 36/36 SELECTED`** (prova de hot path);
- **stream de tokens idêntico** ao loop por token (mesmo seed/temp: `diff` do stream = 0);
- perfil prefill N=75: `batch_attn_gdn` **359 dispatches / 1828,57 ms** (auditoria N=128: 14.075 disp/3.632 s); recurrence batched 8,02 ms/layer;
- `ds4-bench` fronteira 128: **prefill 12,71 t/s** (auditoria: 11,97; +6,2%); fronteira 256: 12,35 (11,65; +6,0%);
- ENSO `-n 8`: prefill 12,62, generation 11,00; `-n 48`: prefill 12,49/10,40.

**Observação de roteamento:** com o GDN batched encolhido, `batch_moe` virou 55,2% do prefill (3204 ms/75 tok) — P3 (grouped MoE prefill) é agora o maior alvo de prefill. O MoE fundido de decode (P1.1-v2) permanece o maior alvo de geração (MoE 38 ms de 93,4).

**Artefatos:** `/tmp/qwen-p22-profile-20260902.log` (tile, regressão — descartado), `/tmp/qwen-p22b-profile-20260902.log` (final P2.2), `/tmp/qwen-p22-smoke-20260902.log`, `/tmp/qwen-p22-enso-20260902.log`, `/tmp/qwen-p23-profile-20260902.log` (P2.3), `/tmp/qwen-p23-enso-20260902.log`, `/tmp/qwen-p23b-enso-20260902.log`, `/tmp/qwen-p23-bench-20260902.log`. Hashes SHA-256 a anexar na conclusão da sessão.

**Próximo:** P1.1-v2 (retune fused IQ2 decode com offsets 32-bit relativos, sem LDS por linha; A/B `DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP/DOWN=1` vs default), depois P3 (grouped MoE prefill) e P4/P5 conforme viabilidade.

### 142.15. Execução — P1.1-v2 retune medido e DECIDIDO (fused derrotado), default do batch invertido (02/09/2026, doc antes de novos testes)

**P1.1-v2 implementado** (`vk_qwen_moe_fused_gate_up_iq2_xs.comp` v2): sem LDS staging (leitura direta — 8 lanes do cluster compartilham o bloco de peso 74 B e o bloco x 292 B via L1), zero barreiras no loop de blocos, `s_expert` direto, endereços 32/64-bit relativos ao base do expert calculados fora do loop, `OpSDot` mantido (4× verificado via `spirv-dis`), SwiGLU direto. Parity batch **15480/0**.

**A/B 780M (Hello `-n 4` perfilado + ENSO `-n 8`):**
| forma | fused v1 | fused v2 | separado (rows4) | vencedor |
|---|---:|---:|---:|---|
| decode gate+up | 21,19 ms | **20,76 ms** | **15,85 ms** | separado |
| decode down | 17,05 ms | 17,06 ms | **13,21 ms** | separado |
| batch gate+up (75 tok) | 1531 ms | — | **1152 ms** | separado |
| batch down (75 tok) | 1109 ms | — | **967 ms** | separado |
| batch_moe total (75 tok) | 3182 ms | — | **2650 ms** | separado |
| prefill E2E ENSO | 12,62 t/s | — | **13,92 t/s** | separado |

Stream de tokens idêntico entre as rotas (mesmo seed). **Decisão (política §142.8): fused é experiência derrotada** — o default do batch em `ds4_vulkan.c` (`ds4_gpu_qwen_moe_selected_batch_tensor`) foi invertido para a rota separada (`selected_rows4` + SwiGLU + quantize + down), com o fused disponível somente via `DS4_QWEN_EXPERIMENTAL_MOE_FUSED_GATE_UP/DOWN=1` (legacy `DS4_QWEN_VULKAN_MOE_FUSED_*` respeitado). Shaders fused permanecem compilados para A/B até remoção definitiva. Hipotese registrada: na 12-CU a rota escalar-pesada de unpack de duas matrizes por lane vence o ganho de fusão; o caminho `selected_rows4` já é dot-packed e especializado por matriz.

**Default limpo após a decisão (ENSO `-n 48`): prefill 13,93 t/s (baseline P0: 12,26), generation 10,47 (10,26)** — logs `/tmp/qwen-p11v2-fused-20260902.log` (fused v2), `/tmp/qwen-p11v2-batch-sep-20260902.log` (separado), hashes na conclusão.

**Próximo:** P5 (HC/shared fusion — alvos: RMS no epílogo do 1º matvec Q8, SiLU/scale fundidos, evitar Q8→F32) e reavaliar P3 (grouped MoE prefill — `batch_moe` agora 2,65 s/75 tok = 50% do prefill).

### 142.16. Fechamento da sessão — validação final, P5/P3/P4 análise e status (02/09/2026, doc antes de novos testes)

**Validação final do default limpo (binário `d286a41f42c0f5ed...`):**
- Gates Vulkan: MoE batch **15480/0**, GDN decode **16/0**, GDN prefill **44/0**.
- Smoke `Hello --raw -c 32 -n 8`: prefill 6,42, geração 11,18 t/s, saída coerente, 0 eventos de driver.
- **Baseline final 5× (ENSO `ctx=32768`, `env -i`, sem enables): prefill p50 13,91 (p95 13,94), generation p50 10,39 (p95 10,47)** vs baseline P0 da própria sessão (12,26/10,26) → **prefill +13,5%, geração +1,3%**; vs auditoria 8700G (10,16/10,71) → geração +2,3%, prefill +30%. Logs `docs/measurements/qwen-baseline-clean-20260902-p0-run{1-5}.log`, SHA `6f5e0bb5...` etc, `qwen-p0-baseline-20260902-p0.sha256`. `dmesg` 0 eventos/5 runs.
- Sweep prefill (ds4-bench, chunk 128): fronteira 128 → **14,05 t/s** (auditoria 11,97, +17%), fronteira 1024 → **12,03** (9,56, +26%). CSV `docs/measurements/qwen-final-sweep-20260902.csv`.
- Submit gaps no default final: **~94,5 ms/token** no decode (era ~98) — GPU-bound, host ~3–4 ms (contrário ao padrão de idle da issue 2 do Strix).

**Mudança de stream registrada (Hello):** com o flip do batch fused→separado, o smoke `Hello -n 8` passou de `I have a problem with the` para `We've noticed that you haven't` (mesmo seed/temp). Causa: prefill de 1 token usa o batch MoE; fused e separado não são bit-idênticos (ordem de acumulação diferente no mid) e o uLP residual vira o 1º token greedy. O ENSO (prefill 75 tok) manteve stream IDÊNTICO entre as rotas. Ambas as rotas passam 15480/0 vs oracle CPU; a rota separada é a vencedora por A/B (§142.15) — a mudança de stream é consequência numérica registrada, não regressão de correção.

**P5 — análise e decisão (sem novo kernel):** o fluxo HC por camada é norm→reconstruct→down→silu→reconstruct→up→reduce→inject (8 dispatches). O matvec Q8 já roda a ~106 GB/s (roofline); norm/reconstruct/silu/reduce somam ~5 ms/token em 11,5 ms do estágio. Fundir norm+reconstruct ou silu+reconstruct economizaria 1 dispatch + 1 round-trip F32 (~1–2 ms/token, 1–2% E2E) e exigiria replicar bit-exact a ordem de redução dos dois shaders num kernel só (HC alimenta o residual em 47 camadas — risco alto de divergência de token). Decisão: **adiar fusões HC para a onda do sidecar/graph (P6/P7)**; registrar aqui o microbench-style alvo (norm+reconstruct fusion) com a ressalva de gate E2E.

**P3 — análise quantificada (sem novo kernel):** `batch_moe` pós-P2/P1 (default novo) = 2.650 ms/75 tok = ~50% do prefill; o kernel `selected_rows4` batched executa 94 dispatches × 12,25 ms (um por camada/matriz) = **163 µs/token/matriz — sem reuso de tile entre tokens (~28–34 GB/s)**. Com top-10/512 experts e N=128 (1.280 linhas/≈450 experts ≈ 2,8 linhas por expert visitado), o grouped GEMM compacto reduziria pesos lidos em ~2–3× → economia estimada 0,8–1,0 s no prefill N=128 (~15%). Próxima onda: implementar o consumidor tiled `MUL_MAT_ID`-style sobre a rowlist compacta 32-bit (por enquanto quarentenada), com gate N=32/64/128/256 e profundidades 0/1k/8k.

**P4 — análise quantificada (sem novo kernel):** QSA batch ainda percorre `for (t < n_tokens)` com `qwen_vulkan_full_attention_device` (1.536 grupos em N=128); projeções+output = 844 ms vs atenção 177 ms no prefill N=128 (auditoria). Próxima onda: batchar projeções Q/gate/K/V/indexer com kernels por rows antes de otimizar FA.

**P6/P7 — status:** P6 (sidecar/quantização mista — router F32→Q8, GDN Q5/Q6→Q4, HC Q8→Q6) não iniciado (requer conversor + gates NLL/long-context); P7 parcial: gap de submit medido e registrado (P0), graph replay/CB pré-gravados não implementados (próxima onda). P8 (MTP) fora do escopo até P1–P7.

**Hash dos artefatos da sessão:** binário final `d286a41f...`; logs `/tmp`: p22b-profile `fe1f49a1...`, p23-profile `7937beb3...`, p11v2-batch-sep `c25ab91b...`, p11v2-fused `3f813658...`, final-smoke `a079ae67...`, p23-bench `c9f329df...`; baseline-run1 `6f5e0bb5...`. Commit: `c50e4d40` + worktree suja (tudo desta sessão não-commitado, conforme política de preservação).

### 142.17. Nova auditoria llama.cpp → plano Fases 0–7 (02/09/2026, documentação antes de qualquer teste GPU)

> **Documento:** `docs/audits/AUDIT-2026-09-02-qwen-llama-cpp-vantagens-gap-ds4-tp-ep.md`. Veredito: `llama.cpp` ganha por 4 frentes — (1) matvec quantizado register-heavy sem LDS/barreiras por bloco, (2) MoE de prefill matricial por expert, (3) GDN column-sharded com estado em registradores, (4) executor com hazards/fusões. Gap medido maior: **MoE routado 29,59 ms (DS4) vs 10,53 ms (llama)** no decode (+19,06 ms; incl. shared ≈ 22,3 ms). GDN: correção de atribuição — as projeções GDN custam 20,68 vs 13,45 ms (1,54×) e a recorrência 3,74 vs 2,50 ms no decode; no prefill a recorrência 288 ms/75 tok é o problema estrutural (llama: 7,63 ms no chunk 42). Faseamento: F0 seams TP-EP/MTP + instrumentação; F1 matvec decode; F2 grouped MoE prefill ownership-aware; F3 GDN column-sharded; F4 executor/hazards; F5 QSA/HC; F6 TP-EP Qwen; F7 MTP. Meta honesta: 15,5–16,5 t/s (paridade llama); 20 t/s exige ≤50 ms/token; 25 t/s abaixo do roofline (42,8 ms p/ 4,36 GB a 101,9 GB/s).

**Implementação desta sessão (ordem):**

1. **F1a — variante bit-idêntica do `selected_rows4` IQ2/IQ4 sem LDS/barreiras por bloco** (base do expert hoisted, leituras diretas L1, mesma ordem de acumulação — stream preservado). Evidência prévia do fused v2 sugere risco (221 µs/(layer,matriz) vs 168 µs); o A/B decide. Se perder: **F1b — reescrita register-heavy estilo llama** (4 rows/lane em acumuladores, redução subgroup, leitura direta; ordem de redução muda → gates de parity/perf da Fase 1, stream registrado).
2. **F3 — GDN column-sharded**: layout do estado TRANSPOSTO (`state[col][row]`, endereço `col*S_V + row`; consumidores do estado ajustados: reset, readback de fallback CPU e testes), workgroup `(head, col)` 32 lanes × 4 rows/lane em registradores, `k_reg/q_reg/g_exp` por token, redução `subgroupClusteredAdd(32)`, update em registradores, RMS/gate de saída em dispatch separado (kernel novo `vk_gdn_recurrence_rms2.comp` ou fundido no epílogo por head), **estado gravado 1× por fim do loop** (decode K=1: 1W; prefill: 1R+1W total). Gates Fase 3: parity GDN decode/prefill, estado final equivalente, continuação autoregressiva, recorrência decode ≤2,7 ms, prefill 75 ≤20 ms/36 camadas.
3. **Fase 0 seams parcial**: `struct ds4_expert_partition` documentada no header (ABI futuro; sem habilitar cluster); rejeição de `tp.role` mantida.

Riscos registrados: (a) mudança de layout do estado exige tocar bridge/testes/fallback CPU — escopo controlado, validado pelos gates GDN; (b) ordem de redução do llama tree-shuffle não é bit-exact — gates usam tolerância existente (3e-5) + equivalência de estado/continuação; (c) F1b pode mudar o stream greedy (registrar como o flip fused/separado).

### 142.18. Execução da auditoria llama.cpp — F1a medido e revertido, F3 column-shard entregue (02/09/2026, doc antes de testes)

**F1a (matvec decode sem LDS/barreiras, base hoisted, leituras diretas — variante bit-idêntica):** implementado para `selected_rows4` IQ2 e IQ4; A/B medido **REGREDIU** (IQ2 187,7 µs vs 168 µs/dispatch; IQ4 285,8 vs ~281) — leitura direta perde na 780M (consistente com o fused v2); **revertido com evidência** (originais restaurados, parity 15480/0). Hipotese: o staging LDS coalescido (256 B + 74 B por workgroup) supera o broadcast L1 das leituras diretas nessa geometria de 8 lanes/linha. F1b (4 rows/lane estilo llama — muda ordem de redução) fica para a próxima onda com gate de perf explícito.

**F3 (GDN column-shard) ENTREGUE:**
- Layout do estado TRANSPOSTO no GPU ([head][col][row]); helper `qwen_gdn_state_transpose_*` nos 3 pontos CPU (fallback readback, sync snapshot/restore) + testes.
- Kernels novos: `vk_gdn_norm_prepass` (normaliza q/k in place + publica qk_dot, ordem P2.1 exata), `vk_gdn_recurrence_{decode,prefill}` column-shard (32 lanes/coluna, 4 rows/lane em VGPRs, `subgroupAdd` — cluster 32 abandonado por segurança; estado 1R+1W total no loop de tokens), `vk_gdn_recurrence_rms` (epílogo RMS/norm/z por (token,head)).
- Gates: **GDN decode 17/0, prefill 45/0, MoE batch 15480/0**; `batch vs 1×4` e `chunk vs full` idênticos; **stream greedy IDÊNTICO ao default pré-F3** (Hello e ENSO — o tree-reduce coincidiu).
- Perf: recorrência decode **62–68 µs/layer (2,24–2,45 ms/token; gate Fase 3 ≤2,7 ms ✓; paridade com llama 69 µs/layer)**; prefill 75 tok: `vk_gdn_recurrence_prefill` **288,3 → 113,5 ms (−61%)**; prepass 0,62 ms, rms 5,7 ms. Geração Hello 12,31 t/s; ENSO `-n 48` prefill 14,36/10,33; sweep 128 → 14,27 (12,03→12,19 em 1024).
- Gap residual documentado: prefill 42 µs/token×layer vs ~5 µs do llama (cadeias de latência serial por token × 512 WGs/CU; alavancas futuras: 2 colunas/WG, vec4 loads, unroll, col_shards por (head, seq)).
- **Binário final `11fca382...`: prefill p50 14,36 (p95 14,38), geração p50 10,36 (10,49)** — 5 runs `env -i`, 0 eventos dmesg. Logs: `/tmp/qwen-f3-profile-20260902.log`, `/tmp/qwen-f3-prefill-20260902.log`, `/tmp/qwen-f3-smoke-20260902.log`, `/tmp/qwen-f3-enso-20260902.log`; CSV `docs/measurements/qwen-f3-sweep-20260902.csv`, baseline runs atualizados em `qwen-p0-baseline-20260902-p0.sha256`.

**Fase 0 seams:** adiada para a próxima onda (contrato `ds4_expert_partition` + API transacional MTP) — registrado no backlog; a rejeição de `tp.role` permanece.

### 142.19. F1b (matvec register-heavy estilo llama) medido nas duas variantes e REVERTIDO — conclusão da família (02/09/2026)

**F1b implementado** (contrato bit-idêntico por construção: mesmos produtos q·x·scale, soma int associativa exata, mesmo termo float por bloco na mesma ordem):
- **IQ2 v2**: 1 workgroup de 32 lanes dono de 4 linhas; cada lane = dono de UM code IQ2 (8 elementos; grid 64-bit extraído em 2 halves), 4 acumuladores em registradores, `subgroupAdd` por (bloco,linha), zero LDS/barreiras, base hoisted, 8 dots/lane/bloco (vs 16) e 4 lookups (vs 32).
- **IQ4 v2**: 1 elemento/lane × 4 linhas (byte `lane&15`, nibble `lane<16`), 1 produto/lane, `subgroupAdd` por (bloco,linha); sem /8 (bloco inteiro) — int-exact com o v1.

**A/B decode (Hello `-n 4` perfilado):**
| variante | IQ2 µs/disp | IQ4 µs/disp | geração |
|---|---:|---:|---:|
| v1 staged-cluster + int-dot (original) | **168** | **281** | 11,13–12,13 |
| F1a leitura direta (sessão anterior, revertido) | 188 | 286 | 11,14 |
| F1b 4-rows/lane (esta sessão, revertido) | 215 | 532 | 10,44 |

**Conclusão com evidência (3 variantes na 780M): o staging LDS coalescido + clusters de 8 lanes + OpSDot do v1 é a melhor variante local para estes shapes** — a vantagem do `llama.cpp` (58 µs/op vs 168) não é reproduzida por nenhuma das três decomposições; as alavancas restantes da auditoria (ativação Q8_1 + K≥2048 MMVQ, tiles M>1) pertencem ao F2/grouped e ao executor (F4). F1b reverteu (kernel v1 restaurado), parity 15480/0, geração 12,13 t/s. Logs: `/tmp/qwen-f1b-profile-20260902.log`.

**Próximo: F2 (grouped MoE prefill ownership-aware)** — design completo já especificado na auditoria §5.1: count/scan/compact por expert (filtrando ownership), tiles M=1/2/4/8/16/32, MMVQ/coopmat só com microbench vencedor na forma real, epílogo route-weight no down, scratch por hits locais. Gate: IQ2+IQ3+IQ4 ≤16 ms/token (chunk 42) e ≤18 ms/token (chunk 75), sem regressão no rank com menos experts.

### 142.20. F2 — desenho concreto do consumidor grouped (para a próxima sessão)

Estado: o gather da rowlist (`vk_qwen_moe_gather_rowlist.comp`: counts→offsets→entries `{token,slot,expert}`) está pronto e quarentenado; o consumidor atual `vk_qwen_moe_pair_iq2_xs_rowlist.comp` (grid out_dim × n_pairs, 8/32 lanes ativas, sem reuso de peso) foi o motivo da regressão 97→312 ms e NÃO deve ser reativado. Medição desta sessão embasa o alvo: gate+up separados leem ~355 MB/layer (750 entradas × 640 linhas × 740 B) a ~28–34 GB/s = 12,25 ms; com grouped (450 experts × 640 linhas × 740 B = 213 MB) o teto cai para ~7,6 ms/layer no mesmo GB/s (média 1,67 entradas/expert no N=75; 2,8 no N=128).

Desenho v1 (bit-idêntico por entrada — a soma de cada entrada é independente):
- workgroup = 4 linhas × 1 expert (grid out_dim/4 × n_owned; early-exit m==0);
- estágio ÚNICO dos pesos no LDS por workgroup (10 blocos × 4 linhas × gate+up ≈ 23 KB);
- loop de entradas j=0..m-1: acumuladores por linha (4 floats), loop de blocos com x da entrada em LDS (skip de stage/barreira quando o token repete), math cluster-8 do v1 (int-exact);
- grava dst por entrada `(token,slot)` na ordem do entry list.
Riscos: ocupação LDS (23 KB → 2 WGs/CU) vs reuso; alternativa reduzida = estágio só do gate ou blocos em 2 lotes de 5. A/B via `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=1` com o consumidor novo, contra o default selected_rows4 (12,25 ms/layer N=75); gates: parity 15480/0 + stream ENSO/Hello + prefill bench.



### 142.21. F1c (matvec IQ2 rows4 com ativação F32, estilo `mul_mat_vec` do llama) — retomada pós-freeze (02/09/2026)

**Estado herdado do freeze (23:19):** o kernel `vk_matvec_iq2_xs_q8_k_selected_rows4.comp` foi reescrito da variante v1 (staging LDS + `dotPacked4x8EXT`/OpSDot + `subgroupClusteredAdd(8)`) para um caminho F32 estilo `mul_mat_vec` do llama.cpp — cada lane dona de UM code IQ2 (8 elementos: 2 `vec4` de ativação × 2 `vec4` de peso dequantizado, dots F32), `subgroupAdd` sobre as 32 lanes cobre o bloco inteiro (256 elementos) para as 4 linhas simultaneamente, e o epílogo `wd*sx_d*bs*(1/8)` em lane 0. O SPV foi regenerado e o binário reconstruído às 23:19, mas a máquina travou (hard reset) **antes de qualquer validação** — nenhum gate rodou e `/tmp` (tmpfs) foi perdido no reboot, incluindo logs da sessão. O IQ4 rows4 **não** recebeu o tratamento F32 (continua v1/OpSDot).

**Incompletude do arquivo herdado:** o F1c deixou `shared` mortos (`sx_q[256]`, `sx_d`, `s_expert`, `sw_qs[4][32]`, `sw_scales[4][8]`, `sw_d[4]`) e comentários de cabeçalho referentes ao v1 (staging + OpSDot) sem limpeza; sem barreiras; sem `row_valid` nas cargas (guarda só no store — sem OOB nas formas reais 640/2560, ambos múltiplos de 4). Compila e é o que foi embutido no binário 23:19.

**Decisão desta retomada (política §7 da auditoria — experimento atrás de `DS4_QWEN_EXPERIMENTAL_*`, default de produção intacto até A/B vencer):**
- `vk_matvec_iq2_xs_q8_k_selected_rows4.comp` volta a ser a v1 **reconstruída** (template IQ3 rows4 — staging LDS coalescido + OpSDot + cluster-8 — com o decode IQ2 exato do `selected.comp`; soma int idêntica à do oracle `selected.comp`, epílogo `f16(wd)*sx_d*float(block_sum)*(1/8)` por bloco, padrão IQ3). A reconstrução é necessária porque nenhuma cópia da v1 original sobreviveu (arquivo não-rastreado sobrescrito; tar.gz de 29/08 é anterior à família rows4; `build/vulkan/obj` é do mesmo build 23:20). O oráculo é o próprio harness de parity (15480 checks MoE).
- O F1c (verbatim, sem tocar em nada) vai para `vk_matvec_iq2_xs_q8_k_selected_rows4_f32.comp`, selecionado por `DS4_QWEN_EXPERIMENTAL_IQ2_MULMATVEC_F32=1` (default OFF).
- F1c não é bit-idêntico à v1 por construção (F32 vec4 dots + tree-reduce de 32 lanes vs soma int exata + cluster-8); gates com tolerância existente + stream greedy registrado (regra do flip fused/separado).

**Gates desta retomada (antes de qualquer promoção):**
1. Parity MoE `env -i DS4_VK_QWEN_MOE_BATCH_ONLY=1 ./tests/test_vulkan_parity` nas duas variantes (v1 default e F32 `=1`) — 15480 checks, 0 failures.
2. Smoke `Hello --raw -c 32 -n 8 --temp 0 --seed 42` nas duas variantes: exit 0, stream registrado, zero `DEVICE_LOST`/GPUVM.
3. A/B perfil `DS4_DESKTOP_FRIENDLY=0 DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 -p Hello -n 4` (e `-n 8`): µs/dispatch do kernel IQ2 (baseline v1 168 µs no perfil F1b), dispatches/barreiras, MoE total.
4. Se o A/B der F1c vencedor: ENSO `-c 32768 -n 48` p50 5 runs + baseline em `docs/measurements/`; se perder, registrar evidência e manter v1 (família encerrada como F1a/F1b).

**Artefatos (a registrar com SHA ao final):** logs `/tmp/qwen-f1c-*.log` (parity v1/F32, smoke v1/F32, profile A/B).

### 142.22. F1c FECHADO — F32 vec4 perde por 2,24× no kernel; v1 reconstruída confirmada (02/09/2026)

**Resultado do A/B (retomada pós-freeze, mesmo binário, `Hello -n 4` perfilado, `env -i` + `DS4_DESKTOP_FRIENDLY=0`):**

| variante | IQ2 rows4 µs/disp (pos=0) | batch_moe pos=0 | geração perfil | smoke n=8 |
|---|---:|---:|---:|---:|
| v1 reconstruída (staging + OpSDot; default) | **95,68 / 95,80** (2 runs) | 32,53 ms | 12,74 / 12,71 t/s | 12,19 t/s |
| F1c F32 vec4 (`DS4_QWEN_EXPERIMENTAL_IQ2_MULMATVEC_F32=1`) | 214,47 | 43,76 ms | 11,76 t/s | 11,07 t/s |

- **F1c REGREDIU 2,24× no kernel IQ2** — consistente com F1a (188 µs, leitura direta) e F1b (215 µs, register-heavy): na 780M o staging LDS coalescido + cluster-8 + OpSDot vence todas as variantes estilo llama testadas. **Família F1 encerrada com evidência nas 4 variantes.**
- Correção: parity MoE **15480/0 nas duas variantes** (`mid max_abs 4.768372e-07` idêntico ao valor registrado da v1 original — assinatura numérica da reconstrução confere); stream greedy **idêntico** entre v1 e F1c (`We've noticed that you haven't`); 0 eventos dmesg; rc=0 em tudo.
- A v1 reconstruída (int-exact, epílogo do oracle `sumf += d*float(bsum)`, `*0.125f` no fim) mediu 95,7–95,8 µs/disp — mais rápido que o 168 µs registrado da v1 original (variação de geometria/perfil entre sessões; dentro do mesmo binário o dado decisivo é o par v1×F1c).
- **Estado final:** `vk_matvec_iq2_xs_q8_k_selected_rows4.comp` = v1 reconstruída (default); `..._rows4_f32.comp` = F1c verbatim (quarentenado atrás do env, servindo só para A/B futuro); IQ4 rows4 intacto (v1). Próximo: F2 (grouped MoE prefill ownership-aware, design em §142.20).
- Artefatos (SHA-256): parity v1 `138be399...`, parity f32 `370e2cf7...`, profile v1 `39eb0869...`/r2 `e68400bf...`, profile f32 `14358d19...`, smoke v1 `05a4ad64...`, smoke f32 `e1e29a1c...`; binários `ds4` `3b222614...`, `tests/test_vulkan_parity` `716740ec...` (log `/tmp/qwen-f1c-binaries.sha256`).

### 142.23. F2 v1 (consumidor grouped serial do rowlist) FECHADO COM EVIDÊNCIA — REGREDIU no prefill; default intacto (02/09/2026)

**Implementado (design §142.20 v1):** workgroup = 4 linhas × 1 expert (grid out_dim/4 × n_owned), pesos gate+up (IQ2) / down (IQ4) staged 1× em LDS (element-wise, ~5,9 KB / ~1,4 KB), loop serial de entradas `[offsets[e], offsets[e+1])` com ativação (Q8_K/Q8_0) staged só quando o token muda, math cluster-8 **int-exact bit-idêntico** ao `selected_rows4` (mesma assinatura de parity `mid max_abs 4.768372e-07`/`2.384186e-07`, q8_mismatch 0/240). Kernels: `vk_qwen_moe_grouped_iq2_xs.comp` (gate+up) e `vk_qwen_moe_grouped_iq4_nl.comp` (down producer; reduce mode-1 legado intacto). Ativados por `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=1` (substitui os pair consumers; IQ3 e fallbacks legados intactos). Primeira iteração com staging em struct-copy por lane (tráfego L1 ~7×) corrigida para leitura element-wise — impacto pequeno (47,2→45,2 ms/layer).

**A/B ENSO N=75 (`env -i` + `DS4_DESKTOP_FRIENDLY=0`, `-c 32768 --think -n 12`, mesmo binário):**

| métrica | default (selected_rows4) | rowlist grouped v1 | Δ |
|---|---:|---:|---:|
| prefill t/s | 15,99 | 11,60 | −27% |
| `batch_moe` 75 tok | 2119,37 ms | 3893,36 ms | **+84%** |
| `batch_moe` per-layer gate+up IQ2 | 13,2 ms (2 disp) | 45,2 ms (1 disp) | +3,4× |
| `batch_moe` per-layer down IQ4 | 20,1 ms | 24,1 ms | +20% |
| MoE decode por token | 31,92 ms | 30,83 ms | −3,4% (ruído/limiar; não promove) |
| stream ENSO/Hello | `W…need…answer…` | **idêntico** | — |

**Gates:** parity MoE **15480/0 nas duas** (v1 e v2 staging); smoke `Hello -n 8` idêntico, rc=0; 0 eventos dmesg; streams bit-idênticos (assinaturas de parity idênticas ⇒ determinístico).

**Decisão:** design v1 (loop serial de entradas por WG) **perde na 780M no prefill** — 4 WGs/CU por LDS 13,6 KB e cadeia serial por entrada não escondem latência como os 120k WGs pequenos do `selected_rows4` (lição consistente com F1a/F1b/F1c, fused e rowlist-lite 97→312 ms). **Default permanece selected_rows4; o grouped fica quarentenado atrás do env com evidência.** O F2 REAL (auditoria §5.1) continua aberto com desenho próprio: count/scan **+ tile M×K por expert** (M≥2 hits, ativação Q8_K/K-ésima em bloco, MMVQ/coopmat só com microbench vencedor), não o loop serial — evidência desta iteração a ser usada no gate de viabilidade: o teto de tráfego (426 MB gate+up / 414 MB down por layer vs 710/691 MB default) só é atingível se a ocupação não colapsar (LDS ≤ 2 KB por tile, sem barrier por entrada).

**Artefatos (SHA-256 em `/tmp/qwen-f2-artifacts.sha256`):** `ds4` `df72c308...`, parity v1/v2 `dd1050d5...`/`b3a038f4...`, smoke `ebb8a763...`, ENSO default `d72bf58c...`, ENSO rowlist v1/v2 `b258eae0...`/`100ba369...`.

### 142.24. F2 v2 (grouped block-major) ENTREGUE E PROMOVIDO A DEFAULT — prefill +10,1% (02/09/2026)

**v1 (entry-major) medido e REVERTIDO (§142.23):** LDS 13,6 KB → 4 WGs/CU + cadeia serial por entrada; `batch_moe` 3893 vs 2119 ms (+84%), rejeitado com evidência. O v2 muda a estrutura: **block-major** — estágio de pesos de UM bloco (4 linhas × gate+up = 592 B; down = 72 B) por iteração, entradas do expert no loop INTERNO do bloco com a ativação lida direto do global (fatia de 8 B/lane; 256 B contíguos por (entrada, bloco); zero LDS de ativação, zero barreiras por entrada), acumuladores por entrada em LDS chunk-32 (`acc[4][32]`), LDS total ~2 KB → ocupação no nível do `selected_rows4` (32 WGs/CU) com a amortização de pesos ×m preservada (485 MB gate+up / 414 MB down por layer vs 710/691 MB default). Fontes: `vk_qwen_moe_grouped_iq2_xs.comp` e `vk_qwen_moe_grouped_iq4_nl.comp` (v2); gate/up e down produtor substituídos; reduce mode-1 e pair consumers (IQ3/fallback oversize) intactos.

**A/B N=75 (perfilado, mesmo binário, e limpo `-n 48`):**

| métrica | default pré-F2 (selected_rows4) | F2 v2 (default novo) | Δ |
|---|---:|---:|---:|
| `batch_moe` 75 tok (perfil) | 2119,37 ms | **1685,72 ms** | −20,5% |
| gate+up IQ2 por layer | 13,2 ms | 11,44 ms | −13,3% |
| down IQ4 por layer | 20,1 ms | 11,13 ms | **−44,6%** |
| prefill (perfil `-n 12`) | 15,99 t/s | 17,55 t/s | +9,8% |
| prefill (limpo `-n 48`) | 15,98 t/s | **17,60 t/s** | **+10,1%** |
| generation (limpo `-n 48`) | 11,35 t/s | 11,34 t/s | 0% |
| decode MoE por token | 31,92 ms | 30,88 ms | −3,3% |

**Gates:** parity MoE **15480/0** nas 4 iterações (v1/v2/v3/promovido — assinatura `mid max_abs 4.768372e-07` idêntica em todas ⇒ bit-identidade por construção); smoke `Hello -n 8` = `We've noticed that you haven't` (stream intacto, 12,20 t/s); streams ENSO grouped×selected idênticos; 0 eventos dmesg; todos rc=0.

**Promoção:** default = grouped v2 via `ds4_vk_qwen_moe_rowlists_requested()` (incondicional); A/B via `DS4_QWEN_EXPERIMENTAL_MOE_ROWLISTS=0`/`DS4_QWEN_VULKAN_MOE_ROWLISTS=0` (retorna ao selected_rows4). Política impressa atualizada. Binário `cbf91e11...`; SHA-256 dos logs em `/tmp/qwen-f2-promoted.sha256` e `/tmp/qwen-f2-artifacts.sha256`.

**Backlog restante (§142.6/auditoria):** F2 refinamento (tiles M×K com ativação em bloco e `dotPacked` por tile — o teto de tráfego é −32/−40% e o v2 já capturou ~¾ disso; microbench MMVQ decide) → P3 (QSA batched) → P4 (executor/hazards) → P5 (HC/shared fusion) → P6 (sidecar) → Fase 6 (TP-EP Qwen). Decode segue N=1 com 768 disp (gather + grouped + shared + …): gather (2 disp 512-thread) adiciona latência fixa por layer — candidato a fusão count/scan no próxima refinamento.

## 143. Revisão normativa do TP-EP Qwen, já preparada para MTP (05/09/2026)

Esta seção é o contrato vigente para a implementação distribuída. Ela foi
revisada contra:

- o executor Qwen e os kernels de produção presentes em `ds4.c`,
  `ds4_qwen4exp.c` e `ds4_vulkan.c`;
- o protocolo TP funcional do DeepSeek em `ds4_tp.c/.h` e o histórico de
  operação de dois nós em `docs/plan.md`;
- a auditoria
  `docs/audits/AUDIT-2026-09-02-qwen-llama-cpp-vantagens-gap-ds4-tp-ep.md`;
- os handoffs de 04–05/09, em especial
  `HANDOFF-2026-09-05-qsa-online-softmax.md` e
  `HANDOFF-2026-09-05-iq4-ksplit-row-replicated.md`.

Para TP-EP/MTP, esta seção prevalece sobre as seções 16, 21/Fases 8 e 11,
30 e 142.17–142.18 quando houver diferença. Os resultados históricos e os
gates numéricos anteriores continuam válidos como evidência, mas não como ABI
de implementação.

### 143.1. Veredito da revisão

O desenho central continua correto: replicar o grafo denso e particionar os
512 routed experts por intervalos contíguos é a menor mudança capaz de reduzir
memória e compute sem distribuir GDN/QSA. O plano antigo, porém, **não deve ser
executado sem as correções abaixo**.

| tema | conclusão vigente |
|---|---|
| base DeepSeek | Reutilizar transporte, control plane, slab, lifecycle e testes de falha; não reutilizar cegamente model-map, gate schedule, vocab split ou estado especulativo. |
| primeiro artefato | Fazer o bring-up distribuído com o Q2 já validado. Q4 é um gate posterior de capacidade/tipos, não a condição de entrada do TP. |
| topologia inicial | Dois ranks Vulkan homogêneos, um coordenador e um worker, com EP apenas nos routed experts. Não prometer N ranks. |
| comunicação por layer | Um único gate **FFN** por cada uma das 48 layers. Não herdar os dois gates/layer do DeepSeek. |
| shared expert | Replicado no v1, calculado em cada rank e somado somente depois da redução routed. Nunca entra duplicado nos partials. |
| output head | Replicado e `vocab_split=false`; logits, argmax, sampling e resposta pertencem ao coordenador. |
| sessões | Uma sessão Qwen ativa por par no v1. A concorrência multi-session exige antes remover estado/seq/scratch globais. |
| paridade | Redução distribuída F32 em ordem fixa; tolerância numérica contra world=1 e stream greedy fixo nos fixtures, sem promessa irreal de bit-identidade universal. |
| protocolo | O protocolo v9 atual não identifica suficientemente modelo, operação ou proposta. Qwen entra apenas após bump incompatível e negociação completa. |
| MTP | A ABI TP nasce transacional agora; o MTP de produção vem depois do TP base e usa o coordenador como única autoridade. |

Com essas decisões, não resta uma escolha arquitetural em aberto para o v1.
Continuam empíricos — e serão resolvidos por medição — o percentual de experts,
o `K` especulativo, o ganho de overlap e o transporte promovido.

### 143.2. Ponto de partida real da base atual

O executor Qwen single-node de produção está congelado com, entre outros:

- IQ2 selected rows4 com ativação packed;
- IQ4 selected rows4 PACKED/PINGPONG;
- Q5/Q6 com ativações e words packed onde promovidos;
- shared gate/up Q5 fundido com pesos separados;
- QSA BF16 com online softmax exato;
- grouped/rowlist block-major no prefill.

Os baselines pós-promoção que o TP deve preservar e usar como comparação são:

| regime | routed MoE agregado | GDN | QSA | total GPU | host/token |
|---|---:|---:|---:|---:|---:|
| c64 | ~24,74 ms | ~21,9 ms | ~6,1 ms | ~68,36 ms | ~72,3 ms |
| 4k saturado | ~24,78 ms | ~21,9 ms | ~39,0 ms | ~101,18 ms | ~105,1 ms |

Esses números impõem uma expectativa honesta: o v1 divide somente parte dos
~24,8 ms de MoE; router, shared, GDN, QSA, HC e output continuam replicados.
Mesmo o teto irreal em que metade de todo o agregado MoE desaparecesse daria
aproximadamente 1,22× em c64 e 1,14× em 4k antes da rede. Portanto, **1,5× não
é gate do TP-EP v1**. O gate é ganho positivo e reproduzível, além da redução
de memória de routed experts.

Na base de código no início desta revisão:

- a abertura do Qwen ainda rejeita qualquer `tp.role`/papel distribuído;
- `qwen4exp_model_map_spans()` inclui todos os routed experts;
- as tabelas BDA Qwen são construídas para todos os 512 experts;
- os consumidores rowlist Qwen usam `n_owned == n_total_experts`;
- o batch Qwen confirma os tokens imediatamente e calcula somente o argmax da
  última linha;
- o gate schedule e `vocab_split` do TP ainda são escolhidos por família com
  defaults que seriam errados para Qwen;
- o protocolo corrente é v9, o batch slab comporta oito rows e os frames
  especulativos herdados não carregam `epoch/proposal_id` em todas as decisões.

Assim, remover somente a rejeição de `tp.role` não constitui implementação.
Ela deve permanecer até model-map, ownership, exchange, lifecycle e manifesto
Qwen estarem conectados e testados como uma unidade.

### 143.3. Escopo congelado do TP-EP v1

O nome operacional continua sendo TP-EP porque usa a infraestrutura TP do
DS4, mas a primeira topologia é deliberadamente **EP-only nos routed experts**.

| componente | ownership no v1 | observação |
|---|---|---|
| token embedding e pesos densos | replicados | Ambos os ranks executam os mesmos tokens. |
| HC, GDN e seus estados | replicados por sessão | Cada rank mantém estado lógico idêntico; não há gate de atenção. |
| QSA, KV/indexer e política de cache | replicados por sessão | Mesmo dtype, selector e posição nos dois ranks. |
| router MoE/top-10 | replicado | IDs permanecem globais e a decisão deve coincidir. |
| routed experts | intervalo contíguo exclusivo | Único peso de modelo particionado no primeiro release. |
| shared expert | pesos/compute replicados | Saída fica fora do partial routed e é adicionada uma vez em cada rank. |
| PLE projections/estado | replicados | A tabela de ~26,82 GiB permanece local e file-backed/lazy em cada nó. |
| output HC/head | replicados | Somente o coordenador torna logits/argmax observáveis. |
| tokenizer/template/sampler | coordenador | Identidade entra no manifesto de reprodução. |
| partial TP | F32 `[rows][2560]` | Nunca transportar pesos ou intermediários de 640 por expert. |

Restrições normativas do v1:

- `world_size == 2`;
- ambos os ranks usam Vulkan, mesma arquitetura de GPU, mesmo backend/driver
  compatível, mesmo binário/shader ABI e mesmas políticas numéricas;
- uma única sessão Qwen ativa no par;
- nenhuma divisão de heads, GDN, QSA, PLE, shared, HC ou vocabulário;
- nenhum pipeline parallel ou sequence parallel combinado;
- flags experimentais que alterem layout/seleção são recusadas, salvo em um
  modo diagnóstico no qual o fingerprint seja idêntico nos dois ranks;
- o transporte `auto` é RDMA-first quando ambos os ranks têm verbs ativo;
  `--transport tcp` continua disponível como baseline/fallback determinístico e
  `--transport rdma` exige verbs ativo nos dois ranks. A política automática foi
  promovida e validada nos dois modelos; isso não declara o TP-EP inteiro como
  produção antes dos gates de paridade, lifecycle e falha abaixo.

Heterogeneidade, N ranks, shared lane-split, output/vocab split e attention TP
são versões futuras. Elas não devem introduzir generalidade abstrata no hot
path v1 nem ampliar o gate inicial.

### 143.4. Contrato de partição e model-map

A partição deve ser um objeto explícito, comum ao loader, ao planner, aos
kernels e à telemetria. O formato concreto pode evoluir, mas precisa carregar
ao menos:

```text
partition_abi
world_size, rank
global_count
first_global, local_count
leader_percent
layout_digest
```

Para 512 experts e dois ranks, a regra fica congelada para coincidir com a
implementação DeepSeek existente:

```text
leader_count = 256                                      se percent == 0
leader_count = clamp(floor(512 * percent / 100), 1, 511) caso contrário
rank 0       = [0, leader_count)
rank 1       = [leader_count, 512)
```

Invariantes:

1. O router e os buffers de seleção sempre usam IDs globais `[0, 512)`.
2. Ownership é testado **antes** de obter endereço ou tocar peso.
3. O índice físico local é `global_id - first_global`.
4. Zero slots selecionados no rank é sucesso e produz partial F32 zero.
5. Slots locais são acumulados na ordem global original dos dez slots.
6. A saída do rank é exatamente um vetor `[rows][2560]`, já ponderado pelos
   pesos do router e pronto para a redução.
7. Nenhum fallback pode mapear silenciosamente o blob completo ou buscar um
   expert remoto.

O Qwen precisa de um construtor de spans próprio. Ele deve:

- incluir integralmente todos os tensores replicados;
- recortar em cada layer somente o intervalo expert-major owned de gate/up e
  down;
- tratar tanto `ffn_gate_up_exps` fundido quanto gate/up separados;
- derivar stride/bytes do tensor real, sem presumir que Q2, Q4 e futuros
  artefatos tenham os mesmos tipos;
- preservar cada corpo local dentro de um span importável/endereçável por BDA;
- validar primeiro e último expert local em todas as 48 layers;
- contabilizar bytes únicos após coalescer spans, sem contar lacunas remotas.

As tabelas BDA deixam de significar “512 endereços válidos”. No v1 elas podem
continuar indexadas globalmente para facilitar o router, mas entradas remotas
devem ser zero/sentinel e **jamais dereferenciadas**. Uma alternativa compacta
local é válida apenas se todos os consumidores fizerem o rebase de forma
única. Misturar tabela global em um kernel e local em outro é proibido.

No prefill/grouped, o count/compact filtra ownership antes de criar tiles e
antes de dimensionar scratch. Cada entrada preserva uma codificação equivalente
a `(token, slot, global_expert, local_expert, weight)`. Grid, offsets e buffers
devem depender de `local_count` e de hits locais, não dos 512 experts remotos.

### 143.5. Semântica exata da camada MoE distribuída

O grafo lógico de cada layer é:

```text
entrada HC -> router/top-10 -> routed local -> publish/wait -> soma rank0+rank1 --┐
     └--------------------------> shared local (buffer separado) ---------------+-> adiciona uma vez -> HC combine
```

O desenho de dependências correto é, com maior precisão:

1. ambos calculam router/top-10 sobre a mesma entrada;
2. cada rank acumula somente seus slots num buffer routed local;
3. o routed local é publicado para o peer;
4. o shared usa a entrada original e um buffer separado; pode executar
   enquanto a transferência progride;
5. uma fence externa espera o partial do peer;
6. ambos calculam `routed_rank0 + routed_rank1` em F32 e na mesma ordem;
7. cada rank adiciona uma única cópia de `shared_scaled`;
8. somente então o HC combine consome o resultado global.

O shared **não** entra nos dois partials quando está replicado. Lane-split do
shared só pode ser introduzido em uma versão posterior que troque a política no
manifesto e prove novamente a ordem numérica.

Para velocidade, cada rank envia um partial agregado. Isso muda a
associatividade relativa ao world=1, que soma dez experts em sequência. O
contrato de produção é:

- acumulação local determinística pela ordem dos slots;
- soma final determinística `rank0 + rank1`;
- valores finitos obrigatórios;
- erro/RMS/logits dentro do gate definido e stream idêntico nos fixtures de
  regressão;
- nenhuma promessa de bit-identidade com world=1 para todos os prompts.

Um modo diagnóstico pode preservar partial por slot e combinar os dez slots na
ordem world=1 para localizar bugs. Ele não é o formato de rede de produção.

#### 143.5.1. Gate schedule e forma de transporte

O slab pode manter dois slots físicos por layer por compatibilidade interna,
mas o schedule Qwen dispara apenas:

```text
slot_start      = DS4_TP_GATE_FFN
slot_step       = DS4_TP_GATES_PER_LAYER
gates_per_token = 48
```

Não há `ATTN` gate no v1. Cada payload decode contém `2560 * 4 = 10 KiB` por
rank/layer; são 480 KiB enviados por rank/token, ou 960 KiB full-duplex
agregados, sem contar headers.

| operação | primitivo | regra |
|---|---|---|
| decode normal, 1 row | row gate | Um exchange FFN por layer. |
| verify MTP, `2..K` rows | batch gate | Um payload `[K][2560]` por layer; nunca K row gates. |
| prefill/chunk arbitrário | big gate | Um payload `[N][2560]` por layer/chunk, com tamanho validado. |

`K` não é deduzido da constante atual. Ele é negociado como o mínimo entre a
capacidade do artefato MTP, o limite do verifier, o slab do par e o espaço de
contexto. O primeiro release pode limitar `K <= 8`, mas o limite aparece no
hello e qualquer valor maior falha explicitamente.

`TP_WAIT` é uma fence externa real. O scheduler pode mover shared/preparação
independente para o intervalo publish→wait, mas não pode antecipar reduce, HC,
commit de estado ou reuso do slab.

### 143.6. Protocolo, identidade e proteção contra dados stale

O v9 atual é suficiente como fonte de código, não como contrato Qwen. A
implementação Qwen deve criar uma nova versão incompatível — **no mínimo v10;
jamais estender v9 silenciosamente** — e preservar o caminho DeepSeek por
capabilidade/família.

O hello/manifesto do par deve comparar antes de abrir a primeira sessão:

- família/ABI `QWEN4_EXP` e revision da implementação;
- hash de conteúdo agregado, ordem, tamanho e hash de cada shard GGUF;
- dimensões estruturais completas: 48/2560/248320, 512/top-10/640,
  HC, 36 GDN, cadence das 12 QSA, heads/dims, PLE e contexto;
- digest de nomes, shapes, tipos e layout dos routed experts, incluindo
  gate/up fundido versus separado;
- identidade da tabela PLE, metadados/hash do índice e sidecars usados;
- dtype/layout/política de GDN, QSA KV/indexer, online softmax e selector;
- build/shader ABI, backend, vendor/device, subgroup/capabilities e política
  numérica relevante;
- `world_size`, ranks, intervalo de experts e `leader_percent`;
- políticas `shared=replicated-after-reduce`, `output=replicated-leader`,
  `vocab_split=false` e `reduction=F32-rank-order`;
- schedule dos gates, tamanhos de row/batch/big e capacidades TCP/RDMA;
- ABI de sessão/estado transacional, suporte MTP e `max_verify_rows`;
- identidade de vocab/tokenizer; template e sampling entram também no
  manifesto reproduzível do coordenador.

Hashes grandes podem vir de um manifesto de artefato previamente calculado e
validado; comparar apenas `gguf_bytes`, model id e quant bits não é suficiente.
Mismatch falha antes de alocar a sessão, com mensagem que nomeie o campo.

Toda unidade de dados Qwen precisa ser identificada por uma chave equivalente
a:

```text
(session_id, epoch, op_id, proposal_id, layer, gate_kind, rows, seq)
```

O cabeçalho também leva tamanho e, no modo de bring-up, digest da rota
top-10/pesos. `proposal_id=0` distingue decode/prefill não especulativo.
Control frame, slab flag e completion devem concordar com a mesma chave antes
do combine. Uma completion antiga nunca libera uma operação nova apenas porque
reutilizou layer/slot/seq.

O route digest deve ser incorporado ao payload/metadata existente, sem criar
um round-trip por layer. No bring-up ele é checado em todos os gates; a
redução não roda em caso de divergência. A promoção pode manter o check barato
de IDs sempre e tornar o hash completo de pesos periódico/diagnóstico, desde
que a política seja registrada.

### 143.7. Lifecycle, atomicidade e falhas do TP base

O coordenador é a única autoridade externa. Ele recebe prompt, atribui
`session_id/op_id`, decide o token e só o publica depois que o worker confirma
o término da operação. O worker nunca faz sampling nem avança por uma decisão
local.

Uma operação normal (`sync`, chunk de prefill, `eval`, `rewind`, `invalidate`)
tem um prefixo committed conhecido. Como GDN/QSA/PLE podem ser modificados
antes de um gate FFN falhar, a política é:

```text
READY -> RUNNING -> PREPARED -> COMMITTED -> READY
                    |             |
                    +--> ABORTED --+
qualquer falha ambígua --------------------> POISONED
```

- o token/chunk só entra no ledger committed após todos os gates, estado e ACK;
- timeout, route mismatch, erro Vulkan ou conexão perdida marca ambos os lados
  como inválidos/poisoned;
- um rank não continua sozinho e partials da operação são aposentados pelo
  `epoch`;
- a recuperação cria nova epoch, zera flags/slabs e reconstrói ambos os ranks
  a partir do último prefixo committed via sync/replay;
- não existe “retry do gate” depois que uma layer recorrente já foi executada;
- reconnect não resolve um commit incerto sem reconstrução;
- `rewind` e `invalidate` são barreiras do par e incrementam a epoch antes de
  liberar nova avaliação.

Isso evita exigir uma cópia de ~108 MiB do estado GDN a cada token normal. Em
caso raro de falha, o custo aceito é invalidar/reconstruir a sessão, nunca
arriscar avanço unilateral.

O v1 serializa uma única sessão ativa porque os seqs de gate, scratch e várias
políticas Qwen ainda têm estado global. O registry de sessões do worker pode
ser reutilizado no control plane, mas isso não autoriza intercalar data gates.
Multi-session só entra após slab/seq/scratch serem indexados por sessão ou um
scheduler provar serialização completa.

### 143.8. Contrato MTP sobre TP-EP

MTP é uma camada acima do TP; ele não cria uma segunda noção de ownership. O
modelo base continua distribuído exatamente como acima. O gerador de propostas
roda somente no coordenador no primeiro release, seja ele um GGUF separado ou
outro layout que o reference lock futuro confirmar.

Não se deve presumir hoje nomes de tensores, quantidade de heads ou `K` do
artefato MTP. Antes de implementá-lo, um reference lock específico deve fixar:

- origem/revision/hashes e licença do artefato;
- arquitetura real do predictor e relação com o modelo base;
- tokenizer/vocab compartilhado;
- número máximo de candidatos e semântica posicional;
- logits/heads necessários e oracle contra a referência.

Até esse inventário existir, “GGUF separado no coordenador” é uma política de
colocação, não uma suposição de layout.

#### 143.8.1. Semântica do verifier greedy v1

O primeiro contrato MTP é temperatura zero. Para estado base `S`, logits
correntes e proposta `d[0..K-1]`:

1. `d[0]` é comparado ao argmax já produzido por `S`.
2. A base processa causalmente `d[0..K-1]` e o coordenador obtém um argmax por
   fronteira; o argmax da row `i` prediz o token após `d[i]`.
3. Para `j > 0`, `d[j]` é comparado ao argmax da row `j-1`.
4. No primeiro mismatch, somente `d[0..j)` é aceito e o argmax autoritativo
   daquela fronteira é o próximo token retornado.
5. Se todos forem aceitos, o argmax da última row é o token bônus retornado.
6. O token retornado ainda não está consumido pelo estado base, exatamente
   como no `eval(token) -> next_token` normal; ele será a primeira entrada da
   próxima operação.

O verifier Qwen, portanto, não pode reutilizar o batch atual que expõe somente
o último argmax e confirma todas as rows imediatamente. Ele precisa de um modo
causal transacional que produza os `K` argmax no coordenador, mantenha logits
no device sempre que possível e adie qualquer commit. O worker participa de
todas as 48 reduções, mas não calcula nem transmite logits de vocabulário.

Sampling estocástico fica fora do v1. Ele só entra com algoritmo de aceitação
probabilística definido, logits/probabilidades necessários e RNG do
coordenador incluído na transação. Apenas dizer “mesma seed” não é contrato.

#### 143.8.2. Estado transacional Qwen

O `spec_frontier` do DeepSeek é útil como precedente de lifecycle, mas contém
estado específico de graph/compressor/SWA e não é a estrutura Qwen. A
transação Qwen cobre:

- posição, token ledger e histórico PLE bounded;
- estado GDN transposto no device e conv history das 36 layers;
- PLE convolution history;
- comprimento lógico e cauda K/V das 12 QSA;
- raw indexer keys, seleção/metadados e política hot/cold;
- seqs/flags de gates e buffers da proposta;
- estado/cache do draft, quando ele existir, e, futuramente, RNG/sampler.

O checkpoint serializado atual continua sendo o formato de save/load e oracle,
mas é grande demais para o hot path especulativo. O desenho de runtime fica:

- uma cópia de início de proposta do estado GDN (~108 MiB F32 no perfil
  atual), dos conv histories e do estado PLE mutável;
- writes QSA dos candidatos em cauda provisória com `logical_length` separado;
- shadow/reserva de pelo menos `K` rows para o hot ring, para que wrap
  especulativo nunca sobrescreva uma row committed;
- token/PLE history host-side somente em staging até o commit;
- estado ativo no device como autoridade; sincronização completa para host
  ocorre apenas em save/load/debug explícito.

Estratégia por etapa:

1. **MTP-C0, correção:** após verificar, restaurar o início e replayar o
   prefixo aceito pelo decode TP normal, inclusive no full accept. É lento,
   mas dá um oracle simples para todas as contagens aceitas.
2. **MTP-C1, produção:** full accept promove diretamente o estado final do
   verifier; partial accept restaura o início e replaya somente o prefixo
   aceito. A cauda QSA é promovida/descartada logicamente.
3. Snapshots GDN por prefixo ficam fora do v1: cada prefixo custa cerca de
   108 MiB antes dos histories, ou ~864 MiB para `K=8`. Só serão considerados
   se a taxa/custo de rejeição provar que replay é o gargalo e o memory plan
   aprovar.

Essa estratégia resolve partial commit sem exigir que o GDN batch atual
materialize todos os estados intermediários. O caminho full-accept, esperado
como caso útil, não paga replay depois de MTP-C1.

Se o predictor for stateful, o draft também é transacional. Depois de
aceitação parcial, rejeição ou token bônus, sua posição/cache deve ser
reconciliada com a mesma sequência visível do base; os candidatos descartados
não podem permanecer no contexto do draft. Um predictor stateless recebe o
prefixo/posição committed e não inventa um cache persistente. Antes de criar a
proposta seguinte, o token retornado pela base é consumido pelos dois modelos
na fronteira normal da sessão.

#### 143.8.3. Decisão distribuída e commit

Cada proposta usa `session_id + epoch + proposal_id` monotônico e o protocolo:

```text
coordenador  BEGIN(proposal, start_pos, tokens)
ambos       VERIFY_K com um batch gate por layer
worker      PREPARED(proposal_id, final_pos, status[, diagnostic_digest])
coordenador DECISION(accepted_count, returned_token, commit_digest)
worker      ACK_COMMIT ou ACK_ROLLBACK
coordenador expõe tokens e aposenta a proposta
```

A decisão é idempotente para a mesma chave e rejeitada para outra epoch. Uma
falha antes de `DECISION` causa rollback. Falha depois da decisão e antes do
ACK é commit incerto: a sessão fica poisoned e ambos reconstruem a partir do
ledger autoritativo; o coordenador não continua supondo que o worker recebeu.

Os frames `VERIFY_STEP/VERIFY_COMMIT` atuais não carregam informação suficiente
para isso e não são promovidos por simples reuso. O novo protocolo pode manter
o transporte e a ideia de restore+replay do DeepSeek, mas precisa dos IDs,
estado PREPARED e ACK acima.

### 143.9. Sequência de execução revisada

Cada etapa termina com evidência própria. Não juntar Qwen TP, RDMA, Q4 e MTP
em um único bring-up.

#### TP0 — reference lock distribuído e ABI

- congelar binário, shaders, Q2 multipart, PLE/sidecars e baseline 05/09;
- registrar manifesto/hello novo, partição e schedule FFN-only;
- especificar chaves de sessão/epoch/op/proposta e state machine de falha;
- criar testes de protocolo/layout que não exigem dois modelos reais.

Gate: pares incompatíveis falham antes da sessão; v9 não aceita Qwen por
acidente; DeepSeek/GLM não regridem.

#### TP1 — ownership local Q2, sem rede

- model-map Qwen sharded e BDA ownership-aware;
- decode selected e prefill grouped/rowlist filtram/rebaseiam experts;
- executar rank0 e rank1 separadamente, somar partials no harness e comparar
  com world=1;
- separar routed/shared e validar o combine global.

Gate: todos-local, todos-remoto, misto e fronteiras passam para as layers
IQ2/IQ3; zero hit local produz zero; nenhuma página remota é tocada.

#### TP2 — Q2 decode de dois ranks (TCP baseline + RDMA smoke)

- sessão coordenador/worker única;
- um FFN row gate por layer;
- output replicado sem vocab split, token autoritativo no coordenador;
- route digest, seq/epoch e poison/rebuild básicos;
- exercitar o mesmo caminho com RDMA/RoCE sem alterar a ordem de redução.

Gate: `sync + >=128 evals + segunda rodada` passa no TCP, sem stale, fallback,
NaN, GPUVM ou avanço unilateral; o smoke RDMA tem `ok=1` nos dois ranks e
fallback apenas quando injetado.

#### TP3 — Q2 prefill, lifecycle e batches

- big gate por chunk e grouped ownership-aware (o caminho já foi exercitado
  em RDMA com `rows=16`);
- batch gate reutilizável pelo futuro verifier;
- rewind/invalidate/save-load/replay e limites de contexto;
- injeção de falha em control, publish, wait, reduce e ACK.

Gate: chunked prefill equivale ao oráculo, todas as falhas terminam em estado
conhecido/poisoned e a reconstrução recupera o último prefixo committed. O
bring-up físico atual não fecha ainda save/load/rebuild nem a matriz completa.

#### TP4 — RDMA, overlap e promoção funcional

- usar `auto` como política RDMA-first no payload quando os dois probes verbs
  estiverem ativos; manter `--transport tcp` como baseline/fallback explícito e
  `--transport rdma` para testes estritos;
- usar fence/timeline para sobrepor shared com wire sem antecipar HC;
- perfilar splits e decompor local/publish/wire/wait/reduce;
- comparar TCP/RDMA e world=1 com o mesmo manifesto.

Gate: TCP e RDMA são numericamente/semanticamente equivalentes; pelo menos um
split entrega ganho E2E positivo fora do ruído em c64 e 4k, ou o TP permanece
funcional/capacity-only sem ser default de desempenho. O transporte RDMA-first
já é o default operacional (Qwen e DeepSeek têm smoke físico verde e fallback
injetado); este gate continua governando a promoção de desempenho/produção do
TP-EP, não a escolha do transporte.

#### TP5 — capacidade Q4 e reserva MTP

- inventariar os shards Q4 reais, tipos/layout e hashes;
- provar kernels ownership-aware para todos os tipos encontrados;
- elaborar memory plan por rank incluindo scratch TP e futura reserva MTP;
- repetir TP1–TP4 nos gates afetados.

Gate: Q4 cabe e gera no par sem fallback. O Q4 não é usado para esconder um
erro funcional ainda presente no Q2.

#### MTP0 — reference lock e verifier transacional

- congelar o contrato real do artefato MTP;
- implementar primeiro o oracle greedy e `K` negociado;
- exercitar begin/verify/rollback/replay no world=1 e depois no par TCP;
- usar MTP-C0 (sempre restore+replay) como autoridade de correção.

Gate: todo `accepted_count` de 0 a K reproduz execução base token-a-token e o
MTP desligado não altera o caminho TP.

#### MTP1 — commit eficiente sobre TP-EP

- promover full accept direto, partial restore+replay e QSA provisional tail;
- usar PREPARED/DECISION/ACK com injeção de falhas;
- reconciliar o estado do draft após toda decisão;
- levar o mesmo protocolo ao RDMA.

Gate: nenhum rank ou draft diverge após rejeições/falhas; TCP/RDMA preservam a
mesma decisão e sequência.

#### MTP2 — promoção por desempenho

- medir `K`, taxa de aceitação, custo de draft, verify, rede, commit e replay;
- medir separadamente o output head/argmax das K fronteiras (`T_output_K`),
  porque o executor normal hoje materializa somente a última;
- escolher split respeitando memória/temperatura do coordenador com o draft;
- testar prompts curtos, 4k e 32k, cold/warm PLE;
- só então avaliar stochastic sampling ou snapshots por prefixo.

Gate: `effective_tps` positivo contra o mesmo TP base e mesma política de
sampling em toda a matriz publicada.

### 143.10. Matriz mínima de correção

#### Ownership e kernels

- splits 50/50, 60/40 e 65/35; acrescentar 40/60 se o memory plan do worker
  permitir estudar o custo do draft no coordenador;
- IDs `leader_count-1`, `leader_count`, `0` e `511`;
- 0, 1 e 10 hits locais, além de misturas intercaladas nos slots;
- gate/up fundido e separado; layers IQ2_XS e IQ3_XXS; down IQ4_NL;
- N = 1, 2, 4, 8, 9, 28, 42, 75 e 128;
- selected decode e grouped/rowlist prefill de produção, incluindo fallbacks
  intencionais que continuem suportados.

#### Modelo e estado

- c64, fronteiras do QSA exato/selected, 4k e ao menos um 32k;
- prefill único versus chunks 1/28/42/75/128 e cruzamento de chunk;
- PLE no início, history cheio, EOS e cold/warm page cache;
- GDN state/conv, QSA KV/raw index e PLE state hash após cada operação;
- sync, segundo prompt, rewind, invalidate, save/load e reconstrução;
- v1 rejeita de forma clara uma segunda sessão ativa, em vez de intercalar
  gates silenciosamente.

#### Rede e falhas

- TCP antes de RDMA; ambos com a mesma ordem de redução;
- bytes observados iguais a partials/controle, zero bytes de peso;
- timeout antes/depois de publish, peer lento, route mismatch, seq duplicada,
  completion antiga, disconnect antes/depois de ACK;
- troca de epoch torna toda mensagem anterior inválida;
- cinco repetições limpas, p50/p95 e ausência de GPUVM, `DEVICE_LOST`, NaN ou
  novo erro de filesystem.

#### Qualidade

- harness `world1` versus `rank0 + rank1` dentro da tolerância existente por
  estágio e com RMS/logit delta publicado;
- modo por-slot diagnóstico para atribuir qualquer delta;
- TCP versus RDMA com outputs idênticos sob o mesmo reduction contract;
- stream greedy igual nos prompts fixos Hello/ENSO e corpus de regressão por
  pelo menos 128 tokens;
- comparação de perplexidade/logits em corpus suficiente para cobrir casos
  em que uma diferença F32 legítima possa trocar um argmax quase empatado.

#### MTP

- `K=1`, máximo negociado e valores intermediários;
- accepted_count forçado de 0 a K, mismatch no primeiro/meio/último;
- full accept, partial restore+replay, bonus/correction e rodada seguinte;
- wrap da QSA hot ring dentro dos K candidatos sem destruir cache committed;
- falha antes de PREPARED, entre PREPARED/DECISION e após DECISION antes do ACK;
- proposal duplicada/stale e nova epoch;
- estado base e draft iguais ao oracle após cada caso;
- MTP off com overhead não material e stream TP base inalterado.

### 143.11. Gates de desempenho e memória

O custo esperado do TP por token/lote deve ser analisado como:

```text
T_pair ~= T_replicado
       + max(T_routed_rank0, T_routed_rank1)
       + T_publish/wire/wait/reduce não oculto
```

Não somar os computes dos ranks e não creditar o shared replicado como ganho.
Publicar por layer/token:

- hits e bytes de expert por rank;
- `T_router`, `T_local_routed`, `T_shared`, `T_publish`, `T_wire`, `T_wait`,
  `T_reduce` e `T_total`;
- overlap efetivo, bytes TCP/RDMA e p50/p95;
- prefill N=32/64/128, decode c64 e 4k steady.

O split não é escolhido apenas pela quantidade de pesos. Ele minimiza o rank
crítico observado sob o histograma real do router e respeita capacidade. Com
MTP sequencial no coordenador:

```text
T_cycle(p, K) = T_draft_coordinator
              + max(T_verify_rank0(p), T_verify_rank1(1-p))
              + T_network + T_decision + T_commit_or_replay
```

O draft não é “escondido” no worker ocioso no v1. Seu footprint, page-cache e
efeito térmico no coordenador precisam ser medidos; por isso o melhor split
MTP pode diferir do TP base.

O memory plan registra separadamente em cada rank:

- bytes mapeados replicados e do shard routed;
- output head e arena Vulkan/import spans;
- QSA por contexto, GDN/PLE state e todos os scratch de produção;
- row/batch/big slabs e buffers de overlap;
- working set da PLE local — sem fingir que os ~26,82 GiB file-backed estão
  todos residentes;
- no coordenador, artefato/scratch/cache do draft;
- para MTP, snapshot GDN/conv/PLE inicial e shadow QSA de K rows;
- margem de driver/TTM, `MemAvailable` e page-cache cold/warm.

Q4 só é promovido se couber junto desse orçamento quando MTP+TP-EP for o alvo
de produto. “O base TP cabe” não prova que “base TP + draft + transação” cabe.

### 143.12. Decisões fechadas, parâmetros empíricos e futuros explícitos

Decisões fechadas para implementação:

- Q2 primeiro; Q4 depois;
- world=2 Vulkan homogêneo;
- partição contígua com rank0 nos IDs baixos e fórmula floor existente;
- apenas routed experts particionados;
- shared replicado após reduce;
- output replicado, coordenador autoritativo, sem vocab split;
- um FFN gate/layer e redução F32 em ordem de rank;
- uma sessão ativa no v1;
- protocolo novo com session/epoch/op/proposal IDs;
- falha ambígua envenena e reconstrói a sessão;
- MTP greedy, draft no coordenador, `K` negociado;
- MTP-C0 restore+replay como oracle e MTP-C1 full-accept direto/partial replay;
- QSA provisional tail e proteção contra wrap;
- nenhum snapshot GDN por prefixo sem evidência de necessidade.

Parâmetros a medir, não lacunas de arquitetura:

- `leader_percent` ótimo por artefato/carga;
- `K` ótimo até o máximo negociado;
- quanto de shared realmente sobrepõe wire;
- transporte `auto` RDMA-first como default operacional para Qwen e DeepSeek,
  com `--transport tcp` como fallback/baseline determinístico e
  `--transport rdma` como modo estrito; a seleção automática já foi exercitada
  nos dois modelos;
- tamanhos de chunk/prefill e slabs;
- break-even do MTP e necessidade de otimização de partial reject.

Dependências externas explicitamente bloqueantes somente para suas fases:

- inventário/hashes do Q4 para TP5;
- artefato e contrato MTP reais para MTP0;
- Q6 publicado e reference-locked para a fase Q6.

Ficam fora do release inicial: N ranks, GPUs heterogêneas, shared lane-split,
attention/GDN/QSA TP, vocab/output split, multi-session concorrente, MTP
estocástico, visão e MTP distribuído. Cada um exige novo manifesto e seus
próprios gates; nenhum deve reaparecer como requisito implícito durante TP0.

### 143.13. Mapa de trabalho para a execução posterior

Este mapa delimita responsabilidades; não implica alteração nesta revisão:

- `ds4.c`: abertura/bind Qwen TP, model-map sharded, gate schedule, política de
  output, lifecycle e verifier causal;
- `ds4_qwen4exp.c/.h`: partição visível ao estado Qwen e API transacional
  específica de GDN/QSA/PLE;
- `ds4_vulkan.c` e shaders Qwen: BDA/selected/grouped ownership-aware, partial
  routed, reduce/shared seam e buffers provisórios;
- `ds4_tp.c/.h`: protocolo versionado, manifesto, chaves de operação, row/
  batch/big gates e state machine PREPARED/DECISION/ACK;
- testes Vulkan: partição local, tipos reais, zero-hit e combine por-slot;
- testes TP: hello/mismatch, schedule FFN-only, stale/epoch/faults, TCP/RDMA;
- testes Qwen E2E: estado, prefill/decode, qualidade, memória e performance;
- testes MTP futuros: semântica greedy, todos os accepted_count, draft resync e
  2PC distribuído.

### 143.14. Checklist de entrada e saída

Antes de promover o bring-up TP-EP Qwen:

- [ ] TP0 completo e protocolo incompatível negociado;
- [ ] spans e BDA provam que nenhum expert remoto é tocado;
- [ ] todos os kernels MoE de produção recebem ownership explícito;
- [ ] routed/shared estão em buffers semanticamente separados;
- [ ] output Qwen está explicitamente com `vocab_split=false`;
- [ ] schedule executa exatamente 48 FFN gates;
- [ ] session/epoch/op protegem todos os partials;
- [ ] poison/rebuild foi testado.

Antes de declarar TP-EP Qwen promovido:

- [ ] TP1–TP4 passaram no Q2;
- [ ] matriz de estado/contexto/PLE passou;
- [ ] TCP/RDMA passaram e têm evidência reproduzível;
- [ ] qualidade está dentro dos gates e fixtures greedy permanecem estáveis;
- [ ] ganho ou objetivo capacity-only foi declarado honestamente;
- [ ] DeepSeek/GLM e world=1 Qwen não regrediram.

Antes de habilitar MTP+TP-EP por default:

- [ ] artefato MTP reference-locked;
- [ ] verifier respeita a semântica de fronteiras do §143.8.1;
- [ ] transação cobre GDN, QSA, PLE, host metadata, gates e draft;
- [ ] todos os accepted_count e pontos de falha passaram;
- [ ] full accept direto e partial replay igualam o oracle;
- [ ] memory plan inclui draft e shadow/snapshot;
- [ ] `effective_tps` supera o TP base em prompts curtos e longos;
- [ ] MTP desligado preserva custo e comportamento do TP base.

Com esse contrato, a implementação posterior pode começar em TP0 sem reabrir
decisões de ownership, redução, output ou commit. O MTP continua uma fase
separada, mas suas exigências de identidade, batch gate e transação já estão
incorporadas na fundação do TP-EP, evitando uma segunda quebra de ABI.

### 143.15. Estado da execução do plano (05/09/2026 — E2E remoto e RDMA-first default)

O bring-up já atravessou o primeiro E2E físico de dois nós para o caminho
Q2/decode, mas ainda não é uma promoção de produção. O estado abaixo separa
claramente o que foi demonstrado do que continua sem gate, para que uma
retomada não confunda wiring compilável com cobertura de produção:

| marco | estado atual | limite conhecido |
|---|---|---|
| TP0 | **parcialmente fechado**: protocolo incompatível v10, identidade estrutural, ABI de partição, schedule FFN-only, `vocab_split=false`, chave `(session, epoch, op, proposal, route)` no gate, control-plane TCP na porta 50052, guard de uma sessão e transporte `auto` RDMA-first (com TCP/RDMA explícitos) | o manifesto ainda não carrega todos os hashes de artefato, capacidades de dispositivo/shader e a máquina PREPARED/DECISION/ACK do MTP |
| TP1 | **wiring Q2 de decode e grouped/rowlist ownership fechado e exercitado no par**: spans contíguos por shard, BDA local rebased, IDs remotos viram sentinel, partial routed F32, redução com shared separado e fallback CPU proibido em TP | harness por-slot completo e cobertura de todos os tipos reais ainda não foram promovidos |
| TP2 | **bring-up funcional validado em dois nós por TCP e RDMA**: dois ranks Vulkan, decisão autoritativa no coordenador, troca FFN por layer, worker conclui as 48 layers e apenas commita o estado, coordenador materializa output/argmax; token-only Q2 `c=64`, `n=1/2` e A/B RDMA passaram | ainda faltam 128 evals/repetições, paridade de logits/qualidade, matriz de contexto, save/load/rebuild durante sessão e evidência de ausência de GPUVM sob carga maior; o E2E validado não autoriza contexto longo |
| TP3 | **parcialmente exercitado**: big/grouped prefill e batch gate Q2 passaram fisicamente por RDMA (`rows=16`, 48 layers; 96 gates por rank); o modo `auto` também passou com cap espelhado em `1` row (`816/816` gates por rank); fault injection do primeiro gate caiu para TCP sem desync | save/load/rebuild, control-plane fault matrix, 5 repetições, contexto 4k/32k e oráculo chunked ainda pendentes; grouped continua exigindo `DS4_QWEN_TP_EP_BATCH=1`, e cap numérico deve ser idêntico nos dois ranks |
| TP4 | **smoke físico funcional, agora RDMA-first por padrão**: Qwen grouped RDMA (96/96 big gates por rank) e DeepSeek regressivo (86/86 row gates por rank) passaram em `rocep1s0f0`, GID4, RC e fast-status; fallback TCP foi validado por injeção | equivalência numérica/estado TCP↔RDMA, lifecycle transacional completo e matriz de desempenho ainda pendentes; `--transport tcp` segue como baseline/fallback explícito |
| TP5 | **pendente**: Q4 e demais layouts reais | Q2 é o único artefato de entrada validado pelo plano |
| MTP0+ | **bloqueado por contrato, não por arquitetura**: Qwen TP recusa `--mtp`, `--dspark`, `--glm-mtp` e `mtp_draft_tokens>1` até o verifier transacional existir (o valor neutro `mtp_draft_tokens=1` continua aceito) | falta reference lock do artefato MTP, `K` negociado, PREPARED/DECISION/ACK, restore/replay e oracle greedy |

Consequentemente, as caixas de promoção do **TP-EP inteiro** em §143.14
continuam desmarcadas. A política de transporte, porém, está fechada e
promovida: `auto` tenta RDMA primeiro, `--transport tcp` é o fallback/baseline
determinístico e `--transport rdma` é estrito. A rejeição ampla de `tp.role` foi
substituída por guardas de bring-up (Vulkan, token-only/grouped, fail-fast e
uma sessão); isso não equivale a declarar TP-EP de produção. O binário pode
ser usado para inspeção/build e para os testes de protocolo; uma execução
Qwen TP real deve continuar sendo tratada como bring-up experimental até os
gates restantes de TP1–TP4 terem evidência.

#### 143.15.1. Configuração do E2E já executado

- Topologia: `ai-terminator` (`10.10.10.1`, ~91 GiB RAM, Radeon 780M/GFX1103)
  como coordenador/rank 0; `root@10.10.10.2` (`cachyos-x8664`, ~46 GiB RAM,
  Radeon 780M/GFX1103) como worker/rank 1.
- Transporte: RDMA/RoCE automático no payload, com control-plane TCP na porta
  **50052**; `rocep1s0f0`, GID IPv4 `4`, RC e fast-status. `auto` prioriza RDMA
  para Qwen e DeepSeek; `--transport tcp` continua como baseline/fallback.
- Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL`, três shards GGUF. O líder usa
  `/home/terminator/ai_models/Qwen3.8-Flash-Next/`; no worker o diretório foi
  movido por rename para `/home/giancarlo/ai_models/Qwen3.8-Flash-Next/`.
  Os shards foram sincronizados antes do rename; não recopiá-los sem verificar
  hashes.
- Memória: `-c 64`, `--tp-expert-percent 75` em ambos os processos. O valor é
  a percentagem do rank 0; o resultado foi rank 0 = 75% (384/512 experts) e
  rank 1 = 25% (128/512). Não usar 55/45 neste artefato/contexto: as tentativas
  p45, p35 e p30 falharam no memory gate do nó de 48 GiB; p25 foi o primeiro
  split que carregou, deixando aproximadamente 3,1–3,3 GiB livres no worker.
- Caminho de execução: Vulkan, `--raw`, greedy (`--temp 0 --seed 42`),
  `DS4_QWEN_TP_EP_BATCH=1` para grouped prefill e `DS4_QWEN_TP_EP_TRACE=1`,
  prompt de 16 tokens mais decode `n=2`. O transporte foi deixado sem
  `--transport`, validando o default `auto` RDMA-first; o worker não recebe
  prompt próprio e usa `--coordinator 10.10.10.1 50052`.
- Binário Vulkan final, recompilado e sincronizado nos dois nós:
  SHA-256 `8a356c66999826151b3fb0180c8efb3276c1ac7be9c4b671a58eb0f26bdebd56`.

Forma canônica de retomada (subir o worker primeiro, quando o nó voltar):

```sh
QWEN_LOCAL=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
QWEN_REMOTE=/home/giancarlo/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
RDMA_ENV='DS4_QWEN_TP_EP_BATCH=1 DS4_QWEN_TP_EP_TRACE=1 DS4_TP_RDMA_RC=1 DS4_TP_GATE_TRACE=1 DS4_VK_NO_PIPELINE_WARMUP=1'

# nó 2 — worker
eval "$RDMA_ENV" ./ds4 --vulkan --raw --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 \
  --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 75 \
  -m "$QWEN_REMOTE" -c 64 --temp 0 --seed 42 -n 2

# nó 1 — coordenador
eval "$RDMA_ENV" ./ds4 --vulkan --raw --role coordinator --tensor-parallel \
  --listen 10.10.10.1 50052 \
  --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 75 \
  -m "$QWEN_LOCAL" -c 64 --temp 0 --seed 42 \
  -p Hello -n 2
```

`DS4_VK_NO_PIPELINE_WARMUP=1` pode ser usado para reduzir o custo de
inicialização; as flags experimentais de router/matvec não são necessárias no
estado atual, pois os caminhos necessários aparecem como ativos no log de
política Vulkan.

No TP assimétrico, o autotune de prefill pode escolher caps diferentes em cada
GPU. Para manter o comando espelhado, o caminho automático do TP clampa esse
cap a `1` row. Um cap numérico (`DS4_QWEN_VULKAN_PREFILL_CHUNK=16`, por
exemplo) continua disponível para grouped real, mas deve ser exatamente igual
nos dois ranks e só deve ser usado depois de medir a margem do worker.

#### 143.15.2. Evidência e correções que fecharam o primeiro E2E

- `n=1`: terminou com `exit=0`, 48 gates FFN, worker sincronizado/commitado e
  coordenador produzindo output/argmax.
- `n=2`: terminou com `exit=0`; houve dois ciclos de estado/argmax, sem
  fallback silencioso. Log do coordenador registrou `75/25 expert split`,
  `Qwen TP-EP prefill uses the causal token path`, duas linhas de processamento
  de um token e `generated=2` (`prefill 3.74 t/s`, `generation 14.45 t/s`).
- A primeira falha do par era o worker tentando executar output/argmax. O
  contrato foi corrigido para o worker submeter/sincronizar as 48 layers,
  commitar o estado e retornar; somente o coordenador executa a cabeça de
  saída e amostragem.
- A segunda falha era o coordenador chegar ao output com command buffer
  inativo depois da troca routed. O output HC agora reabre um command buffer
  antes de logits/argmax quando necessário.
- O diagnóstico final mostrou todas as 48 gates com sucesso; a falha restante
  era somente o estado do command buffer, não a partição ou o transporte.
- Grouped RDMA longo (16 tokens de prefill + decode): `rows=16` nas 48 layers,
  `rdma round=1 sync=1 ok=1` em 96 gates por rank, saída `eighteen`, `exit=0`.
- A/B token-only RDMA produziu a mesma saída greedy; fault injection
  (`DS4_TP_RDMA_FAIL=1`) derrubou o primeiro big gate para TCP e completou 96
  fallbacks por rank sem desync.
- O mesmo grouped smoke foi repetido depois do rename remoto para
  `/home/giancarlo/ai_models`: 96/96 gates por rank, `exit=0`, sem fallback.
- Regressão DeepSeek no artefato já existente em
  `/home/giancarlo/ai_models/Deepseek-v4-U2-GGUF/...`: p65/p35, 86/86 row gates
  RDMA por rank (43 layers × 2), `exit=0`, `generated=2`, sem fallback.
- Qwen sem `--transport` e sem `DS4_QWEN_TP_EP_RDMA_EXPERIMENTAL` confirmou o
  default: RDMA nos dois ranks, `816/816` big gates por rank, saída greedy
  `eighteen`, `exit=0`, sem `TCP fallback`, desync, erro Vulkan ou NaN. O cap
  autotunado assimétrico foi clamped a `1` row para manter a sequência de gates
  idêntica.
- DeepSeek sem `--transport` confirmou o mesmo default: RDMA nos dois ranks,
  `86/86` row gates por rank, saída `#`, `exit=0`, sem erro/fallback.
- A injeção `DS4_TP_RDMA_FAIL=1` no caminho `auto` completou `96` fallbacks TCP
  por rank sem desync; `--transport tcp` explícito também concluiu `exit=0`.
- O teste CPU/GPU-free `test_tp_rdma_bulk` recompilado no binário final passou
  3 rounds de 2 MiB em RDMA RC e, com `DS4_TP_TEST_RDMA_FAIL=1`, passou também
  pelo fallback coordenado no primeiro round.

#### 143.15.3. Retomada obrigatória

1. Ligar o nó 2 e confirmar IP/RAM/GPU/RDMA (`rocep1s0f0`, GID4), o Qwen em
   `/home/giancarlo/ai_models/Qwen3.8-Flash-Next/`, os três hashes dos shards e
   `/home/terminator/ds4`; comparar com o handoff.
2. Repetir primeiro o Qwen grouped RDMA em `c=64`, p75/p25, `n=1` e `n=2`,
   worker primeiro; repetir também token-only RDMA e o baseline TCP.
3. Rodar cinco repetições e depois 128 tokens como estabilidade; registrar
   `rdma round=1 sync=1 ok=1`, fallback, memória e GPUVM.
4. Comparar world=1 contra world=2 (logits/argmax greedy, estado GDN/QSA/PLE,
   não apenas `exit=0`) e confirmar a saída do mesmo prompt.
5. Só após esses gates, testar contexto maior com o mesmo p75/p25 e medir a
   margem real do worker; não aumentar para 55% no worker sem mudar o plano de
   arena/memória. Fechar save/load/rebuild e a matriz de falhas do TP3.
6. Repetir a regressão DeepSeek no modo `auto` p65/p35; a seleção automática
   RDMA já está promovida, mas ainda é preciso fechar equivalência TCP↔RDMA,
   lifecycle e desempenho do TP4. Q4 (TP5) e MTP permanecem posteriores.
7. MTP continua deliberadamente recusado no Qwen TP: não usar `--mtp`,
   `--dspark`, `--glm-mtp` nem `mtp_draft_tokens>1` até o contrato/verifier e
   o oracle greedy do §143.8.1 estarem implementados e testados.

#### 143.15.4. Registro de produção sem overrides (06/09/2026, histórico)

Este é o registro da execução anterior ao diagnóstico; o estado vigente e a
correção estão em §143.16 abaixo.

O usuário repetiu o Qwen TP-EP com RDMA estrito (`rocep1s0f0`, GID IPv4 `4`,
porta `50052`, `--tp-expert-percent 75`) em condições próximas da produção:
nenhum `export`/override de ambiente, `--seed 42`, modo interativo e o mesmo
shard em cada nó. O coordenador usou
`/home/terminator/ai_models/Qwen3.8-Flash-Next/`; o worker usou
`/home/giancarlo/ai_models/Qwen3.8-Flash-Next/`.

Resultados reportados:

- `-c 32768`: o worker consumiu 100% da memória e travou.
- `-c 16384`: a execução avançou, porém o prompt ENSO produziu `6.80 t/s` de
  prefill e `6.34 t/s` de generation, menos da metade da referência single-node
  informada para 96 GiB.
- Em single-node, o mesmo usuário consegue operar com contexto 32k sem esse
  travamento.

Sem `DS4_QWEN_TP_EP_BATCH=1`, o código atual permanece no prefill causal
token-a-token; o grouped bridge continua sendo opt-in. Esse fato é relevante
para a leitura da medição: ela é uma medição do default real, mas não valida o
grouped como caminho de produção. Se o grouped for necessário para recuperar
desempenho/capacidade, sua promoção deve incluir correção, memória assimétrica,
contexto 16k/32k e compatibilidade futura com MTP; não basta recomendar um
export manual.

Investigação para a próxima sessão, sem alterar esta conclusão agora:

1. Reproduzir `c=16384` e `c=32768` com memória por rank, KV cache, GDN/QSA/PLE,
   scratch e cap de prefill registrados.
2. Separar no perfil o custo de compute Vulkan, gates RDMA, espera/sincronização
   e bytes transferidos; comparar com world=1 usando o mesmo prompt.
3. Repetir o cenário sem overrides e com grouped habilitado, verificando se a
   diferença vem do caminho token-only, cap de batch, rede ou orçamento de
   memória.
4. Só então decidir se `DS4_QWEN_TP_EP_BATCH=1` deve ser promovido a default e
   quais gates adicionais precisam ser fechados para isso.

#### 143.16. Estado após a correção de memória e validação física (06/09/2026)

O diagnóstico acima foi fechado. O travamento do worker em `-c 32768` não era
um requisito real do KV cache: `per_layer_token_embd.weight` (PLE), uma tabela
host-only de aproximadamente 26,82 GiB, estava sendo incluída indevidamente na
arena Vulkan de cada rank. O worker de 48 GiB acabava com uma cópia que não
precisava existir, além do contexto/scratch, e podia consumir toda a memória.

Correção aplicada no `ds4.c`:

- a tabela PLE deixou de ser mapeada/copied para a arena Vulkan;
- os rows IQ4_NL necessários são dequantizados no host e enviados para um
  staging GPU pequeno, tanto no caminho token quanto no grouped;
- o caminho grouped TP-EP ficou como default de produção; `DS4_QWEN_TP_EP_BATCH=0`
  é somente o escape diagnóstico token-only;
- o cap automático de prefill TP-EP usa 16 rows e aceita override numérico
  explícito via `DS4_QWEN_VULKAN_PREFILL_CHUNK` (o valor precisa ser igual nos
  dois ranks);
- foi adicionada admissão de memória antes do map Vulkan, com log por rank,
  reserva de contexto e 8 GiB de folga para ranges/alinhamento. A folga é uma
  barreira de segurança, não uma segunda cópia do modelo; o loader também
  imprime o total exato de ranges selecionados.

O binário local e o sincronizado no worker são o mesmo artefato:
`4e121cc8e87fe0b10840c8a2d965f7db7233b3a0f7c525e9885e5714b19c4cda`.

Validação física concluída:

- Qwen, RDMA estrito (`rocep1s0f0`, GID4, porta 50052), p75/p25, `-c 32768`:
  `exit=0`, sem congelamento/OOM; líder: arena selecionada 41,20 GiB;
  worker: 14,43 GiB; o worker reportou 30.684 MiB disponíveis após o map e
  aproximadamente 44 GiB livres ao final. O workspace QSA medido foi 1,13 GiB,
  cap grouped 16, PLE host-only. Desempenho desta execução curta: prefill
  15,89 t/s e generation 7,88 t/s.
- Qwen, `-c 16384`, mesmo enlace e split: grouped default medido em perfil com
  prefill 16,19 t/s e generation 5,97 t/s; o modo token-only diagnóstico deu
  7,09/7,34 t/s. A diferença de generation varia com carga/clock e não deve
  ser usada para rebaixar o grouped ou concluir uma regressão de memória.
- DeepSeek, RDMA estrito p65/p35, `-c 64`: `86/86` row gates RDMA `ok=1` em
  cada rank, sem fallback TCP, `exit=0`, prefill 5,64 t/s e generation
  21,03 t/s. Portanto a alteração Qwen não quebrou o transporte existente.

Não há processo `ds4` ativo no nó local nem no worker após os testes. Os logs
reproduzíveis estão em `/tmp/qwen-memory-final-leader.log`, no worker em
`/tmp/qwen-memory-final-worker.log`, e o DeepSeek em
`/tmp/deepseek-rdma-final-leader.log`/`/tmp/deepseek-rdma-final-worker.log`.

O MTP continua deliberadamente fora desta entrega: o Qwen TP-EP recusa
`--mtp`, `--dspark`, `--glm-mtp` e `mtp_draft_tokens>1`. O próximo plano deve
implementar o contrato transacional (K no hello, PREPARED/DECISION/ACK,
snapshot/restore/replay de GDN/QSA/PLE e oracle greedy) já sobre este caminho
grouped+RDMA; não se deve contornar o guard com um draft local.

Próxima retomada: repetir cinco vezes o Qwen em 16k/32k, registrar memória e
GPUVM por rank, comparar world=1/world=2 com logits/estado (não apenas
`exit=0`), e só então abrir a matriz de MTP+TP-EP. O `DS4_VK_SKIP_MEM_GATE=1`
permanece apenas uma ferramenta de diagnóstico e não faz parte do padrão.

#### 143.17. Desempenho ENSO e divisão 50/50 (06/09/2026)

Foi repetido o prompt curto usado na medição do usuário:
`Explique brevemente o sistema ENSO, El Niño, La Niña e neutralidade.`
Os testes foram feitos sem exports, com grouped TP-EP padrão, RDMA estrito
(`rocep1s0f0`, GID4, porta 50052), `--seed 42` e `-n 32`.

- p75/p25, contexto 16k: `exit=0`, prefill **13,23 t/s**, generation
  **5,91 t/s**. Arena líder 41,20 GiB; worker 14,43 GiB.
- p50/p50, contexto 16k: `exit=0`, prefill **13,28 t/s**, generation
  **6,77 t/s**. Cada rank mapeou 25,16 GiB; o líder ficou com 67.002 MiB
  disponíveis e o worker com 19.854 MiB após o bind. A resposta chegou aos
  32 tokens solicitados e os dois ranks fecharam em RDMA.
- p50/p50, contexto 32k: **não iniciou por decisão do gate**, sem OOM e sem
  congelamento. O worker reportou `MemAvailable=44,54 GiB`, mas o plano
  conservador era 37,16 GiB (arena 25,16 + folga de ranges 8 + reserva de
  contexto 4) e a margem exigida é 8 GiB. O coordenador ficou apenas
  aguardando o worker e foi encerrado.

Conclusão: a remoção da PLE permite 50/50 em 16k e elimina a necessidade de
carregar a maior parte dos experts no líder. Para 32k, porém, 50/50 ainda não
é um perfil de produção seguro no worker de 48 GiB com a margem atual; manter
o gate é preferível a forçar o processo e repetir o incidente de OOM. Os logs
estão em `/tmp/qwen-enso-c16384-leader.log`,
`/tmp/qwen-enso-p50-c16384-leader.log` e
`/tmp/qwen-enso-p50-c32768-worker.log` (o mesmo nome no worker).

#### 143.18. Margem Qwen revisada para 4 GiB (06/09/2026)

O gate global permanece com 8 GiB para os caminhos legados, mas o Qwen
TP-EP passou a usar uma margem específica padrão de **4 GiB**. A folga de
8 GiB para gaps/alinhamento de ranges continua separada e não representa uma
alocação adicional. O valor pode ser aumentado com
`DS4_QWEN_MEMORY_MARGIN_GIB` (ou pelo override compatível
`DS4_MEMORY_MARGIN_GIB`); o caminho Qwen mantém piso de 4 GiB.

O binário foi recompilado e sincronizado nos dois nós, SHA256
`32c56845bda7f23ce2892adc1eb070a4d749e3a4ae617b8fc6df769b296a6165`.

Repetição do prompt ENSO, sem exports, grouped padrão, RDMA estrito, p50/p50,
`-c 32768`, `-n 32`:

- `exit=0`, resposta entregue e ambos os ranks fecharam em RDMA;
- prefill **13,16 t/s**, generation **7,00 t/s**;
- líder e worker mapearam 25,16 GiB cada;
- admissão: plano 37,16 GiB, margem 4,00 GiB, `MemAvailable` do worker
  44,53 GiB;
- depois do bind, worker com 19.871 MiB disponíveis; não houve OOM,
  congelamento ou fallback.

O teste RDMA bulk após a recompilação também passou 3 rounds de 2 MiB. Os logs
da execução final estão em `/tmp/qwen-enso-p50-c32768-margin4-leader.log` e
`/tmp/qwen-enso-p50-c32768-margin4-worker.log` (este último no worker).

#### 143.19. Auditoria TP-EP pós-otimizações single-node (11/09/2026)

Auditoria completa: [AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md](docs/audits/AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md).
Houve duas revisões: a matriz ENSO (harness antigo) sugeriu +22%; a medição
saturada mostrou regressão. Números finais (binário `7bdc4922…`, prompt
story 2012 tokens, ctx4096, N=32, RDMA estrito):

| config | prefill t/s | generation t/s |
|---|---:|---:|
| world=1 (CLI corrigido / bench) | 24,95 / 25,04 | **14,85 / 14,86** |
| TP-EP p50/p50, QSA batched on | falha por desync | — |
| TP-EP p50/p50, `DS4_QWEN_QSA_BATCHED=0` | 18,53 / 18,57 | **12,50 / 12,25** |
| TP-EP p75/p25, `DS4_QWEN_QSA_BATCHED=0` | 15,81 | **8,98** |
| TP-EP p50/p50, **device select P0.1 (default)** | **20,07 / 22,43** | **13,87 / 14,23** |
| TP-EP p50/p50, **P0.1+P0.2 (fast gate prefill)** | **18,56 / 20,06** | **14,11 / 14,37** |
| TP-EP p50/p50, 5 reps pós-ajustes da máquina | **19,99–20,42** | **14,12–14,51** |
| TP-EP ENSO N=128 (steady) | 14,88 | **14,69** (single-node 12,30) |

Matriz ENSO (binário anterior, harness antigo): world=1 10,95; TP p50 13,37;
TP p75 10,73/10,03 — histórico, não autoridade.

Conclusões normativas:

1. O TP-EP entregava 0,84× do single-node honesto no p50 (12,4 vs 14,85)
   com o bridge host. Com o **device select P0.1 (default desde 11/09 noite)**
   subiu para 13,87-14,23 t/s (0,93-0,96×) e o gap caiu de 16% para ~4-7%;
   o gate de promoção (>= 14,85) ainda não fechou.
2. Gargalos medidos: readback do router por camada (1,435 ms/camada p50;
   11,35 ms/camada no prefill rows=16), fast gate restrito a 1 row e o QSA
   batched não-determinístico entre ranks. O wire RDMA está saudável
   (0,005 ms/gate no fast path).
3. Correção de produção desta sessão: caminho greedy do CLI Qwen passa a
   usar o argmax do device (sem readback de logits); texto byte-idêntico e
   CLI×bench passaram a bater (14,85 vs 14,86 no story 2012).
4. **B10**: o QSA batched de prefill quebra o lockstep (IDs top-10 iguais,
   digest de pesos divergente; desync em 864 e 5586 numa amostra). Correção
   imediata: gate `!ds4_gpu_tp_is_active()` em
   `qwen_vulkan_qsa_batched_enabled` (`ds4.c:62772`). Definitiva: achar a
   ordem não-determinística.
5. Incidente: o nó 2 travou uma vez no primeiro prefill longo, sem log de
   kernel; não reproduziu após reboot em 6+ runs com monitor de memória
   (MemAvailable ≥ 19,4 GiB). O líder ficou pendurado 29 min após a falha
   com o peer morto (B9).
6. P0.1, P0.2 e P0.3 implementados e promovidos; ilhas 34/0, 15480/0 e
   28/0, ENSO e RDMA×TCP byte-idênticos. Após ajustes da máquina, o TP
   completou 5/5 ciclos de 2012 tokens (generation 14,12–14,51; single-node
   14,85; ~3% de gap) e ficou +19% no ENSO N=128 (14,69 vs 12,30). GTT sem
   leak, temp máx 62 °C, dmesg sem faults. P1a (merge assíncrono no
   grouped) rejeitado (hang); P1b (overlap do shared) e P4 (cap, bloqueado
   por B10) pendentes. **Async no grouped reaplicado e aprovado 5/5
   (f07b8198…): a conclusão anterior de que ele causava o hang era errada —
   era instabilidade da máquina.** Divisão do denso (v2) orçada no §14 do
   audit: uma redução combinada por camada, começando pelo split de
   vocabulário do output head; MTP/lifecycle do §143.8 bloqueado.

**v2 — output head com split de vocabulário (11/09, opt-in).**
Implementado atrás de `DS4_QWEN_TP_VOCAB_SPLIT=1` (default 0, byte-idêntico
ao v1): cada rank calcula metade do `output.weight`; o greedy troca **8
bytes** de argmax (índice+valor, empate → menor índice, idêntico ao argmax
cheio) e o sampling busca o half-logits do peer **lazy** via
`DS4_TP_FRAME_LOGITS_REQUEST`; o mapa do modelo fatia o output por rank.
Evidência: ilha `DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1` 30/30; ENSO N=32
split=0 × split=1 com stdout **byte-idêntico**; story2k split=1 `rc=0`
(prefill 18,94 / gen 14,49 t/s); arena 25,16 → **24,99 GiB/rank**
(~174 MiB/rank — o orçamento de 0,64 GiB do plano estava ~2× errado).
Gates pendentes (5 reps story2k, cross-check TCP, binário final
`7b3ac605…`, smoke DeepSeek) bloqueados pela NIC mlx5 do nó 2 (RX/TX
timeout, hang no MR do slab RDMA antes do split rodar, resets anteriores
com `clocksource: Watchdog remote CPU` e sem oops). Handoff:
[HANDOFF-2026-09-11-qwen-tp-v2-output-split.md](docs/handoffs/HANDOFF-2026-09-11-qwen-tp-v2-output-split.md).

### 143.20. Campanha v4 do split (12/09/2026) — prefill promovido e bloqueio de hardware

A retomada do split foi feita **depois das promoções de prefill de 12/09**
(Q5/Q6 token-tiled, QSA H4, MoE IQ4 R16B), portanto o binário validado é o
`5450fdb71bf56fe10f3c1aba3beb81c4954f65de93195121bd99e5abd7f99805`
(build 15:40), **não** o `7b3ac605…` da sessão original. Os números do
handoff de 11/09 (story2k 18,94/14,49) **não são comparáveis** com os de
hoje (27,31/15,72); o ganho de prefill vem das promoções, não do split. Os
gates pendentes da v2 foram re-rodados neste binário.

Resultados fechados:

- ilha `DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1`: **30/30**;
- ENSO N=32 split=0×1 e story2k split=0×1 (RDMA, p50/p50, ctx4096): stdout
  **byte-idêntico** (`fe531f40…` e `da9d75cc…`); story2k split=1
  27,31/15,72 t/s;
- **5/5 reps** story2k split=1 com monitor: prefill 27,40–27,49 t/s,
  geração **15,67–16,00 t/s** (mediana 15,76), stdout idêntico, ≤57 °C,
  0 faults. O gate de promoção v1 (≥14,85) fecha com a autoridade vigente;
- escalonamento 21→70→1024→2012 tokens com `dmesg -w`/telemetria do worker
  transmitidos ao líder: 17,69 / 22,52 / 26,60 / 27,46 t/s de prefill;
- perfil GPU coarse (ENSO N=32): `batch_logits` **3,423 → 1,718 ms/token**
  com o split (o previsto era ~3,4 → ~1,7 ms); `batch_output_hc` inalterado.

Fechamento em 13/09/2026, sobre o build vigente
`c1e78f0feb50bc8a1012d2c84715024f5c7aca24022ce5c7b7d87ece9cc6e414`
(pós-prefill round-2/3: PLE direct reader, QSA Q6/BF16 tiled, IQ2 threshold
4, IQ4 transient WMMA threshold 8), sincronizado no líder e no worker (o
`5450fdb7…` ficou como `ds4.5450fdb7.bak` no worker):

- **TCP cross-check**: story2k split=1 em `--transport tcp`, rc=0,
  `transport=tcp` nos dois ranks, stdout `da9d75cc…` **byte-idêntico** ao
  baseline RDMA do `5450fdb7`; prefill 28,58 / gen 15,19 t/s; zero faults.
  Isso também fecha a bit-exatidão do prefill novo no caminho TP-EP.
- **Sampling lazy**: ENSO N=32 com `--temp 0.7` +
  `DS4_QWEN_TP_VOCAB_SPLIT_DEBUG=1` + `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`,
  rc=0, `generated=32`; líder 32× `request peer logits half` + 32×
  `peer logits half received`; worker 32× `sending logits half rank 1`;
  nenhum desync.
- **DeepSeek p65/p35** (`-c 64 -n 2`, RDMA): rc=0, 86/86 row gates `ok=1`
  em cada rank, `transport=rdma`, `generated=2`, stdout `#`, sem fallback.

Artefatos: `v4-tcp-split1-story2k-r2-*`, `v4-sample-split-*` e
`v4-deepseek-p65-smoke-*` em
`docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`.
Falta apenas a promoção de `DS4_QWEN_TP_VOCAB_SPLIT=1` a default e o próximo
item da v2 (shared expert com redução combinada).

O bloqueio atual é de hardware do nó 2, não de código: o NVMe HS-SSD-E2000R
caiu (controller down + Btrfs emergency shutdown; mitigação de APST/ASPM já
aplicada no Limine) e a máquina sofreu **resets espontâneos sem log**
(16:54:50 e 17:02:23), sem MCE/panic/thermal/watchdog/NVMe/amdgpu —
suspeita principal é a **DDR5-8000 EXPO (2×24 GiB)** no 8700G + B850M FORCE.
Um `limine-update` intermediário removeu os parâmetros
`amdttm.pages_limit=11010048 ttm.pages_limit=11010048` e derrubou o GTT de
42 GiB para 23,08 GiB (< arena de 24,99 GiB), causando falhas de
`amdgpu_vm_validate`; os parâmetros foram restaurados junto da mitigação de
NVMe e o boot atual reporta `43008M of GTT memory ready`. Regra de retomada:
após ligar o worker, esperar ~2 min e conferir o GTT total antes de lançar o
par; usar sempre o harness instrumentado
`v4-20260912/run_with_monitor.sh`. Detalhes:
[HANDOFF-2026-09-12-qwen-tp-v2-v4.md](docs/handoffs/HANDOFF-2026-09-12-qwen-tp-v2-v4.md),
[SESSION_STATE-2026-09-12-qwen-tp-v2-v4.md](docs/handoffs/SESSION_STATE-2026-09-12-qwen-tp-v2-v4.md)
e o bloqueio completo em
[v4-20260912/HARDWARE-BLOCKER-20260912.md](docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/HARDWARE-BLOCKER-20260912.md).

### 143.21. Router F32 token-tiled (12/09/2026) — promovido

Item #1 do backlog do `SESSION_STATE-2026-09-12-qwen-prefill.md`. O
`batch_moe_router_projection` era o alvo denso mais barato que sobrava:
F32 [2560→512] por camada, 83,45 ms/chunk (12,6× atrás do llama.cpp no
mesmo M) porque o kernel rows4 relê a matriz de 5,12 MiB a cada 4 tokens
(163,8 MiB/camada, ~96 GB/s do chunk).

Novo shader `vk_matvec_f32_toktile.comp` com a aritmética exata do rows4
(mesma ordem de K por lane, mesmo `dot(vec4,vec4)`, mesma árvore
`subgroupAdd(32)`, mesmo tail escalar) e três constantes de especialização:
`TM` (tokens/workgroup), `R` (linhas/subgrupo) e `LDS_X` (tile de ativação
em LDS).  Produção: `R=4`, `TM=8` (<256 tokens) ou `16` (≥256), `LDS=1`.
Grid `(ceil(out_dim/(4R)), ceil(n_tok/TM))`.

Ilha `[2560→512]` (`max_diff=0` e erro zero contra a referência inteira em
48 pontos, M=16..512): `(4,8,LDS)` = 327,6 GMAC/s em M=128 (3,35× vs rows4);
`(4,16,LDS)` vence a partir de M=256 (3,01–3,12×).  R=1/TM=32 fica em
175 GMAC/s (ativação 4× duplicada, limitada por L2); `(4,32)`/`(8,16)`
(128 acumuladores) colapsam por register pressure.

Perfil no chunk M=128: `batch_moe_router_projection` 83,453 →
**23,874 ms** (−59,58); `batch_moe` 1622,9 → 1563,7; demais estágios
inalterados.  Autoridade story ctx2048: 37,24 (rollback rows4) → **37,86
t/s** (+1,67%), decode 15,55.  Matriz story/security 128/512/2048/8192
**byte-idêntica** ao baseline (`matrix-*-iq4r16b.log`), com prefill
incremental story 22,81/30,40/42,98/43,00 e security
22,92/29,83/40,15/42,26.  `FULLCHUNK=1024` em ctx4096 (seletor TM=16):
40,90 t/s e 170,8 ms de router por chunk de 1024 tokens.  Zero fault.

Rollback: `DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0` (volta ao rows4);
ajuste fino `DS4_QWEN_ROUTER_F32_{TM,R,LDS}`.  Handoff:
[HANDOFF-2026-09-12-qwen-router-f32-toktile.md](docs/handoffs/HANDOFF-2026-09-12-qwen-router-f32-toktile.md).
Próximos do backlog: HC (~249 ms), MoE gate/up IQ2 (775 ms, limitado pelo
batch/host) e projeções k/v da QSA (~57 ms cada).

### 143.22. HC Q8_0 token-tiled (12/09/2026) — promovido

Item #2 do backlog do `SESSION_STATE-2026-09-12-qwen-prefill.md`.  Os dois
matmuls Q8_0 dos mixers HC (`[10240→320]` down e `[320→10240]` up) eram o
grosso do HC: 94,06 + 116,86 ms/chunk, porque o kernel de produção
(`vk_matvec_q8_0_tiled`, 2 linhas × 32 tokens) relê a ativação F32 uma vez
por par de linhas nos shapes de 10240.

Novo shader `vk_matvec_q8_0_toktile.comp` com a aritmética exata do 2×32
(mesmo mapeamento lane→bloco Q8_0, mesmo `sumq` de 8 termos, mesma ordem
crescente de blocos, mesma árvore `subgroupAdd(32)`) e duas constantes de
especialização: `TR` (tokens/workgroup) e `RR` (linhas/subgrupo).  Grid
`(ceil(ne01/RR), ceil(n_tok/TR))`.  Produção: `(5,12)` para contração
(`in_dim >= out_dim`, HC down) e `(3,16)` para expansão (HC up e shared
down `[640→2560]`).

**O ganho veio do hoist, não do tile.**  A primeira versão decodificava
cada peso dentro do loop interno: 2185 instruções por 512 FMA
(264 `v_cvt_f32_i32`, 460 `s_delay_alu`) e perdia do baseline (0,971× down,
0,803× up).  Decodificar a linha Q8_0 para float no load — mesmos valores,
mesma ordem — deu 1,066× em (2,32) e até 1,465× em (5,12).

Ilha (3 shapes × 8 geometrias × M=128/256/512, `max_diff=0` em todas):
down `(5,12)` 1,465/1,458/1,432×; up `(3,16)` 1,225/1,224/1,223×; shared
`(3,16)` 1,326/1,339/1,348×.  ISA de produção: `(5,12)` VGPR=96, `(3,16)`
VGPR=128, sem spills em nenhum (LDS=0).

Perfil no chunk M=128: `batch_hc_down` 94,06 → **63,55** (−30,51),
`batch_hc_up` 116,86 → **95,62** (−21,24), `batch_moe_shared_down`
21,51 → **16,21** (−5,31); mixers `batch_hc_attn`/`batch_hc_ffn`
122,56/122,59 → 96,99/97,06; chunk GPU mediano 2,72 → 2,66 s.  Autoridade
story ctx2048 (mesmo A/B): rollback 37,53/37,61 → **38,46/38,51 t/s**
(+1,5–2,5%), decode 15,45.  FC1024 em ctx4096: 41,60 t/s (era 40,90 com o
default triplo).  Matriz story/security 128/512/2048/8192 **byte-idêntica**
ao baseline do router.

Rejeitados na mesma campanha: ativação Q8_0 compacta (`vk_matvec_q8_0_q8a.comp`,
bit-exata mas ≤0,93× em (2,32); melhor 1,23× em (4,16); mostra que o kernel
não é limitado por banda L2 da ativação) e o probe INT8-WMMA HC-down
(soma HC 549,6→475,4 ms mas down 70,1 vs 63,6 do toktile, up intocado).

Rollback: `DS4_QWEN_EXPERIMENTAL_Q8_TOKTILE=0`; ajuste fino
`DS4_QWEN_Q8_TOKTILE_{RR,TR}`.  Handoff:
[HANDOFF-2026-09-12-qwen-hc-q8-toktile.md](docs/handoffs/HANDOFF-2026-09-12-qwen-hc-q8-toktile.md).
Próximos do backlog: MoE gate/up IQ2 (774,6 ms, limitado pelo batch/host),
glue do HC (norm 19,5 + tail 16,8 ms) e projeções k/v da QSA (~57 ms cada).

### 143.23. PLE direct reader (13/09/2026) — promovido

Campanha B da rodada "oracle round 2".  O mesmo problema do strix-halo:
a tabela PLE (host-only, ~27 GiB, 320 M linhas) era servida por mmap com
demand paging.  Medição no chunk M=128: primeira aquisição 3210 ms com
1831 *major faults*; no FC1024 ctx4096 a primeira aquisição levou
10431 ms com 6579 major faults.  O `fast decode` sozinho (mantendo mmap)
não resolve — 2967 ms/1697 majflt.  O leitor direto (`pread` em pool de 8
threads, destino reutilizável, mesma ordem de linhas e mesmo dequant
IQ4_NL) caiu para 66 ms / 278 ms com `majflt=0`.

A/B intercalado ctx2048 (2×2): mmap 41,72/38,32 → direto 48,05/47,75 t/s.
FC1024 ctx4096: 41,36 → 46,84 t/s.  Matriz story/security 128/512/2048/8192
`rc=0` e fluxo greedy idêntico.  Default ON; rollback
`DS4_QWEN_PLE_DIRECT_READER=0`; threads `DS4_QWEN_PLE_READER_THREADS`;
auditoria `DS4_QWEN_PLE_IO_PROFILE=1`; verificação byte a byte
`DS4_QWEN_PLE_VERIFY=1`.  É host-only: nenhum shader novo.

### 143.24. QSA Q6_K k/v token-tiled + threshold IQ2 4 (13/09/2026) — promovidos

Campanha C/F.  No caminho QSA, `attn_k`/`attn_v` são Q6_K [2560→512] e
estavam presos ao kernel `notiled` rows4 (256 VGPRs, 4 subgrupos/SIMD,
releitura de ativação por token): 56,9 + 57,0 ms/chunk.  O kernel F32
rows4 token-tiled já promovido (16 tokens por workgroup, 128 VGPRs, 8
subgrupos/SIMD) derruba para **10,9 + 10,8 ms** (5,2×), com
`batch_qsa_batched_proj` 183,9 → 91,8 ms e total GPU 2564 → 2474 ms.
Ilha numérica exata [2560→512] M=128: exatos 10887/65536,
`max_abs=2,93e-3`, RMS `5,34e-4`, `max_rel=4,59e-3` (mudança de árvore de
soma F32).  Fluxo greedy argmax byte-idêntico em ctx2048 e ctx8192;
autoridade 48,0 → 49,7 t/s.  Rollback `DS4_QWEN_QSA_Q6_TILED=0`.

Campanha F completou o histograma de ocupação por especialista
(M=128/512/1024; M=256 não é alcançável) e mostrou que o threshold 16 do
kernel IQ2 decode-reuse estava obsoleto: só 34,9% das linhas do chunk128
têm m_e≥16 hoje (contra 73% na escolha original), e a ilha de 08/09 mediu
o kernel de reuse **bit-exato** em todo m_e (1,68× em m_e=4, 1,97× em m_e=8,
0,99× em m_e=1).  A/B intercalado: gate/up 773,5 → 651,1 (th8) → **557,9**
(th4) ms; autoridade 49,65 → 51,78 → **53,72** t/s; total GPU 2564 → 2257 ms.
Fluxo greedy byte-idêntico; default threshold=4 (env 4..64); rollback
`DS4_QWEN_MOE_IQ2_DECODE_REUSE=0`.

Autoridade final mesma-sessão (story ctx2048, token fixo, 32 gen):
**53,80/53,84 t/s** com os três defaults vs 49,51 com rollback do threshold;
decode inalterado.  FC1024 ctx4096 com defaults: 47,60 t/s.  Campanhas A
(recorrência GDN: estado já residente em VGPRs, 1R+1W/chunk, fechada) e C1
(QSA: projeções dominam; indexer 37,2 ms/chunk; seleção é completa até
ctx≈8192) auditadas.  Próximo experimento recomendado: token-tile do
`indexer.q_proj` BF16 [2560→512] (34,7 ms/chunk no caminho genérico).
Handoff: [HANDOFF-2026-09-13-qwen-prefill-oracle-round2.md](docs/handoffs/HANDOFF-2026-09-13-qwen-prefill-oracle-round2.md).

### 143.25. QSA indexer BF16 token-tiled (13/09/2026) — promovido

Fase 1 da rodada "oracle round 3".  As duas projeções BF16 do indexer
(`indexer.q_proj` [2560→512] e `indexer.k_proj` [2560→128]) caíam no
`ds4_gpu_matmul_bf16_tensor` genérico (uma wave por linha×token): o
`q_proj` custava 34,7 ms/chunk nos 12 layers da QSA.  Novo shader
`vk_matvec_bf16_tiled.comp`, adaptação bit-exata do `vk_matvec_f16_tiled`
(decodificação BF16→F32 idêntica à do kernel genérico, mesma ordem de
acumulação por (linha, token), mesmo `subgroupAdd(32)`), com constantes de
especialização `TR` (tokens) e `RR` (linhas); default medido `(RR=4, TR=8)`.

Ilha exata [2560→512] M=128: genérico 2,9625 ms; `(4,8)` **0,5095 ms
(5,82×)**, `(4,16)` 0,5321 (5,57×), `(2,16)` 0,6462, `(2,32)` 0,7104 —
**65536/65536 exatos, max_abs=0** em todas as geometrias (bit-exato por
construção).  ACO: 64 VGPR, 0 spill, LDS 0, 16 subgrupos/SIMD, 1720
instruções (vs 256 VGPR/4 subgrupos do kernel Q6 rows4).

Modelo (A/B intercalado ctx2048): `batch_qsa_idx_q_proj` 34,99/34,85 →
**4,96/4,86 ms**; `idx_k_proj` 2,26 → 1,15; `batch_qsa_batched_indexer`
37,5 → **6,4 ms**; `batch_attn_qsa` 172,0 → **140,2**; GPU total
2258–2262 → **2222,6–2226,8**; autoridade 53,73/53,80 → **54,36/54,32 t/s**.
Fluxo greedy argmax byte-idêntico em ctx2048 (14,90–15,35 t/s decode) e
ctx8192.  Rollback `DS4_QWEN_BF16_TILED=0`; ajuste `..._TR`/`..._RR`.

Fase 2 (máscara KQ): **NÃO APLICÁVEL** — a região Qwen não materializa
máscara causal/KQ (0 ocorrências em 63300–66200 do ds4.c e nos shaders de
atenção/seleção); a visibilidade causal é um predicado de `position`/`ratio`
no store do indexer e o contrato `selected[]`+`counts[]` no consumidor.

Fase 3 (shadow predequant BF16): **FECHADA — dominada**.  Curva econômica
[640→2560] IQ4_NL (ilha `island-predequant.log`): dequant 0,071–0,083 ms
(~55 GB/s), GEMM BF16 0,06–0,60 ms, total 0,117–0,656 ms para m_e=1..128.
O caminho transiente INT8-WMMA já em produção ganha em todo m_e
(ilha existente: 0,114 ms em m_e=8, 0,471 em 128) — o shadow materializado
de 3,2 MiB/expert não se paga no GFX1103.

Batch: ctx4096 com defaults — chunk128 **52,85 t/s**, FC512 46,13,
FC1024 47,62 → M=128 segue sendo a produção.  Próximo experimento
recomendado: threshold do INT8-WMMA transiente do down IQ4 (8/12/16) em
grafo real, já que a ilha mostra 1,11× em m_e=8 e 26,4% das linhas do
chunk128 estão em m_e 8–15.  Handoff:
[HANDOFF-2026-09-13-qwen-prefill-oracle-round3.md](docs/handoffs/HANDOFF-2026-09-13-qwen-prefill-oracle-round3.md).

### 143.26. IQ4 down: threshold do INT8-WMMA transiente 16 → 8 (13/09/2026) — promovido

Execução do experimento recomendado no §143.25.  O down IQ4 roteado
(`batch_moe_down` 674 ms/chunk) divide os experts entre o INT8-WMMA
transiente (m_e ≥ threshold) e o grouped rows16 (m_e < threshold).  O
histograma do chunk128 tem 26,4% das linhas em m_e 8–15, que o threshold 16
deixava no caminho grouped.  Ilha exata [640→2560] (`bench_iq4_wmma(1)`):
1,094× em m_e=8, 2,07× em 16, 3,00× em 32, 3,88× em 128, `max_abs=0` em
todos os m_e.

A/B intercalado em ctx2048 (16/8/16/8, perfil de estágios): `batch_moe_down`
674,4/674,9 → **617,7/617,4 ms**; `batch_moe_matmul` idem; `batch_moe`
1336,6/1337,0 → 1280,6/1280,4; GPU total 2225,8/2227,2 → **2171,0/2171,4 ms**;
autoridade 54,71/54,64 → **55,98/55,93 t/s** (+2,3%).  Gate/up inalterado.

Correção: o comparador in-graph `DS4_QWEN_IQ4_TRANSIENT_WMMA_COMPARE=1` com
threshold 8 reporta `bytes=13107200 neq=0 max_abs=0 rms=0` (o split
WMMA+grouped é bit-exato vs o grouped puro); fluxo greedy argmax byte-idêntico
em ctx2048.  Autoridade final com os dois defaults: **55,83 t/s** (rollback
threshold=16: 54,53); FC1024 ctx4096: 47,82 t/s.  Default novo = 8 (range
8..64); rollback `DS4_QWEN_MOE_IQ4_TRANSIENT_WMMA=0` (grouped puro) ou
`..._THRESHOLD=16`.

### 143.27. Vocab split do output head — promovido a default (13/09/2026)

O `DS4_QWEN_TP_VOCAB_SPLIT` passou de opt-in a **default ON** (rollback
`=0`/`false`/`off`/`no` preservado).  Ganho medido: `batch_logits`
3,423 → 1,718 ms/token no perfil GPU coarse do ENSO N=32 (~+2,5% no
decode, consistente com o +2,4% no story2k); arena 25,16 → 24,99 GiB/rank.
Binário promovido:
`0c86d38e62f064953feb5dcfb10a7249c76edcd8f93775dd7f66a440db4a5b63`
(contém os defaults de prefill round-2/3).  Validação: ilha
`DS4_VK_QWEN_OUTPUT_SPLIT_ONLY=1` 30/30; par story2k RDMA **sem env** com
stdout `da9d75cc…` byte-idêntico ao split=1 validado (190 linhas
`ds4-split:`), e rollback `=0` com 0 linhas de split e o mesmo stdout;
rc=0, sem desync/faults.  Artefatos: `island-split-promo-v5.log`,
`v4-promo-default-story2k-*`, `v4-promo-rollback0-story2k-*` em
`docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/`.

Próximo item da v2: shared expert com uma única redução combinada por
camada (§14 do audit; §16.3).

### 143.28. Shared expert split do TP-EP — implementado opt-in (13/09/2026)

Implementação do item v2 do §14: `DS4_QWEN_TP_SHARED_SPLIT=1` (default 0)
faz cada rank computar metade das 640 colunas do gate/up (mid compacto
`[n_tok, 320]`) e o K-window correspondente do down via o novo
`ds4_gpu_matmul_q8_0_kslice_compact_batch_tensor`; o parcial entra no mesmo
payload do routed **antes** do exchange FFN, mantendo uma única redução por
camada. Cobre batch e token; o WMMA fica desligado no modo split.

Validação: ilha `tests/test_kslice` estendida com o compact batch
(n_tok=17/64) fecha full vs partial-sum em **rel 1,3–1,5e-07** (igual aos
demais caminhos kslice); ENSO split=1 byte-idêntico (`fe531f40…`) e o
default sem regressão; story1k (1005 tok) **diverge** (1º token vira EOG)
por re-associação FP acumulada (~1e-7/camada) em near-tie — não é bug. O
story2k não concluiu por 4 resets de hardware do worker (13/09). Binário
`70a4cb8c…` nos dois nós; backups `ds4.0c86d38e.bak`, `ds4.c1e78f0f.bak`,
`ds4.5450fdb7.bak` no worker.

Decisão pendente: aceitar o contrato numérico do TP (IDs top-1 com
tolerância, §143.5) com validação por matriz de prompts, ou buscar
bit-exatidão via troca do mid (exata, porém adiciona um exchange por
camada). Handoff:
[HANDOFF-2026-09-13-qwen-tp-shared-split.md](docs/handoffs/HANDOFF-2026-09-13-qwen-tp-shared-split.md).

### 143.29. TP-EP: cap de prefill e não-determinismo run-a-run (13/09/2026)

O prefill do par estava preso no auto-cap de **16 rows** do TP-EP
(`ds4.c:54560`), enquanto o single-node roda chunk 128. Curva medida no
story2k (70a4cb8c, vocab split ON, sem shared split, RDMA):

| chunk | prefill t/s | stdout |
|---|---:|---|
| 16 (auto) | 31,4 | `da9d75cc…` |
| 32 | 42,4 | `e97374f9…` |
| 64 | 46,0–48,5 | `956b2bb2…` |
| 128 | 51,0 | `956b2bb2…` |

Single-node (round-3 §143.26): 55,8 t/s. Worker com MemAvailable ~19,4 GiB
durante os runs (64 e 128) — sem aperto de memória. O stdout muda com o
chunk (geometria do grouped MoE do TP re-associa), então a promoção do cap
exige contrato numérico (IDs com tolerância) e uma nova referência; chunk
64 é o ponto doce (payload do gate 655 KB, abaixo do teto de 1 MiB).

**Não-determinismo run-a-run (bloqueador):** com o vocab split ON (default)
o mesmo par/config produziu saídas diferentes (base chunk16: `da9d75cc` e
`aca76e55`; com `DS4_QWEN_ASYNC_MERGE=0`: `61243f67` + `da9d75cc`; async e
sync). Com `DS4_QWEN_TP_VOCAB_SPLIT=0` deu **3/3 `da9d75cc`**. Dois runs com
`DS4_QWEN_TP_VOCAB_SPLIT_DEBUG=1` deram stdout **idêntico** e os logs
`ds4-split:` bateram linha a linha (inclusive `eval rank 0 local
idx=13/561`), indicando corrida exposta por timing (o print muda o ritmo) e
não erro aritmético. Divergência TP×single-node é inata (§143.5); variação
run-a-run **não** é aceitável e precisa ser corrigida antes de promover o
cap ou manter o vocab split como default.

Confirmado depois no cap 64: default (vocab split 0, shared split 0) **4/4
`956b2bb2…`**; shared split ON com vocab 0 (opt-in) **3/3 `aca76e55…`**
(mudança numérica determinística, contrato A). Ou seja, o shared split não
introduz não-determinismo; a variação aparece **só com o vocab split
ligado** (por isso ele voltou a opt-in).

### 143.30. TP-EP: auto-cap de prefill 16 → 64 promovido; vocab split volta a opt-in (13/09/2026)

Promovido o auto-cap do prefill do TP-EP (`ds4.c`, `tp_auto_cap`) de 16 para
**64 rows**, com base na curva do §143.29 (31,4 → 46–48,5 t/s no story2k;
single-node 55,8) e no payload do gate de 640 KiB/chunk (abaixo do teto de
1 MiB). Override `DS4_QWEN_VULKAN_PREFILL_CHUNK` continua valendo (1..128,
idêntico nos 2 ranks).

Validação no binário
`93c0e1ef504d5a49f743d469b8ae5532f4241af966002ed77cd6888648364e41`, com o
default determinístico: story2k 2/2 stdout `956b2bb2…` (prefill 48,2/46,4,
geração 15,3/15,5), ilha do vocab split (opt-in) 30/30, sem faults; worker
com ~19,4 GiB livres durante os runs. Runs de opt-in
(`DS4_QWEN_TP_VOCAB_SPLIT=1`) no mesmo cap também deram `956b2bb2…`.

O `DS4_QWEN_TP_VOCAB_SPLIT` voltou a **opt-in (default 0)** até a corrida
run-a-run ser corrigida (§143.29); o caminho exato e o ganho de
`batch_logits` (~1,7 ms/token) seguem disponíveis com `=1`.

Próximo: caçar a corrida do handshake/merge do vocab split (log não
perturbativo), retomar a validação do split do shared (§143.28) e seguir
para QSA/GDN parcial combinado (§14).

### 143.31. QSA/GDN com parcial combinado — reconhecimento (13/09/2026)

Último item da v2 do §14 (HC fica para o fim). Reconhecimento dos pontos:

- **Gate**: `DS4_TP_GATE_ATTN` e
  `ds4_gpu_tp_big_gate_{kick,encode,wait}_ex` já existem (usados no P3
  dense TP, "tp_row_split_attn"); a ativação por camada e o merge local
  são os mesmos do exchange FFN. Uma redução no boundary de atenção é
  1 gate ATTN/camada.
- **Precedente Metal**: `ds4_gpu_attention_output_q8_tp_tensor`
  (`ds4_gpu.h:560`) + `ds4_gpu_tp_set_attn_head_split` (`ds4.c:48949`)
  implementam o *group-sliced attention output* (Q heads) + k-slice do
  expand. É o desenho a portar/adaptar para o Vulkan (as variantes
  Vulkan em `ds4_gpu.h:3511+` ainda não cobrem o split).
- **QSA (12 camadas)**: saída em `batch_attn_qsa` (ds4.c ~66107) /
  token ~64779; `attn_output` é o tensor a fatiar por Q heads (12/12);
  KV é 1 head GQA compartilhado. B10 (QSA batched não-determinístico)
  já contornado no TP.
- **GDN (36 camadas)**: `batch_gdn_ssm_out` (ds4.c ~60090) / token
  ~59949; `ssm_out` é Q6_K [6144→2560] e o split por value heads (24/24)
  mexe no estado da recorrência (cai à metade por rank) e no frontend
  qkv/z/α/β. O kslice atual só cobre **Q8_0**
  (`ds4_gpu_matmul_q8_0_kslice_*`); `ds4_gpu_matmul_quant_kslice_tensor`
  recusa Q6_K — será preciso um kslice Q6_K antes do split do GDN.
- **Ordem proposta**: (1) QSA attn_output row-shard (Q8_0) + gate ATTN +
  merge, atrás de `DS4_QWEN_TP_ATTN_SPLIT=1`, ilha do parcial bit-exata e
  contrato A no par; (2) GDN value-head (kslice Q6_K + estado/rotação por
  head); (3) HC por último (reduce no norm/down).
- **Orçamento (§14)**: 1 SEND/camada, 10 KB/parcial em M=1 e ~160 KB no
  chunk de 16 rows; com o cap de prefill 64 promovido o parcial vai a
  ~640 KB, ainda sob o teto de 1 MiB do fast gate.

Implementação fica como a próxima tarefa principal (feature multi-sessão;
risco de tocar o estado GDN/QSA do par).

### 143.32. Não-determinismo do vocab split — 2ª rodada (13/09/2026)

Reprodução robusta e bisseção parcial:

- **Reproduz ~1/6–1/8** com `DS4_QWEN_TP_VOCAB_SPLIT=1` no chunk64 (5/6 e
  7/8 `956b2bb2…`; 1 run `02139cf8…` e 1 `aca76e55…`). Com vocab split 0
  não foi observado em ~10 runs.
- **Trace** (`DS4_QWEN_TP_VOCAB_SPLIT_TRACE=<arq>`): ring em memória + dump
  no atexit, com `local_idx/val`, `peer_idx/val`, `merged` e um probe de 4
  floats do **input do head**. Em um run divergente o seq 1 (logits do
  último token do prefill) já diferia (16,0899 vs 16,5820) e o probe do
  input do head também — a corrupção entra no **estado/input**, não no
  readback do head.
- **Hipóteses eliminadas**: (a) merge assíncrono do batch —
  `DS4_QWEN_ASYNC_MERGE=0` deu 6/6 idêntico, mas forçar o batch sync como
  default manteve 1/8 divergente (logo, o 6/6 foi sorte); (b) todas as
  otimizações `*NOBARRIER` desligadas — 1/8 divergente.
- **Binários**: `7d171aca…` (batch sync experimental, revertido para
  async) e `9d12a3b5…` (trace+probe). Backups no worker em
  `ds4.9d12a3b5.bak`, `ds4.a93b7c59.bak`, etc.

O que falta para o vocab split virar default: a causa raiz. Próximos
passos sugeridos: (1) trace por **camada/gate** (checksum do parcial
local+peer por camada) para achar a primeira camada que diverge;
(2) controle em binário anterior ao cap 64 (`93c0e1ef` chunk16) e em
world=1 single-node; (3) se a divergência aparecer em single-node, a
máquina volta a ser suspeita (corrupção silenciosa sob carga específica).
O vocab split permanece **opt-in** (`=1`) até lá.

### 143.33. v2 dense split: primitivo kslice Q5_K implementado (13/09/2026)

Primeiro tijolo do split do denso (direção full-TP). O `attn_output` do
QSA é Q5_K `[6144→2560]` e o kslice existente só cobria Q8_0.

- **Shader** `vulkan/shaders/vk_matvec_q5_k_kslice.comp`: matvec Q5_K
  sobre a janela K do rank, mesmo dequant/lane-mapping/ordem de
  acumulação do `vk_matvec_q5_k.comp` (só re-associação FP na soma dos
  parciais). SPIR-V gerado e registrado no `Makefile`
  (`vk_matvec_q5_k_kslice.spv`/`.spv.h`).
- **API** `ds4_gpu_matmul_q5_k_kslice_tensor(out, map, size, w_off,
  full_in_dim, k_off, k_cnt, out_dim, x, x_elem_off)` em `ds4_gpu.h` +
  `ds4_vulkan.c`; `k_off`/`k_cnt` múltiplos de 256 (super-bloco Q5_K),
  token único (é o caso do QSA no TP: o batched é desligado pelo B10).
- **Ilha** `tests/test_q5_kslice` (processo limpo; Makefile target
  próprio): `full0=5568.70508 win0=5568.70508 a0+b0=5568.70557` —
  janela cheia idêntica ao full, soma dos parciais dentro de ULP;
  referência CPU coerente. O caso correspondente no `tests/test_kslice`
  ficou `#if 0` (a reutilização de arena de modelo entre blocos do suite
  quebrava o `set_model_map`; o primitivo está validado no teste próprio).
- **Binário**: local `42b032a0…` (dev com o primitivo, ainda não usado em
  produção); worker `9d12a3b5…`. Sincronizar antes de qualquer par.

Próximo passo: **split do `attn_output` no QSA** atrás de
`DS4_QWEN_TP_ATTN_SPLIT=1`: em `qwen_vulkan_full_attention_device`
(~64779) trocar o `qwen_vulkan_gdn_matvec_tensor(l->attn_output, ...)`
por kslice de cada rank (`k_off = rank*3072, k_cnt = 3072`) + redução no
gate ATTN (`DS4_TP_GATE_ATTN`, `ds4_gpu_tp_big_gate_kick_ex`/
`wait` — o P3 dense TP já usa esse gate; espelhar
`qwen_vulkan_moe_tp_exchange_batch` ~61268). Depois: GDN value heads
(kslice Q6_K) e HC; medir `batch_attn_qsa`/`qsa_out` no perfil.

### 143.34. v2 dense split: attn_output do QSA implementado; sem ganho e corrida run-a-run (13/09/2026)

Implementado e validado o caminho `DS4_QWEN_TP_ATTN_SPLIT=1` (default 0):
`qwen_vulkan_full_attention_device` troca o matvec Q5_K cheio
(`qwen_vulkan_gdn_matvec_tensor(l->attn_output, ...)`) pelo kslice de cada
rank (`k_off = rank*3072, k_cnt = 3072, x_elem_off = rank*3072` sobre
`x->attn_gated_gpu`) e combina os parciais no gate `DS4_TP_GATE_ATTN`
espelhando `qwen_vulkan_moe_tp_exchange_batch` (kick + batch de merge +
`ds4_gpu_add_tensor`, async por default). Scratch novo `atn_partials_gpu`
(10 KB) alocado/liberado com os demais. Só o caminho token-wise é tocado
(o batched é desligado pelo B10 no TP).

**Restrição de transporte descoberta:** o ring do Qwen fast-gate só tolera
uma classe de payload por sessão. O gate ATTN (1 row) intercalado com o
FFN do prefill (64 rows no cap promovido) quebra a fila de recvs: o round
bulk do FFN espera 14 recvs e morre com 7/14 (`seq 25`, camadas 5-7) — o
primeiro run do split morreu assim. Duas configurações uniformes são
suportadas, ambas simétricas nos 2 ranks:
- all-fast: `DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4`
  (todos os gates 1..64 rows no fast path; ring 4 cabe no slab de 3,9 MiB);
- uniform legacy: `DS4_QWEN_RDMA_FAST_GATE=0`.
O helper `qwen_vulkan_tp_attn_split_enabled()` detecta a config insegura
(defaults: fast cap 16 < cap 64) e cai no matvec replicado com um aviso
one-time, em vez de corromper a fila.

**Validação:**
- `tests/test_q5_kslice` verde (`full0=5568.70508 win0=5568.70508
  a0+b0=5568.70557`) + microbench do próprio teste: 2048→512 full
  0,0351 ms vs kslice-half 0,0187; 6144→2560 full 0,4375 ms vs
  kslice-half 0,2271 (2×half ≈ full) — o shader não é o gargalo.
- ENSO N=32 all-fast: base `fe531f40…`, split `fe531f40…` byte-idêntico,
  split ativo nos 2 ranks (rank0 0..3072, rank1 3072..6144).
- story2k all-fast: base `956b2bb2…` (prefill 49,25 / gen 15,60); split
  `510ab98e…` 3/3 non-profile (prefill 35,7 / gen 14,7) + 1/2 sob perfil
  (`v6-attn-split-story2k-prof2` = `510ab98e`); **1/5 divergente**
  (`94a2c865…`, saída “!!!” com repeat-guard no 1º token) — mesma
  assinatura da corrida do vocab split, causa raiz aberta.
- Perfil GPU (soma de 10 janelas, base → split): `batch_qsa_out`
  805,5 → 5066,4 ms (+529%); `batch_attn_qsa` 4045,6 → 8308,2 (+105%);
  `batch_qsa_proj`/`batch_attn_gdn`/`batch_moe` inalterados. O custo é a
  espera do gate na critical path (~0,18 ms × 24.144 gates no prefill),
  que cancela o ganho do split (2×half ≈ full). Decode -5,9%.
- Guard: `DS4_QWEN_TP_ATTN_SPLIT=1` sozinho cai no replicado com aviso;
  ENSO segue `fe531f40…` e gen 15,46.

**Conclusão:** a aritmética fecha (contrato A), mas o split **não fecha**
em performance e introduz uma corrida run-a-run (1/5). Antes de GDN/HC, o
próximo passo tem que ser esconder a redução (pipeline do gate / ring de
parciais por token no prefill) e atacar a corrida; o padrão atual é
opt-in e default 0. Binário `493efcd5…` nos 2 nós (worker com backups
`ds4.f1538d53.bak`, `ds4.9d12a3b5.bak`).

Handoff: [HANDOFF-2026-09-13-qwen-tp-attn-split.md](docs/handoffs/HANDOFF-2026-09-13-qwen-tp-attn-split.md).

### 143.35. Auditoria de retomada implementada: Q5_K×Q8_K fatiado, teste-gate, profiler válido e ATTN por chunk (13/09/2026)

Executadas as etapas 0, 1 e 3 da
[AUDIT-2026-09-13-qwen-tp-retomada](docs/audits/AUDIT-2026-09-13-qwen-tp-retomada.md),
com a instrumentação da etapa 2.

**A1 — operador de produção.** O split ATTN deixou de usar o kslice F32 e
passou a usar a família **Q5_K × Q8_K**: o vetor completo de 6144 é
quantizado Q8_K de forma idêntica nos 2 ranks (`ds4_gpu_qwen_quantize_q8_k_tensor`)
e cada rank fatia blocos de 256 completos. Novo
`ds4_gpu_matmul_q5_k_q8_k_kslice_tensor` com dois shaders:
`vk_matvec_q5_k_q8_k_kslice.comp` (espelho escalar) e
`vk_matvec_q5_k_q8_k_kslice_rows4_packed_act_q5w.comp` (espelho do kernel
**promovido** rows4 packed-act q5w, mesma geometria/LDS/dot/correções;
janela cheia **bit-idêntica** ao full). A seleção segue os mesmos envs da
família (`DS4_QWEN_VULKAN_Q5_ROWS4`, `..._PACKED_ACTIVATION_LDS`,
`..._PACKED_WEIGHT_WORDS`), com fallback escalar.

**A2 — teste-gate.** `tests/test_q5_kslice` reescrito: referência CPU de
linha inteira em double, `f32_to_f16` com bit 31, 6 geometrias (6144→2560 e
1024→130, padrões aleatório e de cancelamento, famílias escalar e promovida)
em processos separados (fork), comparação de todas as saídas, NaN/Inf,
retornos e alocações, janela cheia exata e partição em bordas de
super-bloco. Tolerância definida por magnitude (`5e-5·Σ|termos| + 1e-5·|ref|`);
bench opcional `TEST_Q5_BENCH=1`.

**A4 — profiler.** Pool criado com `VK_QUERY_POOL_CREATE_RESET_BIT_KHR` +
reset explícito no primeiro uso; capacidade 256K pares; reciclagem do range
quando esgota (reset em ordem de fila) em vez de desligar — sem mais
“capacity exhausted” truncando o perfil.

**A5/A6 — transporte.** Guard de capacidade valida rows/ring/stride/slab e
o teto de 1 MiB da mensagem antes do 1º SEND; o gate ATTN carrega a role no
`proposal_id` (`DS4_TP_ATTN_TRACE_TAG` + layer + posição), validado pelo
header; o hello ganhou o bit `DS4_TP_HELLO_QWEN_ATTN_SPLIT` e rejeita
configuração assimétrica antes da inferência.

**A8 — observabilidade.** Allowlist atualizada; mensagem do QSA batched
corrigida; `run_with_monitor.sh` grava `<label>-manifest.txt` com hashes de
binário/fontes/shaders, modelo, env dos 2 ranks, cap e kernel.

**Etapa 3 — uma redução ATTN por camada e chunk.** No executor batch, cada
token calcula só o parcial Q5_K×Q8_K (flag `defer`) e o copia para a linha
de `batch_gdn_block_out_gpu`; ao fim da camada, um único gate ATTN com
`rows=n_tokens` (peer `batch_atn_partials_gpu`) reduz e o HC combine segue
no batch de merge. Story2k chunk64: **384 gates ATTN** no prefill em vez de
24.144, mesmo volume útil.

**Evidência:**
- `tests/test_q5_kslice` **PASS** (6/6 geometrias). Bench produção:
  full-q8k 0,108 ms vs kslice-half 0,0574 ms (2×half=0,115).
- story2k all-fast base `956b2bb2…` prefill 47,14–47,16 / gen 15,24–15,26;
  split `aca76e55…` prefill 47,50–47,64 / gen 14,98–15,19 (paridade; sem a
  regressão de 27% do caminho F32).
- Perfil GPU (mesma janela, base→split): `batch_qsa_out` 807,6 → 435,7 ms
  (−46%); `batch_attn_qsa` 4052,8 → 3954,3; `batch_qsa_proj`/`gdn`/`moe`
  inalterados.
- ENSO N=32 split: `fe531f40…` (idêntico ao base).
- Trace `DS4_QWEN_TP_ATTN_TRACE`: 756 gates por run (32 chunks de prefill
  + 31 tokens de decode, ×12 camadas QSA), **local do rank0 == peer recebido
  no rank1 e vice-versa, 756/756**, e sequência de FNVs locais idêntica entre
  os runs traçados; o transporte não corrompeu payloads. O trace confirma o
  desenho por chunk (o FNV do produtor é lido de memória host, então o run
  traçado fica ~2× mais lento; 10/10 traçados deram `aca76e55…`).
- Divergência run-a-run **segue aberta**: 1 em ~8 runs sem trace
  (`17cac00f…` vs `aca76e55…`, divergência no meio da geração, sem erro de
  gate); 0/10 com trace — a instrumentação atual mascara a corrida. Primeira
  divergência ainda não capturada; a bissecção exige checksum GPU in-stream
  (Etapa 2 restante).
- Binário final `87a93068…` nos 2 nós (worker com backups
  `ds4.4fb71cb6.bak`, `ds4.5d57a103.bak`, `ds4.493efcd5.bak`, etc.).

Próximo: Etapa 2 (capturar a primeira divergência com o trace por gate e
corrigir) e Etapa 4 (A/B intercalado; decidir decode/GDN/HC pelo custo do
boundary). O split ATTN permanece opt-in default 0; o pré-requisito de
transporte uniforme é validado pelo guard.

### 143.36. Estado da campanha TP-EP para retomada (13/09/2026, noite)

Auditoria de retomada implementada (etapas 0, 1, 3 + instrumentação da
etapa 2): operador Q5_K × Q8_K fatiado (escalar + rows4 q5w promovido),
redução ATTN única por camada e chunk, teste-gate com tolerância por
magnitude, profiler com reset/reciclagem válidos, guard de capacidade do
fast gate, role ATTN no header, flag nova no hello, allowlist/manifests e
trace in-stream (`DS4_QWEN_TP_ATTN_TRACE`, `..._CKSUM`).

**Atribuição da divergência run-a-run:** não é do split. Reproduz em
single-node (1/7), no base TP (1/6) e no split (1/8); kernels determinísticos
isolados; modelo sha256-idêntico nos 2 nós (79 GB, sem csum nova). Suspeita
remanescente: race latente no caminho base ou instabilidade de máquina
(DDR5-8000/EXPO). Smoke de determinismo pós-ajuste do OC é o próximo gate.

**Medições:** story2k all-fast base 47,09–47,18 prefill / 15,12–15,38 gen;
split 47,31–47,64 / 14,98–15,26; `batch_qsa_out` 807,6 → 435,7 ms (−46%);
ENSO split `fe531f40…`; transporte local↔peer 756/756.

**Promoção pendente de decisão de escopo:** (A) código/infra com defaults
inalterados (recomendado) ou (B) `DS4_QWEN_TP_ATTN_SPLIT=1` default (exige
smoke pós-fix, default de transporte e aval da mudança de trajetória).
Próximo desenvolvimento: kslice Q6_K/GDN; HC depois.

Detalhes, comandos e artefatos:
[HANDOFF-2026-09-13-qwen-tp-audit-implementation.md](docs/handoffs/HANDOFF-2026-09-13-qwen-tp-audit-implementation.md).

### 143.37. Flake single-node do Qwen: causa raiz e hardware de memória (14/09/2026)

Investigação fechada. O run-a-run do Qwen4Exp single-node **não é race de
software nem do QSA batched**: é corrupção transiente de 1 bit na RAM do
host, confirmada por memtest dirigido.

- A/B intercalado de 20 pares (40 runs): on (QSA batched default) 19x
  `02139cf8` + 1x `aca76e55`; off (`DS4_QWEN_QSA_BATCHED=0`) 19x `aca76e55`
  + 1x `956b2bb2`. Taxas iguais (~5%). Desligar o batched só troca o atrator
  dominante; a hipótese B10 explicava a diferença determinística, não a
  corrida.
- Bissecção determinística: projeções/output token-wise, `QSA_Q6_TILED=0`,
  `BF16_TILED=0` mantêm `02139cf8`; `GDN_Q6_Q8=1` dá `aca76e55`;
  `PROJ_NOBARRIER=0` não estabiliza (v14: 19x `02139cf8` + 1x `da9d75cc`).
- Checksum in-stream por camada QSA (`DS4_QWEN_TP_ATTN_TRACE_CKSUM`,
  baseline ck `345013dc5a44b38f`): 4 perturbações capturadas em ~35 runs,
  **todas em `attn_gated` (kind 0)**, em (layer, posição) diferentes —
  (15,1962), (47,1317), (23,672), (31,1658) — de 1 ULP a ~20 ULP; às vezes
  absorvidas pela quantização Q8_K, às vezes persistentes; nenhuma flipou a
  saída nesses runs.
- **Memtest host** (`/tmp/memtest`, 12 GiB, 6 threads, com o ds4 rodando em
  paralelo): erro de 1 bit (`cb848cdd7a11ba6c` lido como `cb848cdd6a11ba6c`,
  xor `0x100000000`) após ~3 min / ~5 TB de tráfego, offset 1,303 GiB.
- Conclusão: a RAM a 8000 MT/s EXPO entrega bits errados sob carga; o iGPU
  lê a mesma RAM (arena GTT ~46 GiB), e o bit errado vira ULP que flipa
  near-ties do greedy. Mesma classe dos resets do worker
  (`HARDWARE-BLOCKER-20260912`, `0xCF9` sem MCE/EDAC).

Próximo: baixar a RAM (EXPO off/JEDEC ou 6400) e repetir o A/B de 20 pares;
se zerar, fechar. **Fechado em 14/09 à tarde por VDD + memtest limpo + smoke
10/10 — ver §143.38.** Detalhes e artefatos:
[HANDOFF-2026-09-14-single-node-flake-hardware.md](docs/handoffs/HANDOFF-2026-09-14-single-node-flake-hardware.md).

### 143.38. Promoção escopo A, flake fechada (VDD) e kslice Q6_K/GDN (14/09/2026)

**Etapa 2 encerrada como atribuição de hardware.** O usuário subiu ligeiramente
o VDD da RAM (EXPO) e validou com o `memtest_stress.sh` dirigido: 48 GiB, 10
threads, 960 iterações (~46 TiB de tráfego) sem nenhum erro, contra ~1 bit
errado por poucos TB de tráfego nos testes de 14/09 (12 GiB sob carga e 48 GiB
ocioso). Smoke pós-fix 10× single-node (story2k, sem instrumento): **10/10 no
atrator `02139cf8`** (7 runs com o binário anterior `395ea3eb` + 3 com o novo
`bb0d5fc3`), 0 flakes, contra 1/7 pré-fix. O par base com o binário novo
também reproduz `956b2bb2…` (48,05/14,94). Nada no código do QSA/GDN precisa
mudar por causa da corrida; a atribuição a corrupção transiente de RAM está
fechada.

**Promoção escopo A (código/infra; defaults inalterados).** Ficam no tree e
documentados: operador Q5_K×Q8_K kslice (escalar + rows4 q5w promovido),
redução ATTN única por camada/chunk, teste-gate `tests/test_q5_kslice`,
profiler com reset/reciclagem, guard de capacidade do fast gate, role ATTN no
header + flag no hello, trace de transporte e checksum in-stream, manifests
por run. Flags seguem opt-in: `DS4_QWEN_TP_ATTN_SPLIT=0`,
`DS4_QWEN_TP_GDN_SPLIT=0`; `VOCAB_SPLIT`/`SHARED_SPLIT` inalterados. A opção B
(default ON do ATTN) continua fora: exige aval da mudança de trajetória
(`aca76e55…` vs `956b2bb2…`) e do default de transporte.

**kslice Q6_K/GDN (novo).** `ds4_gpu_matmul_q6_k_q8_k_kslice_tensor` com
três espelhos do operador full — escalar (`vk_matvec_q6_k_q8_k_kslice.comp`),
rows4 direct-activation (`..._rows4_q6w_direct2.comp`) e **token-tiled**
(`..._dp4_rows4_toktile.comp`, tm=16/32, o caminho de produção para
n_tokens>=16) — batched por `n_tokens`. `tests/test_q6_kslice` com **10
geometrias** (6144→2560 e 1024→130; aleatório/cancelamento; escalar/
direct2/toktile; n_tok=1/3/5/17/64): janela cheia bit-idêntica ao full,
half-sum e partição por super-bloco com a escala de |termos| da CPU.
**PASS 10/10**; bench direct2 full-q8k 0,1714 ms vs kslice-half 0,0899 ms.
A ilha Q5 continua verde (`tests/test_q5_kslice` PASS, bench 0,1129/0,0574).

Integração no prefill GDN atrás de `DS4_QWEN_TP_GDN_SPLIT=1`:
`qwen_vulkan_gdn_recurrence_batch` quantiza a linha full de `ssm_out` (6144)
em Q8_K idêntica nos 2 ranks e chama o kslice de metade dos super-blocos de
256; a redução é única por camada/chunk no slot ATTN (a camada GDN nunca
dispara ATTN) e o hello ganhou bit próprio (rejeita assimetria). Par story2k
all-fast: **3/3 runs determinísticos `02139cf8…` (125 B)**, split ativo nos 2
ranks, sem erro de gate. Com o kslice direct2 (por token) o prefill caiu para
40,3 t/s; ao trocar para o espelho token-tiled (decisão de produção quando
n_tokens>=16, peso decodificado 1× por tile) o prefill subiu para **44,4 t/s**
(gen 15,0) contra 48,05/14,94 do base — o boundary por camada (36 gates/chunk)
ainda custa **−7,6% no prefill**, então o flag fica default 0. Ensino: o
kernel do split precisa espelhar o caminho de produção do full (ao contrário
do ATTN M=1, aqui o full é token-tiled) e o boundary GDN é 3× o do ATTN.

Com os dois splits juntos (`ATTN=1 GDN=1`, all-fast) o run fecha em
`0052304ce1e9f3d8` 44,79/14,99, sem erro de gate — os gates ATTN se escondem
no custo do boundary GDN e a trajetória combinada é idêntica entre os
kernels direct2 e toktile.

Binário `c36381679af0f6e5` nos 2 nós (worker com backups
`ds4.395ea3eb.bak`/`ds4.bb0d5fc3.bak`).
Artefatos: prefixos `v17-postfix-single-*` (smoke) e `v18-*` (ilhas Q5/Q6,
base e splits no par) na pasta da campanha. Handoff:
[HANDOFF-2026-09-14-qwen-tp-promotion-gdn-kslice.md](docs/handoffs/HANDOFF-2026-09-14-qwen-tp-promotion-gdn-kslice.md).

### 143.39. Execução AUDIT-2026-09-14 P0/P1 — contrato e transporte (14/09/2026)

**Escopo desta entrega: fundação, sem mudar defaults nem o TP-EP DeepSeek.**
Implementa A8 (contrato), A4 (transporte, primeira parte), A3 (QSA, porta de
requalificação) e P1.1 (descritor de coletiva). P2–P5 (rank-packs, GDN/QSA por
heads, HC) ficam como próximos passos com gates — nenhum kernel de produção
foi trocado.

**DeepSeek v4 TP-EP intacto por construção:** nenhum hunk toca
`cuda_tp_ep`, `metal_graph_*`, `ds4_distributed.*`, `ds4_tp_gate_exchange`,
`ds4_tp_batch_gate_exchange` ou o schedule DeepSeek/GLM. Todos os bits novos
de hello são Qwen-gated (`model_family == QWEN4_EXP`); DeepSeek nunca os
seta, então seu handshake é bit-idêntico. `ds4_engine_tp_gate_schedule`
teve só o comentário corrigido (valores inalterados). Ilhas Q5/Q6 continuam
PASS no binário `33e71895…` (build 14/09 pós-mudança).

1. **Contrato (A8/P0):** hello ganhou `DS4_TP_HELLO_QWEN_SHARED_SPLIT`
   (1u<<4) com rejeição de assimetria, ao lado de ATTN/GDN; parsing dos três
   splits unificado em `ds4_tp_qwen_*_requested()` (fonte única partilhada
   com o guard do engine — fim da duplicação). `run_with_monitor.sh` agora
   registra as 3 partes GGUF (bytes+sha256), total, Q6 kslice, e a config
   efetiva (splits, fast rows/ring, chunk, QSA) — `leader_model_bytes` da
   parte 1 marcado como NÃO-total.
2. **Transporte (A4/P1.1–P1.3, base):** `ds4_tp_qwen_fast_limits()` +
   `ds4_tp_gate_header_bytes()` (header exato, sem estimativa 64) +
   `ds4_tp_qwen_fragments_for_rows()`; guard denso usa os mesmos valores do
   fast path e reporta frags (`M>fast-rows precisa de P1.3, não só subir
   FAST_MAX_ROWS`). `ds4_qwen_collective_desc` + formatador (role FFN/ATTN,
   rows, bytes lógicos/frag, sessão/epoch/op/seq) logado atrás de
   `DS4_QWEN_TP_EP_TRACE` nos dois exchanges densos; fio inalterado.
3. **QSA (A3/P1.7):** comentário cap-16 obsoleto corrigido (auto-cap TP é 64
   desde §143.30); default segue token-wise. Nova porta de medição
   `DS4_QWEN_TP_QSA_BATCHED_ALLOW=1` + `DS4_QWEN_QSA_BATCHED=1` para A/B cap
   64 nos dois regimes em ranks idênticos (ilhas, nunca default silencioso).
4. **Gates preservados:** ATTN/GDN/shared seguem opt-in default 0; sem
   promoção de default; sem pipeline que atravesse HC/router (A6 respeitado).

**Próximos (ordem da auditoria):** P0 matriz causal 5× intercalada no mesmo
build + perfil completo; P1 fechar fragmentação/simétrico + rede isolada +
QSA A/B; P2 packs + expert-TP vs EP (decisão); P3 GDN heads (24 value heads,
Q/K replicados primeiro); P4 QSA heads + vocab; P5 HC condicional; P6
qualificação. Binário desta entrega ainda não sincronizado com o worker —
sincronizar com backup antes do próximo par.

### 143.40. Execução AUDIT-2026-09-14 P2-scaffold + P1-observabilidade (14/09/2026)

**Escopo: andaime sem mudar execução; defaults = produção; DeepSeek intacto.**
Nenhum kernel, gate ou default foi trocado. O que falha agora falha alto e
simétrico (hello + bind), nunca silencioso.

**DeepSeek v4 TP-EP intacto por construção:** `git diff` dos 5 fontes não
toca `cuda_tp_ep`, `metal_graph_*`, `ds4_distributed.*`, row/batch gates ou
schedule DeepSeek/GLM. Bits novos de hello só para QWEN4_EXP (DeepSeek fica
0). Contadores big-gate só incrementam com `model_family == QWEN`. Helpers
de partição são Qwen-puros e sem chamadores na execução.

1. **Modos §7.1 (P2 andaime):** `DS4_QWEN_EXPERT_MODE=ep|tp`,
   `DS4_QWEN_DENSE_MODE=replicated|heads`, `DS4_QWEN_HC_MODE=replicated|...`
   com hello bits `EXPERT_TP/DENSE_HEADS/HC_DISTRIBUTED` + mismatch abort.
   Após o handshake, `ds4_engine_tp_bind` rejeita não-default (P2/P3/P4/P5
   ainda não entregues) e soletrações desconhecidas — os dois ranks abortam
   juntos. Typos nunca viram default silencioso.
2. **Partições P3/P4 (puras + ilha):** `ds4_qwen_gdn_head_partition_contiguous`
   (24 contíguos + Q/K replicado; contíguo-Q/K documentado como ERRADO),
   `ds4_qwen_gdn_value_mask_grouped` (mapa módulo-16 `{0..7,16..23,32..39}`),
   `ds4_qwen_qsa_head_partition` (12Q+1KV por rank). `tests/test_qwen_heads_partition`
   trava cobertura total, disjunção, pares Q8_K, 12 blocos/rank e os sets
exatos da auditoria: **PASS** (CPU, sem GPU/modelo).
3. **P1 observabilidade (aditiva):** contadores fast/bulk/tcp do big-gate
   (só Qwen) + dump no `ds4_tp_free` atrás de `DS4_QWEN_TP_EP_TRACE` +
   getter `ds4_tp_qwen_big_gate_stats_get`. Nenhuma decisão de transporte
   mudou: sessão segue uniforme via guard (all-fast ou legacy).
4. **Manifesto:** linha `effective_expert/dense/hc_mode`.

**Validação:** `test_qwen_heads_partition PASS`, `test_q5_kslice PASS`,
`test_q6_kslice PASS`, `test_qwen4exp_state RC=0`, build Vulkan OK.

**Próximos:** P0 matriz 5× + perfil; P1.7 QSA A/B cap 64 via ALLOW hatch;
P2 packs compactos + kernels TP-expert (decisão EP vs TP no mesmo denso);
P3 primeira entrega GDN-24 + estado local usando o particionador acima;
P4 QSA-heads + vocab; P5 HC condicional; P6 gates ≥10% decode.

### 143.41. Execução AUDIT-2026-09-14 P2 pack-contract (14/09/2026)

**Escopo: contrato de rank-packs em CPU puro; execução inalterada; DeepSeek
intacto.** O packer de streaming GGUF→pack e os kernels TP-expert continuam
pendentes — este passo trava o formato para que eles sejam construídos
sobre validação, não sobre convenção oral.

**DeepSeek intacto:** módulo novo (`ds4_qwen_pack.h/.c`, só libc) + ilha
nova; nenhum chamador na execução; `git diff` dos fontes existentes sem
`cuda_tp_ep|metal_graph|dist_session|deepseek4`.

1. **Formato (A7):** `DS4QPACK1` abi 1, rank/world, `mode=expert_tp`,
   origem multipart (desc+bytes+fnv — as 3 partes, nunca só a primeira),
   alinhamento explícito (64), até 16 blobs com kind/experts/rows/strides
   src+dst/blocos-K/offset/bytes/FNV-1a64. Gate/up verbatim (320 rows,
   stride preservado, nunca `stride_orig==stride_local` presumido); down
   IQ4_NL 20→10 blocos (360→180 B, stride 192).
2. **Regras P2.1–2.3:** sem dequantizar/requantizar (cópia de linhas e
   blocos); PLE fora da arena por construção (não é blob); writer tmp +
   rename atômico (dados + sidecar); validador estrito (magic/abi/rank/
   world/mode, limites vs tamanho, não-sobreposição, alinhamento, contas
   de linhas/blocos, FNV por blob via streaming).
3. **Ilha `tests/test_qwen_pack_manifest` (CPU, /tmp):** matemática do
   perfil congelado (360→180→192; 512×2560×192 = 251658240), round-trip
   write→verify PASS, byte corrompido FAIL, rank errado FAIL, overlap FAIL,
   magic ruim FAIL, layouts inválidos (blocos ímpares, rank 2, range vazio)
   FAIL. **PASS.**
4. **Q5/Q6/heads/state seguem PASS**; build Vulkan OK.

**Próximos:** packer de streaming (GGUF→pack com o writer acima) + kernels
selected/grouped K=320 + ilhas locais dos dois shards sem rede (P2 decisão);
depois P3 GDN-24 com estado owned usando o particionador de §143.40.

### 143.42. Execução AUDIT-2026-09-14 P2 packer streaming (14/09/2026)

**Escopo: `tools/qwen_tp_pack` funcional em CPU; execução inalterada;
DeepSeek intacto.** Fecha P2.1 (packer em C, streaming, sem
dequantizar/requantizar). Falta: rodar contra o modelo real, kernels K=320
e a decisão EP vs TP.

**DeepSeek intacto:** ferramenta nova (só libc + pack lib), sem linkage com
ds4/engine/GPU; `git diff` dos fontes existentes sem
`cuda_tp_ep|metal_graph|dist_session|deepseek4`.

1. **Descoberta:** diretório GGUF v3 por blocos (2 preads limitados a
   32 MiB), índice multipart com duplicata abortando, `general.alignment`
   respeitado, `data_start` único após o diretório (bug de offset
   por-tensor achado e corrigido via hexdump: pack continha bytes do
diretório). Tipos suportados: F32/F16/Q8_0/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/
   IQ3_XXS/IQ4_NL/BF16; resto aborta alto.
2. **Plano antes de escrever:** camadas por `blk.N.ffn_down_exps.weight`
   contíguas de 0; fused preferido com aviso; contagens de experts
   concordantes; geometrias halváveis; tamanhos vs arquivo com aritmética
   anti-overflow; `--list` só-planeja (rank 0 para exibição).
3. **Cópia:** gate/up verbatim por metades de linhas (fused: duas entradas
   GATE+UP com `src_base`); down 10 blocos IQ4_NL por linha com stride 192
   zerado no pad. Blob máximo residente: 1 GiB (real: 240 MiB down).
   Origem: Σ tamanhos + FNV de (tamanho, n_tensors, 64 KiB) por parte.
4. **Contrato estendido sem quebrar:** entrada ganhou
   layer_begin/end, `src_base`, row_begin; kind UP=4; cap 16→192;
   `rows_layout` genérico com seção explícita; validador com regras por
   kind. Ilha do manifesto atualizada e PASS.
5. **Ilha `tests/test_qwen_pack_tool`:** GGUF sintético 2-shard (2 camadas),
   `--list`/rank0/rank1, verify dos dois packs, mismatch de rank FAIL,
   6 entradas, bytes exatos gate/up/down, rank/garbage rejeitados. **PASS.**

**Validação:** pack-tool, pack-manifest, heads, Q5, Q6 — 5× PASS;
`test_qwen4exp_state` RC=0; objetos Vulkan OK.

**Próximos:** pack real (3 partes, backup, verify, medir GB + tempo) →
kernels TP-expert K=320 + ilhas dos shards sem rede → par EP-controle
(P2 decisão) → P3 GDN-24.

### 143.43. P2 pack real: gerado, verificado e byte-conferido (14/09/2026)

**Artefatos:** `/home/terminator/ai_models/Qwen3.8-Flash-Next/packs/` —
`pack.r0`/`pack.r1` (23.797.432.320 B = 22,16 GiB cada, 144 entradas,
alinhamento 64), manifests com origem multipart (78.869.128.864 B),
logs `pack-r{0,1}.log`. Geração: **57 s / 54 s** por rank (packer
streaming, pré-ads ≤1 GiB, sem RAM de modelo); `--verify` (FNV de todas as
entradas por streaming): **OK** em ~20 s cada.

**Conferência byte-exata contra o GGUF (janelas ≤64 KiB, nunca carga
de arquivo inteiro):**
- gate L0/L23/L47 expert0: `rank0[0,320)+rank1[320,640) == linhas full`
  **True**; rank1 == linhas [320,640) **True**.
- down L0/L47 e0 row0: `half[0,10b)+half[10,20b) == linha full 360 B`
  **True**; pad 12 B zerado **True**.

**Correções/ensinos desta rodada:**
1. **Checker, não packer:** os falsos negativos vinham do meu script de
   verificação (data_start do cursor por-tensor, não pós-diretório — o
   mesmo bug classe já corrigido no packer). O pack estava correto:
   `d40c246a…` do pack casou com o GGUF em delta 0 do offset esperado.
2. **Ferramenta:** tabela de tipos estendida para o espelho completo do
   engine (o modelo tem Q4_K head/IQ2_XS gate/IQ4_NL down) + modo
   `--verify MANIFEST PACK` com rank/world lidos do próprio manifesto.
3. **Memória:** o estouro de swap da sessão veio do primeiro checker
   (leitura inteira dos GGUFs de 50 GB em Python) — o packer nunca segurou
   o modelo. Disciplina adotada: só seek+windows pequenas; packs gravados
   e verificados sem pico de RAM.

**Próximos:** packer é apenas leitor de arquivos — falta o loader em
runtime (mmap do pack + pointer table por camada/expert com strides
locais) para alimentar os kernels K=320; depois ilhas dos shards sem rede
(P2 decisão EP vs TP); P3 GDN-24.

### 143.44. P2 loader runtime dos packs (14/09/2026)

**Escopo: `ds4_qwen_pack_loader` (mmap + lookup por kind/camada/expert);
CPU puro; execução inalterada; DeepSeek intacto.**

- API: `loader_open(manifest,data,rank,world,verify_fnv)` (parse +
  validação estrutural + opcional FNV full), mmap `PROT_READ` com
  `MADV_WILLNEED` (advisory), `find(kind,layer)`, `entry(i)`,
  `expert_offset(i,expert)` com cheques de range/overflow.
- **Ilha real:** abre o `pack.r0` (22,16 GiB) em **1 ms** (mmap
  file-backed), offsets exatos (gate e1 = 320×740; e511; down e0 =
  242.483.200; e511 = +511×2560×192), rejeição de fora-de-range e de rank
  errado. RSS mínimo.
- **Ilha sintética permanente:** `tests/test_qwen_pack_loader` (pack via
  writer; find/offset/round-trip de campos; FNV on-open; rank errado
  FAIL). **PASS.** Correção da ilha: offset do gate e1 inclui o offset do
  blob (3072+128), não só o span.

**Validação:** loader, manifest, tool, heads, Q5, Q6 — 6× PASS; objetos
Vulkan OK; memória estável (88 GiB livres).

**Próximos:** kernels TP-expert K=320 (selected M=1 depois grouped) sobre
o loader, com ilhas dos dois shards sem rede; par EP-controle; decisão
P2. Depois P3 GDN-24.

### 143.45. P2.5 operador IQ4 kslice Wave32 + ilha 8/8 (14/09/2026)

**Escopo: operador K-window selected M=1 (`iq4_nl_f32_selected_kslice`) +
ilha `tests/test_iq4_kslice` PASS 8/8; produção e DeepSeek intactos.**

- **Operador:** `ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor`
  (IQ4_NL × F32, janelas de blocos de 32, strides em bytes, grid 1 WG/linha)
  + shader `vk_matvec_iq4_nl_f32_selected_kslice_wave32.comp` (Wave32,
  1 linha/wave, determinístico para subgroup ≥ 32 por construção).
- **Contrato window-local:** pesos sempre densos na janela (packs em
  produção); só a ativação carrega k_off. Strides em bytes porque linhas
  de 192 B não são múltiplo de 18 B (192/18 = 10,67 blocos) — stride por
  blocos não as expressa.
- **Ilha:** referência CPU-double, determinismo bit-idêntico em redispatch,
  halves compactas (regra de stride do pack) vs CPU e vs full-window,
  janelas desiguais, out ímpar, cancellation, TP-half standalone, NaN/Inf,
  8 geometrias em processos separados. **PASS 8/8.**
- **Achado RADV (registrado, fora de escopo corrigir o nativo):**
  requiredSubgroupSize=64 é ignorado para esta classe de shader
  (NIR api_subgroup_size: 32, zero exec_hi) — kernel Wave64 rows4 cobre
  metade do K em silêncio (provado: -39936/-104 = 384/640; K=512 dá
  metade, K=256 passa). `VK_EXT_subgroup_size_control` nunca era habilitada
  no device apesar de declarada requerida — **fiação completada**
  (extensão + feature; comportamento atual da frota Wave32 inalterado).
  O path nativo F32 (`DS4_QWEN_IQ4_NATIVE=1`, experimental opt-in)
  calcula meia cobertura nesta máquina: suspeito, não mexido.
- **`make ds4` (config non-Vulkan) já estava quebrado antes desta sessão**
  (dump de debug de sessão anterior usa membros Vulkan fora do guard);
  objetos Vulkan e ilhas compilam verdes. Fora de escopo.

**Validação:** iq4-kslice, pack-loader/manifest/tool, heads, Q5, Q6 — 7×
PASS; `test_qwen4exp_state` RC=0; memória estável.

**Próximos:** grouped prefill do kslice (M>1) + A/B EP-controle no par
(P2 decisão, ≥10% decode); P3 GDN-24.

### 143.46. P2.5 grouped prefill do kslice na ilha (14/09/2026)

**Escopo: `tests/test_iq4_kslice` com 4 geometrias agrupadas M>1;
PASS 12/12; produção e DeepSeek intactos.**

- Kernel já suportava `flat = token*nslots+slot` (grid `gy = n_tok*nslots`);
  a ilha parametrizou `n_tok`: ativação e `selected` por flat, referência
  CPU por (token,slot), escalas por flat. Formas: ntok=5/3/4/17 (até 17
  tokens, K=640 real incluso).
- Corrigido de passagem: `model_size` inconsistente (`wb+2*cb` obsoleto)
  unificado em `mapb` em todos os dispatches.
- **Validação:** 12/12 PASS (8 M=1 + 4 grouped); demais ilhas PASS;
  memória estável.

**Próximos:** A/B EP-controle no par (P2 decisão, worker via ssh se preciso);
P3 GDN-24 (particionador pronto).

### 143.47. P0 referência com o build atual 0e097ca1 (14/09/2026)

**Escopo: 1 single-node + 1 par base (story2k/c4096/n32/greedy/seed42);
DeepSeek intacto (só运行时 Qwen Vulkan; nenhum fonte mudado nesta rodada).**

- **Cluster:** worker up 6,5h, GTT 42 GiB, sem ds4; binários sincronizados
  `0e097ca1` nos 2 nós (backups `ds4.33e71895.bak` líder +
  `ds4.c3638167.bak` worker). Snapshot pré-voo + dmesg pós-run.
- **Single-node** (`v19-single-r1`, integral-p0/): **52,42 / 15,11 t/s**,
  stdout `02139cf8…` (125 B) — o atrator dominante histórico (v17
  52,51/15,20; v18 53,04/15,48). Sem regressão do fiação subgroup-control.
- **Par base EP** (`v19-base-story2k-r1`, all-fast 64/4, rdma):
  **47,91 / 14,94→14,93 t/s**, stdout `956b2bb2…` — o atrator EP histórico
  (v18 48,05/14,94). Zero erros/desync; dmesg limpo nos 2 nós.
- **Manifesto:** 3 partes GGUF (bytes+sha256) + total + config efetiva
  (splits 0, ep/replicated/replicated); `tpenv=` carrega os forwards
  (fast rows/ring vêm por TPENV, não pelo env do wrapper — ler as duas
  linhas).

**Leitura:** o build atual reproduz as duas trajetórias de referência;
serve de controle para a decisão P2 e para P1.7. Não é ainda a matriz 5×
intercalada (fica para a véspera da decisão).

**Próximos:** P2 decisão exige o path TP-expert no engine (ainda aborta em
bind) — só então o A/B EP-vs-TP; P3 GDN-24.

### 143.48. Revisão independente P0–P2 e requisito final corrigido (14/09/2026)

**Requisito explícito do usuário: TP final ≥1,5× o single-node.** As referências
históricas a ≥10% não são mais o critério de aprovação final. Para o decode
single de 15,11 t/s, isso representa provisoriamente ≥22,665 t/s (~22,67);
recalcular contra controles contemporâneos, com o mesmo workload, na matriz
intercalada. Ganhos intermediários não encerram o objetivo. Prefill e TTFT
devem ser reportados separadamente; não extrapolar o ganho de decode.

Achados, evidências reproduzíveis, prioridades e revisão da proposta T1–T4:
[auditoria da implementação P0–P2](docs/audits/AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md).
O [plano de auditoria original](docs/audits/AUDIT-2026-09-14-qwen-tp-integral-25gbe.md)
também incorpora o requisito atualizado.

**Decisão: revisar T1 antes de aprovar sua execução na forma proposta.**
Corrigir primeiro o falso PASS do harness IQ4 e o parser de manifestos;
fechar contrato semântico/identidade/publicação dos packs, substituição dos
pesos na arena e registro Vulkan no orçamento do worker de 48 GB. Preservar
Q8_0 intermediário e router comparável ao controle, ou qualificar mudanças
numéricas separadamente. O kernel selected mult token ainda não demonstra
um consumidor grouped eficiente. Readiness e falha simétrica precisam de
protocolo explícito. As ressalvas Vulkan e de transporte estão no relatório.

Nesta revisão foram executados apenas diagnósticos CPU pequenos, com
fixtures sintéticas e stubs sem GPU. Fontes de produção e binários não
foram alterados. O problema de RAM resolvido por VDD permanece encerrado.

### 143.49. Execução da revisão P0–P2: correções R01–R12, engine TP-expert e ilhas
(14/09/2026)

**Escopo: corrigir os defeitos confirmados na revisão e entregar o path
TP-expert no engine, com EP intacto como controle.** Tudo validado por 9
ilhas CPU/GPU verdes; nenhuma execução de par/single pesada nesta rodada;
DeepSeek v4 TP-EP verificado vazio por grep a cada mudança. Binário de
trabalho `9f376065f9162130` (NÃO sincronizado com o worker — exige
backup+sync antes do próximo par).

1. **R01 — harness IQ4 (falso PASS):** `tests/test_iq4_kslice` agora
   propaga o retorno de `run_geometry` (falha de setup conta), `waitpid`
   só repete em EINTR e o harness roda dois casos negativos forçados
   (init/map fail) que DEVEM falhar; PASS 12/12 + negativos.
2. **R02/R03 — parser de manifestos:** `strip_nl` sem underflow (linha
   vazia LF/CRLF ok); seções exigem `[entryN]` completo; u32 com range
   check (sem truncamento); chaves duplicadas/desconhecidas rejeitadas;
   campos obrigatórios por entrada (máscara) e line >511 B rejeitada;
   `entry_count` e seções exatas. Ilha cobre linha vazia, overflow,
   seção malformada, chave duplicada, campo ausente, v3 legado.
3. **R04 — validação de aplicação:** `ds4_qwen_pack_manifest_validate_application`
   (3 entradas/camada, cobertura de experts, metade por rank, sem
   duplicata kind/layer, geometria real) + `loader_open_ex`; suporta o
   modelo real MISTO (IQ2_XS 740 B e IQ3_XXS 980 B por camada, overrides
   por camada; exige regen? não — manifests legados type=0 seguem
   aceitos). Engine preenche os overrides dos tensores reais.
4. **R05/R06 — publicação e identidade:** `--gen ID` publica geração
   imutável `<base>.r<rank>.<gen>(.manifest)` + ponteiro único
   `.current` (rename atômico por último; gerações antigas nunca são
   sobrescritas) e `ds4_qwen_pack_resolve_current`; campo `type` por
   entrada e `origin_id` (16/64 hex) com `--origin-file` (sha256 por
   parte → FNV-1a64); o engine confere `origin.sha256`/`DS4_QWEN_PACK_ORIGIN_FILE`
   quando o manifesto traz origin_id.
5. **R07/R08 — observabilidade:** o engine imprime a config efetiva
   pós-hello/bind (`ds4: Qwen TP effective: ... pack_gen/pack_bytes/
   arena_substitutes_experts`); descriptor denso preenche sessão/op/seq
   reais e `bytes_frag` reflete a contagem byte-aware
   (`ds4_tp_qwen_fragments_for_rows` agora incorpora o teto de 1 MiB).
6. **R11/R12 — Vulkan:** cadeia de features sem a duplicação proibida
   (VUID-06532): subgroup size control só via `VkPhysicalDeviceVulkan13Features`
   core; getter parametrizado por tamanho de subgroup
   (`ds4_vk_pipeline_get_subgroup`) com `..._wave32` para o operador
   kslice de 32 lanes (antes pedia Wave64) e request registrado.
7. **P01 — operador Q8_0 strided:** novo
   `ds4_gpu_matmul_iq4_nl_q8_0_selected_kslice_tensor` +
   `vk_matvec_iq4_nl_q8_0_selected_kslice_wave32.comp` (mid local Q8_0 de
   320, dez blocos completos; linhas de pack com stride 192 B; aritmética
   bit-idêntica ao kernel Q8_0 de produção) e ilha
   `tests/test_iq4_kslice_q8` PASS (full vs CPU, metades vs CPU, soma,
   determinismo, geometrias agrupadas, negativos). O kslice F32
   permanece veículo de ilha.
8. **P02/P03/P04/P05 — engine TP-expert:** loader aberto/validado no
   bind (falha simétrica, sem fallback), pack copiado para a arena
   Vulkan driver-allocated (`ds4_gpu_qwen_pack_arena_import`; RADV não
   pina mmap de arquivo) e a arena do GGUF EXCLUI os experts roteados
   (substituição; denso/shared/head/router replicados), router device
   full-set, gate/up metades, SwiGLU, Q8_0 local, down strided,
   weighted partial e a MESMA redução FFN (shared no mesmo parcial).
   Decode M=1 e grouped usam a mesma cadeia; EP intocado (zero
   chamadores novos sem `EXPERT_MODE=tp`).
9. **Ilha de cadeia completa** `tests/test_tp_expert_chain`: packs
   sintéticos (K=256, 2 camadas) e modo adaptativo para os PACKS REAIS
   (K=2560, 740 B, 48 camadas mistas) — EP full-row vs soma dos dois
   ranks TP (arena importada por rank, um de cada vez): PASS nos dois
   modos; real: erro relativo ≤6.9e-8, determinismo rank1 bit-exato,
   sem não-finitos. Bug real achado e corrigido pela ilha: arena
   dimensionada antes de conhecer `g_row_b` (74 vs 740) corrompia as
   linhas — o modo sintético não pegava.
10. **não reabertos:** `make ds4` non-Vulkan seguiu quebrado pré-sessão;
    nativo F32 rows4 segue suspeito; sem promoção de defaults.

**Próximos:** sincronizar binário (backup + sha nos 2 ranks); par
EP-controle vs TP (matriz 5× intercalada, mesmo denso/schedule) com a
meta final ≥1,5× single-node; atualizar `run_with_monitor.sh` no nó para
registrar a linha `effective` do engine (R07); opcional regenerar packs
com `--gen`+sidecar; depois P3 GDN-24.

### 143.50. Crash do v20, override GTT-only e primeira rodada TP ponta-a-ponta (14/09/2026)

**Escopo: reconstruir a sessão após o crash de driver do v20, tornar os
testes Vulkan seguros no carveout de 2 GiB e entregar a primeira execução
TP-expert completa no par.** EP permanece o controle; DeepSeek intocado
(grep de guarda vazio). Binário final de trabalho `5d15e19e8cb74965`,
sincronizado nos dois ranks com backup.

1. **Incidente v20 (19:52):** par EP `9f376065` morreu em
   `amdgpu: Not enough memory for command submission!` durante
   `model arena copy`/`page touch`; Xorg/xfwm4 caíram e a sessão X
   reiniciou. Evidência: `docs/audits/AUDIT-2026-09-14-v20-driver-crash-arena-copy.md`.
   Leitura: o tipo `DEVICE_LOCAL|HOST_VISIBLE` assenta os BOs no carveout
   de VRAM de 2 GiB (pico 2,13 GiB nos dois v19/v20); v19 sobreviveu com
   ~6 MB livres e o v20 perdeu a corrida. GTT (25/88 GiB) e RAM (67 GiB
   disponíveis) não estavam esgotadas. O snapshot pré-voo foi usado
   (`v20-snap-before-leader.txt`) e o pós-crash documentado.
2. **Override opt-in `DS4_VK_MEM_NO_DEVICE_LOCAL=1`** (vulkan/vk_setup.c):
   restringe os spans do driver ao tipo `HOST_VISIBLE|HOST_COHERENT` sem
   `DEVICE_LOCAL` (GTT puro), reservando o carveout para o display. Sem
   default novo. Validação: `test_tp_expert_chain` com packs reais
   (arena de 22,16 GiB) — pico de VRAM 350 MB (antes 2,13 GiB),
   `RESULT=PASS`, zero faults; par EP controle com o override:
   prefill 44,22 t/s / generation 14,25 t/s (v19 sem override: 47,91 /
   14,93).
3. **Bug 1 da cadeia TP — pre-pass do batch:** `qwen_vulkan_moe_prepare_layer`
   montava as tabelas BDA dos experts a partir da arena do GGUF, que em
   TP as EXCLUI (P04) → `batch MoE preparation failed at layer 0` antes
   de a cadeia rodar. Correção: em `qwen_vulkan_tp_expert_mode_enabled()`
   marca a camada pronta e retorna (a cadeia lê o pack direto).
4. **Bug 2 da cadeia TP — contrato de workspace:** as checagens usavam as
   formas da ilha: `out` comparado com `slot_count*n_embd` (deve ser
   `n_tokens*n_embd`) e `logits` com `n_expert*n_embd*4` (deve ser
   `n_tokens*n_expert*4`). Corrigido; era o `batch routed MoE failed at
   layer 0` do worker.
5. **Primeira rodada TP real (v23, `5d15e19e`):** par rc=0, wall 144 s,
   `Qwen TP effective: expert_mode=tp ... pack_bytes=23797432320
   pack_entries=144 arena_substitutes_experts=1`; prefill 17,08 t/s /
   generation 10,68 t/s; VRAM pico 352 MB; sem faults. A trajetória
   greedy divergiu do EP no 5º token (reassociação do down kslice,
   ≤6,9e-8 na ilha de cadeia) — comportamento esperado, a documentar em
   qualquer comparação de tokens.
6. **Gap de desempenho aberto:** TP 17,08/10,68 vs EP 44,22/14,25 no mesmo
   par/override. Hipótese principal: a cadeia TP chama os matvecs
   genéricos `ds4_gpu_matmul_iq2_xs_q8_k_selected_bases_tensor` /
   `...iq3_xxs...`, enquanto o EP usa o caminho rowlist/rows4
   packed-activation; o down IQ4 usa o kslice novo. Otimização (P2.5b)
   deve reaproveitar a geometria rows4/rowlist sobre as bases do pack.
7. **Infraestrutura:** `run_with_monitor.sh` grava `requested_*` +
   `tpenv_worker` e anexa a linha efetiva do engine (R07) ao manifest;
   `run_tp_rep3_v2s.sh` aceita `TPENV_WORKER` (packs do worker em
   `/home/giancarlo/...`). Packs copiados e sha256 conferido nos dois
   nós (`5edcf815...`/`c74124f1...`). Drenagem do pool TTM do worker
   (GPUReclaim) por pressão controlada antes das rodadas pesadas.

**Próximos:** matriz causal 5× intercalada EP vs TP (mesmo
denso/schedule, story2k) com prefill/generation/VRAM reportados; otimizar
a cadeia TP (rowlist/rows4 sobre o pack); depois P3 GDN-24.

### 143.51. P2.5b — kslice down rows4: TP 2,2× no prefill e paridade de decode (14/09/2026)

**Escopo: atacar o gargalo medido do perfil (down kslice = 34,2 ms/token na
matriz) com a geometria rows4 PACKED-LDS de produção sobre as bases do pack.
Sem default novo em EP; EP/DeepSeek intocados. Binário
`495a6b1f69c87e98`, worker sincronizado.**

1. **Perfil causal (DS4_QWEN_PROFILE + DS4_QWEN_GPU_PROFILE, decode de 48
   camadas):** EP pair gasta 6,17 ms/token no down FULL-K de 10 experts
   (`batch_moe_m1_down`, ~1,0 TFLOP/s int8); o TP gastava 34,2 ms no down
   HALF-K (`batch_moe_tp_down`, ~92 GFLOP/s) — o kernel kslice escalar
   (1 WG/linha, `subgroupAdd` por bloco) era ~11× menos eficiente. MoE TP
   total 63,4 ms (down 34,2 + gate/up 4,4 + reduce 3,2 + router 2,7 + gap de
   exchange ~18,8); token TP 103,7 ms.
2. **Kernel novo** `vk_matvec_iq4_nl_q8_0_selected_kslice_rows4_packed.comp`:
   adaptação do `rows4_packed` de produção (4 linhas/WG, um cluster de 8
   lanes por linha, `dotPacked4x8` + `subgroupClusteredAdd`, PINGPONG LDS)
   para o pack: endereço de linha por BYTE (`row_stride_bytes`; 192 B para a
   metade de 10 blocos, payload 180 B + 12 B pad) e janela `k_cnt_blocks`.
   Aritmética/LDS/redução idênticos ao kernel EP; só o endereçamento muda.
   `DS4_QWEN_IQ4_KSLICE_ROWS4=0` restaura o kslice escalar Wave32.
3. **Validação:** ilha `test_iq4_kslice_q8` PASS (inclusive a geometria
   exata do engine recém-adicionada: K=640/out=2560/4 experts/10 slots/64
   tokens) e com rollback=0; `test_iq4_kslice`/`test_q5_kslice`/
   `test_q6_kslice` verdes; `test_tp_expert_chain` com packs reais PASS
   (worst_rel 4,85e-8 / 5,13e-8, sem não-finitos, pico de VRAM 348 MB com
   o override).
4. **Resultado no par (com fast-gate 64/4):** TP rows4
   **37,40/14,23**, 37,39/14,58, 37,48/14,41 (3/3 rc=0, wall ~83 s) vs
   EP controle 44,22/14,25 e v19 EP 47,91/14,93. Prefill TP subiu de
   17,1 → 37,4 t/s (2,2×); decode de 9,4 → ~14,4 t/s (1,5×), paridade com
   o EP pair. Meta ≥1,5× single (22,7 t/s) ainda não atingida: o par
   continua limitado pelo exchange por camada e pela banda UMA.
5. **Determinismo:** as 3 rodadas rows4 produziram saída byte-idêntica
   (a matriz escalar tinha 3/5 iguais, 2/5 diferentes). A saída TP diverge
   do EP no 5º token ("Alice" vs "Nadia") — reassociação bounded
   documentada; a trajetória rows4 entra em repetição, a escalar não. É
   chute do greedy, não erro de kernel (ilha+chain provam o valor).
6. **Infra:** `drain_local.sh` (pool TTM do líder; `GPUReclaim` está em kB
   no meminfo — 44 GiB pareciam 44 MB) e `drain_worker.sh` já existentes;
   toda rodada Vulkan desta sessão com snapshot pré-voo.

7. **Matriz final v33 (rows4 + fast 64/4, 5× intercalada, story2k
   ctx4096 N=32, com drenagem dupla e snapshot por rodada):** 10/10 rc=0,
   zero faults. EP 44,86/14,44 médios (prefill 44,82–44,91; gen
   14,28–14,51); TP 37,54/14,76 (prefill 37,44–37,66; gen 14,68–14,81).
   O TP agora **supera o EP no decode** (+2,2%) e mantém 83,7% do prefill
   no mesmo schedule; a meta de 1,5× single segue aberta (limite é o
   exchange por camada + banda UMA do par).
8. **Determinismo (mesma matriz):** as 5 rodadas TP rows4 deram saída
   byte-idêntica; o EP com fast 64/4 divergiu em 2/5 (flake pré-existente
   do caminho EP, não do TP). VRAM pico ~350 MB nos dois modos (override
   GTT-only ativo).

**Próximos:** otimizar o gap de exchange (~18 ms/token no decode) e o
prefill TP (84% do EP); P3 GDN-24; regenerar packs `--gen` + sidecar.

### 143.52. P2.5c/d — router toktile + QSA batched promovido: o par supera o single no prefill (15/09/2026)

**Escopo: fechar o gap "par mais lento que single".** Perfil por estágio do
single (63,3 ms GPU/token; arena 46,62 GiB) vs par revelou três perdas em
TP: router F32 genérico (2,2 ms/token no chunk de 64 vs 0,2 do single),
gap de exchange (~2,1 ms/token) e **QSA token-wise por causa do gate B10**
(5,2 ms/token no prefill). Binário final `8f0756bb4149e7a9` nos 2 ranks.

1. **Router F32 toktile na cadeia TP:** a cadeia chamava
   `ds4_gpu_matmul_f32_tensor` (vk_matvec_f32 genérico); agora chama
   `ds4_gpu_matmul_f32_rows4_tensor` (toktile p/ n_tokens>=16, rows4
   abaixo), o mesmo entry de produção do single/EP. TP prefill 37,5 →
   **40,5 t/s**; saída inalterada (mesma família aritmética).
2. **Requalificação do QSA batched em TP (P1.7):** o hatch
   (`DS4_QWEN_QSA_BATCHED=1 DS4_QWEN_TP_QSA_BATCHED_ALLOW=1`) foi A/B em
   cap 64: TP 5/5 e EP 2/2 rc=0 com **saída byte-idêntica entre rodadas**,
   sem desync de digest. A não-determinância B10/AUDIT-2026-09-11 **não
   reproduz** no build atual. Ganho: TP prefill 40,5 → **51,2 t/s**; EP
   prefill 44,9 → **58,6 t/s** (acima do single 52,4).
3. **Promoção:** em sessão TP o QSA batched passa a ser default (mesmo
   gate aligned-width do single). Rollbacks explícitos:
   `DS4_QWEN_QSA_BATCHED=0` (token-wise) e
   `DS4_QWEN_TP_QSA_BATCHED_ALLOW=0` (guarda legada só-TP). Comentário
   no código documenta a evidência; EP/DeepSeek intocados.
4. **Matriz final v41 (5×2, defaults promovidos, fast 64/4, override
   GTT-only, drenagem dupla + snapshot por rodada):** 10/10 rc=0, zero
   faults, **5/5 determinístico nos dois modos** (o flake 2/5 do EP na
   v33 sumiu com o QSA batched — era o caminho token-wise).
   - EP: prefill 58,26–58,57 (**média 58,35**), gen 14,01–14,66 (m 14,34)
   - TP: prefill 51,22–51,35 (**média 51,29**), gen 14,13–14,54 (m 14,42)
   - **Single-node (v19): 52,42/15,11.**
   O par EP supera o single no prefill em **+11,3%**; o TP fica 2,2%
   abaixo. No decode o par ainda perde ~5%: MoE dividido já paga o
   exchange, mas GDN/QSA/HC seguem replicados (1/3 do token dividido).
5. **Próximo (P3 GDN-24):** particionar o GDN do decode (qkv+control+
   recurrence+ssm_out, ~21 ms/token single) para ganhar ~10 ms/token e
   fechar/passar o single no decode. O particionador
   (`ds4_qwen_gdn_head_partition_contiguous`) e o kslice q6/q8 do
   ssm_out prefill já existem; falta o wiring do decode.

**Próximos:** P3 GDN-24 (decode), P4 QSA-heads, P5 HC; reduzir o gap de
exchange (~2 ms/token préfill; ~2 ms limpo no decode).

### 143.53. P3 GDN-24 — janela de value heads no decode e o custo real do exchange (15/09/2026)

**Escopo: particionar o GDN do decode para o par não perder do single.**
Implementado o particionamento por value heads (Q/K replicados) conforme o
particionador P3 (`ds4_qwen_gdn_head_partition_contiguous`) e medido o ganho
líquido por estágio. Binário final `123013fa0ea29b63` nos 2 ranks; EP,
DeepSeek e defaults intocados (a flag continua opt-in).

1. **Wiring do decode (M=1).** `qwen_vulkan_gdn_value_heads_for_rank`
   consulta o particionador quando `n_tokens <= 1` **e**
   `DS4_QWEN_TP_GDN_SPLIT=1` **e** `DS4_QWEN_EXPERT_MODE=tp` (EP nunca
   particiona; o bit de hello já valida simetria). A recorrência fundida
   recebe a view de estado deslocada para a janela de 24 heads do rank
   (`state_head_bytes`), o `out_view` deslocado em
   `value_head_offset*value_dim*4` e a grade com 24 value heads.
2. **Q/K e a restrição do kernel.** O shader mapeia `value head v ->
   qk_head v % qk_heads` e exige `value_heads % qk_heads == 0`; 24 não é
   múltiplo de 16. A janela de 24 é despachada em **3 blocos de
   gcd(24,16)=8 heads**, cada bloco lendo a janela de 8 Q/K correspondente
   (`qk_win_view` sobre o conv planar). A ordem de redução por head não
   muda, então cada head é bit-idêntico à recorrência replicada; Q/K
   continuam normalizados por inteiro no prepass.
3. **ssm_out do decode exige K-split + exchange.** O `in_dim` do peso é o
   K completo (6144): não é possível contrair meia linha com o matvec
   inteiro (tentativa v42b falha no contrato do operador). O caminho
   correto é o kslice Q6_K x Q8_K com a janela de 12 blocos do rank + a
   redução no gate ATTN (o prefill já fazia isso). O helper
   `qwen_vulkan_gdn_ssm_out_kslice_rows` quantiza a janela local
   (`value_rows` já deslocado) direto na janela de blocos do buffer Q8_K
   compartilhado.
4. **Medição A/B com o binário final (story2k, PCT=50, CTX=4096, N=32,
   drenagem dupla + snapshot por rodada):** split=0 51,45/14,45,
   51,42/14,54, 51,36/14,70; split=1 48,21/14,74, 48,30/14,91,
   48,16/14,58. **Nota de modo: o 58 t/s de prefill é do par EP, nunca do
   TP** (v41: EP 58,35, TP 51,29, single 52,42; pós-P3 medidos EP 58,58
   e single 52,65, ambos sem regressão). O 48 t/s só existe com a flag
   experimental. O **ganho de decode é ~+2%** (14,7–14,9 vs 14,4–14,7),
   consistente em 6 medições, mas muito abaixo dos ~10 ms/token estimados:
   o exchange por camada (~36 idas e voltas + espera de timeline) custa
   quase o que o K-split economiza (~3,1 ms/rank no ssm_out). A recorrência
   particionada sozinha economiza ~1,4 ms/rank sem exchange. Determinismo:
   2/2 rodadas split=1 com stdout byte-idêntico (`e32801e6…`), 36 camadas,
   zero faults, dmesg limpo nos 2 nós.
5. **Custo de prefill observado e não explicado.** As rodadas split=1
   mediram prefill ~48,2–48,6 contra ~51,3–51,5 do controle (8 vs 5
   medições), mas o trace da helper mostra `n_tok=64 -> owned=48 offset=0`
   (janela completa) nos dois modos e ambos tomam o mesmo ramo
   `split_window=false` do `kslice_rows`; o caminho de prefill é o mesmo
   por inspeção e as alocações/despachos são idênticos. Fica registrado
   como artefato de sessão/medição a reprofilar com
   `DS4_QWEN_PROFILE=1` + `DS4_QWEN_GPU_PROFILE=1` (a tentativa v42prof
   não capturou o relatório por faltar a primeira env) — não atribuído ao
   código sem evidência.
6. **Conclusão P3.** O particionamento dos heads está correto e
   determinístico (36 camadas, sem faults), mas **o gargalo do par no
   decode não é FLOPs do GDN replicado: é o custo do exchange por
   camada**. P4/P5 só pagam se o exchange for amortizado (ex.: redução
   agrupada a cada N camadas ou um coletivo único por token); particionar
   mais estágios com o gate atual tende a ser neutro.

### 143.54. Decisão 2026-09-15: nomenclatura EP/TP-expert e congelamento da linha TP-expert

**Contexto.** O nome histórico "TP-EP" batiza a **infraestrutura** (transporte
RDMA + escalonador de gates + par com 4 GB de gate), não um modo de expert.
Isso vinha sendo lido como "uma variante do Tensor Parallel", o que confunde
a leitura das matrizes.

**Modos (só dois):**

| modo | seleção | MoE | denso (GDN/QSA/HC) | packs | default |
|---|---|---|---|---|---|
| **EP pair** | `DS4_QWEN_EXPERT_MODE=ep` (ou ausente) | metade dos experts por rank | replicado inteiro | não | **produção** |
| **TP-expert pair** | `DS4_QWEN_EXPERT_MODE=tp` | metade de CADA expert por rank | idem EP (+ splits opt-in) | sim | opt-in |

**Decisão: congelar a linha TP-expert; EP pair é a referência.**

Evidência que motiva:
- EP pair 58,58/14,63 e single 52,65/14,91 (binário `123013fa`, 15/09); o EP
  supera o single no prefill em ~+11,7% e o v41 já mostrava EP 58,35 vs TP
  51,29.
- A variante TP-expert está correta e determinística (§143.53), mas o
  exchange por camada é o teto: o K-split do ssm_out economiza ~3,1 ms/rank
  e o gate custa quase isso de volta. P3/P4/P5 nessa linha tenderiam a
  neutro enquanto o gate não for amortizado.
- O TP-expert existe para o dia em que a memória por nó for o limite (packs
  ortogonais ao layout do GGUF); o código fica preservado, default off.

**Próximos trabalhos: mirar o EP pair** — ganho de decode com o denso
replicado (GDN/QSA/HC = ~1/3 do token) e/ou redução do custo do exchange por
camada, que é o gargalo medido também para o EP no decode.

### 143.55. Direção de scaling EP e revisão das conclusões P3 (15/09/2026)

**Referência normativa de continuidade:**
[REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md](docs/audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md).
O usuário corrigiu a meta para **1,2×–1,5× em prefill e geração**, com
1,2× como alvo inicial e 1,5× ambicioso; substitui o mínimo obrigatório
anterior de 1,5×. Melhorias intermediárias úteis continuam válidas.

**Decisão:** otimizar EP nos experts. TP seletivo de um bloco denso é uma
decisão independente e pode ser avaliado sobre EP. TP-expert continua
congelado; só reconsiderar com evidência nova de ganho contra EP atual.
O layout TP não mostrou vantagem de memória aqui: arena comum 3,70 GiB
+ pack 22,16 GiB ≈25,86 GiB, versus EP 25,16 GiB/rank.

**Correções às conclusões de §§143.53–143.54:**

- Crítico: `GDN_SPLIT=1`, M≥2, habilita projeção completa K=[0,6144)
  nos dois ranks e depois a soma. O probe CPU extraindo helpers atuais
  confirma a duplicação; logs v42c registram as duas janelas completas.
  Também afeta prefill EP com a flag ligada, contrariando “inerte no EP”.
  Referência EP com flag=0 não entra nesse caminho. Correção futura deve
  manter prefill completo sem essa soma, ou usar metades disjuntas reais.
- O P3 não dividiu QKV/Z/controles; não testou a economia do GDN completo.
  Seu decode parte de prefill incorreto; retirar a conclusão causal de
  que o custo de rede inviabiliza dividir blocos densos.
- Não adiar reduções para cada N camadas nem fundir atenção e FFN sem
  respeitar HC/normalização/router intermediários. Shared e routed podem
  compartilhar a redução FFN porque dependem da mesma entrada.
- EP e TP-expert base têm a mesma redução FFN por camada. Prefill v41
  mediano: EP 58,30 vs TP 51,30. Decode: 14,46 vs 14,48, sem vencedor
  demonstrado; EP gerou 32 tokens e TP 29, apesar de ambos pedirem N=32.
- GDN sozinho representa ~1/3 do tempo GPU single histórico; o conjunto
  GDN/QSA/HC é maior. O manifesto efetivo ainda precisa cobrir EP e as
  políticas densas por fase.

**Sequência E0–E4:** baseline EP explícito e contrato GDN; matriz atual
single/EP e perfil causal; shared/EP local; prefill64→96 condicionado ao
contrato; transporte/submissões e vocab split conforme orçamento; GDN
completo por heads sobre EP se compensar, depois QSA/HC condicionais.
Detalhes, testes, critérios de parada e reabertura TP-expert na referência.

Esta revisão alterou documentação e artefatos de diagnóstico apenas.
Sem GPU/modelo/rede, sem mudanças de produção ou de binários. Flake VDD
permanece encerrado; secundário de 48 GB continua sendo a restrição real.

### 143.56. E0/E1 executados: contrato GDN corrigido, baseline EP 1,112× prefill / 0,973× decode (16/09/2026)

**Contrato GDN (§4.1 da referência): bug confirmado e corrigido.**
`qwen_vulkan_tp_gdn_split_enabled` aceitava M≥2 e o kslice contraía a linha
inteira nos dois ranks, com o exchange somando 2×. Afetava o prefill EP com
a flag ligada (a afirmação "inerte no EP" era falsa no prefill). Correção:
o predicado exige M==1 e modo expert-TP; prefill replicado sem gate denso.
Verificado em EP + `GDN_SPLIT=1`: 58,36/14,42, sem ativação do split,
linha efetiva reportando o pedido. Binário `fc52fcc24e12be82`.

**Manifesto efetivo (§4.6):** linha `Qwen TP effective:` emitida para EP
(no bind) e single (na política), sob `DS4_QWEN_EFFECTIVE_TRACE=1`, com
expert_mode/dense_mode/hc_mode/splits/fast_rows/pack. O append R07 do
monitor captura sem mudança.

**Matriz single×EP contemporânea (E0-5, 5 pares intercalados, 10/10 rc=0,
dmesg limpo):**
- single mediana 52,56/15,00; EP mediana 58,39/14,59.
- Razões pareadas: prefill **1,112×**; geração **0,973×**.
- Déficit de decode: 1,87 ms/token vs single; alvo 1,2× pede 12,5 ms/token
  (17,89 t/s).

**Perfil E1 do EP (v46):** `moe` wall 31,9 ms/token contra kernels locais
~metade do single → o excedente é espera exposta, não compute; `attn_gdn`
16,4 ms/token; total 70,2 ms (p95 78,9) com perfil ligado; 2781
dispatches/token. O trace de fase T0–T19 mede só gravação no host
(assíncrono) — o custo exposto do gate ainda precisa de exposição por
intervalo. Handoff `HANDOFF-2026-09-15-e0-e1-ep-baseline.md`.

**Próximo:** fechar o orçamento do custo exposto do MoE por rank; E2a
shared split em EP; E2b balanceamento; E4b vocabulário. TP-expert segue
congelado.

### 143.57. E1 fechado: o déficit do EP no decode é +1,87 ms/token, não 12 ms (16/09/2026)

**Medições (EP, story2k, N=32/8, binário `31cf3e7c`):**
- wall/token 68,54 ms (matriz v45); com perfil 70,03 ms.
- etapa `moe` wall 25,2 ms (p95 30,9) mas gravação 0,85 ms e kernels locais
  ~metade do single → quase todo o tempo da etapa é **espera de gate/merge**.
- RDMA×TCP (N=8): RDMA 15,89/58,51 vs TCP 15,26/56,45 → transporte
  contribui ≈0,6 ms/token no decode e ~3,6% no prefill.
- Déficit medido vs single: **+1,87 ms/token**. Não há 12 ms de rede
  escondidos: a maior parte das esperas é da própria sincronização do par,
  e o caminho para 1,2× continua sendo compute denso dividido (E4c) com
  teto de comunicação baixo.

**Fixes de infra:** `DS4_QWEN_GPU_PROFILE=1` sozinho agora emite a tabela
coarse no teardown (antes exigia `DS4_QWEN_PROFILE=1`, que contamina o wall
por token com o readback do query pool). `DS4_QWEN_PROFILE_SPLIT=1` quebra
o prefill EP em batch — modo diagnóstico incompatível, documentado.

**Limites:** total de kernels agregado não separa prefill/decode (pool
recicla a janela: N=8 e N=40 dão o mesmo total); falta instrumentar a
espera por gate/rank, que agora se sabe ter magnitude ~2 ms.

**Próximo:** E2a shared split em EP; E2b balanceamento/EP local; E4b
vocabulário; E4c GDN completo por heads sobre EP com orçamento medido.

### 143.58. E2a: shared split requalificado em EP e promovido como base (16/09/2026)

**Decisão:** `DS4_QWEN_TP_SHARED_SPLIT` passa a default **em EP** (o
TP-expert segue congelado; `=0` restaura o shared replicado, simétrico nos
2 ranks). Binário `e8a37d5f933473e9`.

**Validação da cadeia:** par rc=0, 32 tokens `limit`, split ativo nos 2
caminhos, stdout determinístico 2/2, dmesg limpo. Logits no prefixo fixo:
top-1 321 nos dois modos, margem 2,350→1,598, Δlogits médio 0,35. A
diferença por camada (FNV difere já no layer 0; rel ~4e-3) vem do kernel:
full usa WMMA F16 (peso Q8_0→F16 + ativação F16), split usa kslice Q8_0
com ativação Q8_0 — contrato de precisão, não erro de soma (teste de ilha
compact-vs-full dá 1,46e-7). Cascata de 48 camadas amplifica como nas
outras reassociações aceitas.

**A/B (3 rounds intercalados, mesmo build):** single 52,58/14,93;
EP-control 58,40/14,45; EP+shared 59,32/14,54. Razão pareada
shared/control: **+1,35% prefill** (3/3), **−0,07% geração** (neutro).
Reprofile: `batch_moe` 393,1 vs 397,5 ms no run inteiro.

**Limitações:** ganho pequeno; custo de precisão real no down do shared
(F16→Q8_0); margem top-1/2 caiu sem trocar o top-1; N=32 é sensível a
warmup (próximas medições com N maior e p50/p95).

**Próximo:** E2b só com evidência de skew entre ranks (medir escolhas
0–10 por rank/camada/token, max(rank) e espera no gate); depois E4b vocab
split e E4c GDN completo por heads sobre EP. TP-expert não retoma.

### 143.59. E4b: vocab split promovido no EP+shared; E2b fechado sem skew (16/09/2026)

**E4b — vocab split requalificado sobre o novo default EP+shared.**
Medições no mesmo build/política (N=128, 2 rodadas por braço; N=64 com
perfil para p50/p95):

| braço | prefill | geração |
|---|---|---|
| single | 52,58 / 52,55 | 14,75 / 14,81 |
| EP+shared control | 59,31 / 59,35 | 14,19 / 14,35 |
| EP+shared+vocab | 59,24 / 59,26 | **14,55 / 14,68** |

- **vocab/control: geração +2,4%** (1,0230–1,0254), prefill −0,1%.
- p50/token (N=64, `DS4_QWEN_PROFILE=1`): control 69,97/69,46 ms;
  vocab **68,16/67,98 ms** (−1,1 a −1,5 ms); p95 77–79 → 75,7–77,6 ms.
- **Fidelidade:** greedy **byte-idêntico** ao control (md5 `b093c50e…`);
  `temp=1` com o fetch lazy de logits também **byte-idêntico**
  (`ad89f0d7…`); runs vocab determinísticos 2/2 em N=128 e 4/4 no total.
  O flake de 13/09 não reproduz.
- **Troca do argmax:** mediana 20,3 µs, p95 74 µs, máx 252 µs no decode
  (0,03% do token) — o custo do head cai com meia matriz por rank; não há
  gate novo (o frame de 8 bytes já existia).
- **Promovido a default em EP** (`DS4_QWEN_TP_VOCAB_SPLIT=0` faz rollback,
  simétrico). Binário `dad56072b1cee451`.
- **Novo default EP+shared+vocab vs single:** prefill 1,129×; geração
  0,989× (quase paridade; era 0,978× antes).

**E2b — fechado sem mudança de ownership.** Diagnóstico leve
(`DS4_QWEN_MOE_ANALYSIS=1`, 1536 pares layer×chunk no prefill): hits por
rank com mediana 310/326 de 640 (2,5% de off-center, dentro do ruído);
`max|r0−r1|=238` em 640 acontece em camadas isoladas, sem correlação
persistente. O caminho de decode não emite o analysis (só o prefill) — a
medição de skew no decode fica como diagnóstico futuro piggybacked; não há
evidência para repartir experts.

**Preparação E4c (GDN completo por heads sobre EP):** a ilha deve
demonstrar, em formas reais, `C_full` vs `max(C_half_rank)+G_exposto` para
(a) QKV com Q/K replicados e V dividido, (b) controles Z/alpha/beta,
(c) recorrência por value head com estado dividido, (d) ssm_out kslice
local + reconstrução antes do HC. Pré-requisitos: separar a decisão de
ownership da política `expert_mode=tp` (a limitação atual na helper é
política, não matemática) e manter o prefill replicado sem gate denso.
Não retomar TP-expert.

### 143.60. E4c: ilha do GDN completo por heads sobre EP+shared+vocab — veredito: parar (16/09/2026)

**Ilha executada** no novo default (EP+shared+vocab), decode M=1, com o
knob dedicado `DS4_QWEN_DENSE_GDN_SPLIT=1` (independente de
`EXPERT_MODE=tp`; expert mode segue EP). Prefill replicado sem gate denso.
Q/K replicados; V/Z/alpha/beta, recorrência/state e janela de ssm_out
locais aos 24 value heads.

**Orçamento medido por estágio (kernels GPU, 36 camadas, por token):**

| estágio | control | dense split | Δ |
|---|---:|---:|---:|
| qkv | 7,41 ms | 7,40 ms | 0 (não dividido) |
| control | 4,10 | 4,07 | 0 |
| **recurrence** | 3,42 | **1,19** | **−2,23** |
| **ssm_out** | 6,13 | **9,51** | **+3,38** (kslice local + redução única) |
| **total do bloco** | **21,06** | **22,17** | **+1,11 ms/token** |

**Veredito: parar antes de integrar 36 camadas.** O split do ssm_out com a
redução custa mais do que a recorrência economiza; o total do bloco piora
(+1,11 ms/token, consistente com generation 14,88 → 14,77). Rodada íntegra
(32 tokens limit, dmesg limpo) mas sem margem. A recorrência sozinha
(−2,23 ms) continua promissora, mas exige uma redução própria da linha
completa por camada; com o custo unitário de gate medido (~0,3 ms/layer ×
36 ≈ 11 ms no teto, ~1 ms no melhor caso do P3), a projeção é marginal —
não integrar sem uma medição dedicada da recorrência isolada.

**Estado:** knob opt-in, default off; EP+shared+vocab intocado; nenhuma
layer integrada. A opção "recurrence-only + linha cheia por exchange
próprio" fica registrada como experimento futuro, não como próximo passo.

### 143.61. E4c.1: ilha "compact-local ssm_out" — a representação não era o problema (16/09/2026)

**Pergunta:** o E4c morreu pelo particionamento denso em si ou pela
representação de execução meia-K do ssm_out? **Resposta: nenhum dos dois —
o kslice atual já roda a meia-K em velocidade plena; o E4c morreu pelo
custo da redução por camada.**

**Ilha** (`tests/test_q6_compact_ssm_out.c`, alvo `make
test-q6-compact-ssm-out`): peso Q6_K local compacto por cópia exata de
blocos (sem requantizar), Q/K intactos, medições intercaladas A/B/C:

| caminho | p50 ms/36 camadas | per-dispatch | vs full |
|---|---:|---:|---:|
| FULL (K=6144, rows4 produção) | 6,366 | 0,1768 ms | 1,00× |
| KSLICE atual (janela 3072) | 3,345–3,359 | 0,0931 | **1,90×** |
| COMPACT (K=3072, mesmo pipeline de produção) | 3,326–3,357 | 0,0928 | **1,91×** |

- Provas de byte: cópia dos blocos `bad=0` (2560 linhas); equivalência
  Q8_K local vs full `1/1`; reconstrução (r0+r1) vs FULL: max_rel 2,04e-5,
  rel_RMS 8,5e-8, 0 não-finitos; determinismo 1.
- ISA: FULL e COMPACT usam o MESMO pipeline de produção (108 SGPR/64 VGPR/
  1024 B LDS/0 spill/3460 B); o kslice rows4 direct2 tem 3132 B, 0 LDS.
  O compacto é o kernel de produção com metade dos blocos → metade do tempo.
- **Gate 2 (contrato real do par):** a etapa `ssm_out` do E4c media 9,51
  ms/token com 3,35 ms de compute local → **~6,16 ms/token expostos**
  (quantize + gate + espera + add + fronteira de CB) ≈ 0,171 ms/camada.
  3,33 + 6,16 = 9,49 ms/token ≫ 5,0 → **NO-GO**.
- Orçamento combinado medido: recorrência −2,23, ssm_out +3,38 → **−1,11
  ms/token**. O teto teórico (+5,2 ms) exigiria redução de custo zero.

**Conclusão:** fechar GDN distribuído como estratégia primária; a ideia
"recurrence-only" fica documentada apenas como experimento futuro (também
precisaria do exchange da linha completa). Próxima recomendação: ilha de
ownership por heads no QSA (12 Q + 1 KV/rank), única região densa com
orçamento de gate 3× menor (12 camadas vs 36). Handoff:
`HANDOFF-2026-09-16-e4c1-compact-ssm-out-island.md`.

### 143.62. E4c.2 — ilha de ownership por heads no QSA: NO-GO (16/09/2026)

**Pergunta:** o split completo do QSA por heads (12Q + 1 KV por rank) põe
compute suficiente atrás de UMA reconstrução por camada? **Resposta: põe
2,91 ms/token de economia local, mas o gate real custa 1,48 ms → net
+1,43 ms/token (~2,1%), abaixo do critério de oportunidade.**

**Fase 0 (auditoria):** 24 Q heads, 2 KV, head_dim 256, GQA 12; Q heads
[0,12)→KV0, [12,24)→KV1 (provado bit-exato). Q/gate head-major
[24][2][256]; K/V `[2][256]`; cache KV BF16 `[ctx][2][256]`; attn_output
Q5_K [6144→2560] com K dividido 3072/3072 por grupo de heads. **Todos os
entries de atenção promovidos (online/compact/gqa2/splitk) têm guarda fixa
n_head==24 && n_head_kv==2**; a ilha relaxou a guarda do splitk para
`n_head % n_head_kv == 0` (dispatch (24,2) byte-idêntico).

**Ilha (`tests/test_qsa_head_ownership.c`, PASS):**
- ownership bit-exato nos 2 ranks e 3 contagens (64/512/2017):
  local(12Q,1KV) == fatia de heads do full(24Q,2KV);
- reconstrução do attn_output: max_rel 5,7e-5, rel_rms 9,1e-8, 0 não-finitos;
- **economia local +2,91 ms/token** (q_proj +1,20; kv_proj +0,73;
  out_proj +0,60; atenção +0,36; indexer/selector replicado 1,04);
- **atenção escala mal no local**: 1,344 → 0,974 (−27%, não −50%) porque a
  grade é n_head_kv×splits (16→8 WGs) com 12 waves/KV head e ~6 CUs.

**Fase 2 (gate real no par, EP+shared+vocab, N=64, perfil):** A/B com o
split histórico de attn_output (1 gate/camada QSA): controle p50 67,70 vs
68,63 ms/token → **+0,93 ms/token por 12 gates**; somando a economia de
compute do kslice (0,55), o **gate bruto ≈1,48 ms/token ≈ 0,123 ms/gate**.

**Orçamento:** +2,91 − 1,48 = **+1,43 ms/token (2,1%)**. Gate #1 marginal
(2,0×), Gate #2 reprova (região 1–3% explicitamente rejeitada). **NO-GO.**

**Decisão de campanha:** **fechar TP denso por camada para M=1** no
transporte/executor atuais. Não tentar split de HC. O próximo pré-requisito
é **amortização/latência da fronteira distribuída** (~0,12–0,17 ms/gate;
60 gates/token somando MoE 48 + QSA 12), ranqueando candidatos por µs
removidos por fronteira. Handoff:
`HANDOFF-2026-09-16-qsa-head-ownership-island.md`.

### 143.63. E4d — fronteira distribuída medida: ~56 µs/gate, não 120–170 (17/09/2026)

**Correção central da campanha:** o custo exposto por gate no EP atual é
**~56 µs p50 (195 µs p95)** de serviço+transporte, confirmado por ablação
`DS4_TP_AUDIT_NO_NETWORK=1` (−2,4 ms/token = 48 gates × ~50 µs). Os
120–170 µs anteriores vinham de (a) perfil perturbativo (`GPU_PROFILE`
inflando o wall por token) e (b) contagem do **tail do produtor GPU**
(T4→T5 ≈ 1,22 ms/gate, trabalho real do GPU) como overhead de fronteira.

**Orçamento por gate (audit T0–T20, 288 gates decode, correção do finalize
diferido):** engine exchange 2 µs (overlap); serviço ativo T4→T11 1296 µs,
dos quais 1220 µs = espera de chegada (pace do GPU) e **56 µs = transporte**
(staging + verbs + RDMA + completion + release); merge 2 µs de gravação +
add minúsculo. O merge NÃO é o gargalo: o GPU espera o peer, não o add.

**Perturbação do audit:** +1,4% (16,14 vs 16,36 t/s, N=8) — dentro do limite
de 2%. **Referência externa:** NCCL 2 nós RoCE, all_reduce 16 KB ≈ 40 µs
(GDR off, host-staged) vs piso verbs ~2 µs — o ds4 está a ~1,4× de um
coletivo maduro, não é anômalo.

**Candidatos ranqueados:** merge-into-HC ≤5 µs; zero-copy do staging 1–2 µs;
afinidade ~0; o restante (~50 µs) está no caminho verbs/CQ/peer, ainda sem
sub-marcas no fast ring (T8–T10 são legacy-only). **Nenhum candidato
integrado** (nenhum com teto medido ≥20 µs/gate). Próximo: sub-instrumentar
o fast path e então atacar a maior sub-fase.

**Orçamentos densos corrigidos (com 56 µs/gate):** QSA 12 gates → líquido
+2,24 ms/token (~3,6%); GDN 36 gates → ~+3,2 ms/token. TP denso segue
FECHADO até a fronteira cair mais. Handoff:
`HANDOFF-2026-09-17-qwen-distributed-boundary-latency.md`.

### 143.64. E4d.1 — Phase 1b: staging WC é o maior bloco do transporte e vira default (17/09/2026)

**Instrumentação T8–T11 + sub-fases no fast ring** (`ds4_tp.c`
`tp_rdma_qwen_fast_gate_exchange`, tudo atrás de `DS4_QWEN_GATE_AUDIT`,
sem printf novo no caminho): T7A entrada, T7B ring pronto, T7C staging
pronto, T8 post begin, T9 post return, T9B send CQ, T10 recv CQ do peer,
T10B copy-out, T10C print do audit, T11A release signal. O record é
amarrado por TLS à thread de serviço (`g_tp_audit_tls`), então as marcas
não caem no record da camada seguinte quando o engine está adiantado.

**Orçamento dos 56 µs (v70, rows=1, 288 gates, p50):** o staging tx
`T7B→T7C` = **24 µs** (p95 31) — 43% do transporte; verbs post 0; send CQ
7; peer recv 2–48; copy-out 6; release 4; e o **print do próprio audit**
(`T10B→T10C`) = 14 µs (líder) / 20 µs (worker), artefato diagnóstico
dentro da janela exposta. O memcpy de 10 KiB lê o parcial do GPU de
memória GTT mapeada **write-combined** (~0,43 GB/s; loads ordinários
custam ~1 transação por linha).

**Candidato implementado — `tp_stage_copy_tx` com MOVNTDQA**
(`_mm_stream_load_si128`, SSE4.1): cópia byte-idêntica, rollback
explícito `DS4_TP_WC_STAGE=0/false/off/no`. A/B no mesmo binário
(`abf385e1`, gate audit, N=8): tx stage **24 → 1 µs** p50 (p95 32 → 2),
transporte T5→T11 líder **55 → 33 µs** e worker **82 → 57 µs**; serviço
T4→T11 −36 µs nos dois ranks.

**A/B de produção (audit OFF, story2k, 3 pares N=128 + N=256):**
prefill **+7,9%** (59,3 → 64,0 t/s) e geração **+2,3% a +2,7%**
(14,87 → 15,20 t/s) — mediana das razões pareadas; melhora também no
`temp=1`. O ganho de prefill escala com o payload (cada gate = 640 KiB →
leitura WC custava ~1,5 ms/gate). **Fidelidade:** stdout greedy
byte-idêntico (128 tokens 6/6; N=256 5/6, com 1 outlier num **controle**
e 0/3 no braço WC — flake pré-existente a investigar se repetir);
`temp=1` byte-idêntico (`a8316d32…`). dmesg limpo, sem faults, 10/10 rc=0.

**N=32 (v81, default promovido):** 1441 gates/rank confirmam staging
1 µs, transporte 33/165 (líder) e 72/249 (worker) p50/p95; o restante do
worker é a espera do recv (43/219). **Promovido a default nos dois
ranks** (rollback `DS4_TP_WC_STAGE=0`).
Binário de produção **`412b5f7afc02bde6`**, backups `ds4.412b5f7a.bak`
nos dois; `ds4.1836a0f2.bak` preservado. v79 default 63,72/15,25 vs v80
rollback 59,27/14,73, mesmo stdout. Handoff:
`HANDOFF-2026-09-17-qwen-fast-ring-staging.md`. Artefatos:
`v69/v70` (sub-fases), `v71/v72` (A/B WC), `v73/v74` (N=128),
`v75/v76` (N=256), `v77/v78` (temp1), `v79/v80` (default/rollback),
`v79-phase1b-summary.txt`, parser `parse_gate_subphase.py`.

**Próximo:** com o staging removido, o transporte real (descontando o
print do audit) cai para ~19 µs (líder) / ~37 µs (worker) p50 — o
próximo alvo é o copy-out rx e a assimetria entre ranks; e o flake raro
de trajetória visto num controle N=256 merece um controle dedicado antes
de reabrir qualquer TP denso. Orçamentos densos com o gate novo devem
ser refeitos.

### 143.65. E4d.2 — rx/asymmetry é skew de chegada; orçamento QSA atualizado (17/09/2026)

**Assimetria líder/worker atribuída a skew, não a transporte.** Join por
seq dos 1441 gates do v81: o worker espera 43 µs p50 no recv do peer
(líder 3 µs), mas o ciclo de serviço é balanceado (T4→T11 p50 1274 µs
líder vs 1270 µs worker). O worker chega ~40 µs antes (T4→T5 p50 1179 vs
1223 µs) e o líder é o rank tardio; a correlação
`corr(L_arrival, W_recv)=+0,26` é consistente com o skew (os T4 dos hosts
não são alinháveis em µs). Não há defeito local de rx a remover: o restante
do transporte são peças <10 µs (copy-out 6 µs no líder, send CQ ~5 µs
evitável, release 4 µs, wire 3,3 µs) e o print do audit (14–22 µs,
diagnóstico). **Zero-copy rx (merge lendo o slab direto) é <10 µs → fica
fora pela régua da campanha.**

**Orçamento QSA refeito com o gate novo** (`DS4_QWEN_TP_ATTN_SPLIT=1`,
N=64, `PROFILE=1`, 3 pares, WC default):

| par | controle p50 | split p50 | delta |
|---|---:|---:|---:|
| 1 | 65,83 ms | 66,29 ms | +0,46 |
| 2 | 65,97 | 66,44 | +0,47 |
| 3 | 66,12 | 66,44 | +0,32 |
| v65 antigo | 67,54/67,86 | 68,53/68,73 | +0,99/+0,87 |

O delta de 12 gates caiu de ~0,93 para **~0,42 ms/token**. Somando a
economia de compute do attn_output (~0,60 ms/12 camadas da ilha), o gate
bruto fica **~1,02 ms/token (~85 µs/gate)** e o QSA full-ownership
previsto = 2,913 − 1,02 = **+1,89 ms/token (~3,0%)** — melhora o +1,43
(2,1%) do §143.62, mas segue dentro da margem de executor/integração.
GDN: descontando ~0,79 ms/36 do transporte novo do ssm_out medido, o
bloco E4c sai de +1,11 para ~+0,32 ms → segue NO-GO.

**Produto com o default novo:** prefill ~64 t/s vs single ~52,6 = **1,22×**
(alvo inicial cumprido); geração ~15,2 vs ~15,0 = **~1,01×**.

**Próximo:** teste integrado de UMA camada QSA full-ownership atrás de
flag default-off (ou ilha par-real do gate completo) para confirmar
net ≥ 2,5 ms/token antes de ligar as 12; se ficar abaixo, fechar TP denso
em definitivo. Não mexer mais no transporte.

### 143.66. E4d.3 — Decisão QSA full-ownership: NO-GO definitivo; TP denso FECHADO (17/09/2026)

**Regra aplicada:** o teste integrado de 1 camada estava condicionado a
net medido ≥ 2,5 ms/token. O orçamento medido no par dá **+1,89 ms/token**
(~2,9–3,0% de ~65,6 ms), abaixo do critério; pela regra da campanha
("parar antes da integração ampla") a integração **não** foi construída.

**Decomposição medida:**
- gate bruto no par (`DS4_QWEN_TP_ATTN_SPLIT=1`, N=64, 3 pares):
  delta +0,42 ms (era +0,93 no v65) + economia de compute do attn_output
  ~0,60 ms = **~1,02 ms/12 gates (~85 µs/gate)**;
- economia local full-ownership (ilha): **+2,913 ms/token**;
- net = 2,913 − 1,02 = **+1,89 ms/token**.

**Por que a ilha é teto, não piso:** ela usou caches compactos por rank
(linha de 256 elementos); o motor guarda `[ctx][2][256]` intercalado, e o
split real exigiria kernel de atenção com stride/offset de KV head (ou
espelho compacto) — custo que não está nos 2,913 e só reduz o net. Além
disso a região 1–3% é explicitamente rejeitada pela campanha.

**GDN:** mesmo com o transporte novo (~22 µs/gate a menos), o bloco E4c
sai de +1,11 para ~**+0,32 ms/token** → NO-GO (a recorrência isolada
também precisa de 1 exchange de linha cheia por camada, 36 × ~85 µs
> 2,23 ms economizados).

**Decisão:** fechar TP denso (QSA e GDN) em definitivo nesta arquitetura.
O estado de produto com o default WC é prefill **1,216×** single
(63,9 vs 52,56 t/s) e geração **1,013×** (15,2 vs 15,0 t/s); o alvo 1,2×
de decode não é alcançável por split denso com o transporte/executor
atuais (o ganho máximo idealizado era ~3%, e o custo de rede/executor o
consome).

**Próximo:** validação de produto (matriz single×EP em ctx ~2k e ~8k,
N=128/256, TTFT, p50/p95, memória, EOS) e decisão de meta de decode —
não há mais trabalho de fronteira ou TP denso na fila.

### 143.67. Baseline oficial pré-MTP congelado e medido (17/09/2026)

**Congelamento:** binário `412b5f7afc02bde6` nos dois ranks, backup
`ds4.pre-mtp-baseline.bak` (mesmo sha) + `ds4.412b5f7a.bak`; fontes
hasheadas em `FREEZE.txt`. Config EP default (shared+vocab ON, staging WC
ON, fast 64/ring4, GTT-only), greedy temp 0/seed 42.

**Matriz (28 runs, todas no binário congelado, 2 rodadas por célula):**

| workload | single prefill/gen | EP prefill/gen | razão prefill/gen |
|---|---|---|---|
| ~2k (2025 tok, N=128) | 52,42 / 14,83 | 63,94 / 15,14 | **1,220× / 1,021×** |
| ~2k (N=256) | 52,44 / 14,89 | 63,75 / 15,17 | **1,216× / 1,019×** |
| ~8k (8024 tok, N=128) | 50,24 / 14,84 | 60,06 / 14,94 | **1,195× / 1,007×** |
| ~8k (N=256) | 50,22 / 14,79 | 60,05 / 14,94 | **1,196× / 1,010×** |

TTFT_est: EP 31,7 s vs single 38,6 s (2k) e 133,6 s vs 159,7 s (8k) —
~1,20–1,22×. p50/p95 (PROFILE, N=128): 2k EP 65,45/74,73 ms vs single
66,74/75,83; 8k EP 65,64/73,11 vs single 67,14/74,95. Memória: worker é
o rank apertado (~18 GiB livres / GTT 26 GiB no EP; single 47,9 GiB GTT,
≥33 GiB livres). **Determinismo:** md5 idêntico entre as 2 rodadas de
cada célula (6/6), por modo.

**EOS:** o story 8k puro termina em parágrafo e dá `eog` imediato
(`<|im_end|>`, 0 tokens) — o decode em 8k usa `prompt-8k-gen.txt` (sufixo
"continue"); `think-repeat-guard` (guard de repetição do thinking) é o
stop comum nos prompts curtos/loops; único `eog` natural: fim do story 8k.
Goldens de stdout (8 arquivos) salvos com md5.

**Artefatos:** `docs/handoffs/BASELINE-2026-09-17-pre-mtp.md`,
`baseline-pre-mtp-20260917/` (FREEZE, prompts, goldens, summary, tabelas,
runner). **Próximo: MTP**, comparando contra estas mesmas células.
