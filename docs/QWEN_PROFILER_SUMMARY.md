# Resumo da implementação — Profiler Qwen Vulkan (8700G)

> **Objetivo do pedido:** entender por que `Qwen3.8-Flash-Next` Vulkan faz 2–2,5 t/s na 8700G + 96 GB DDR5-8000 quando o teto seria ~10×, elaborando um profiler cirúrgico e avaliando se a telemetria/microbench de DeepSeek serve para Qwen. **DeepSeek mantido intacto.**
>
> **Data:** 2026-09-02 · **Máquina de validação:** Radeon 780M (RADV PHOENIX, 12 CU, Wave32, DDR5-8000, ~108 GB/s READ / ~96 GB/s COPY no rebuild final), driver Mesa, LLC 96 GB.

## Atualização pós-execução (01/09/2026)

A primeira leva GFX1103 foi compilada e executada no modelo real de 73,45 GiB
em `/home/terminator/ai_models/Qwen3.8-Flash-Next/`. O smoke terminou com
`exit 0`, quatro tokens gerados e `prefill: 3,16 t/s, generation: 4,77 t/s`
com profiler/timestamps ativos. O log é
`/tmp/qwen-real-dp4-20260901.log` (SHA-256
`6a76d562dceebc7ff01f5b434363009fd782fc769da55d6518ca28d6a8f0d873`).

O A/B limpo inicial (`ctx=32`, `Hello`, `n=8`, sem profiler/timestamps)
terminou com `exit 0`, oito tokens e `generation: 4,25 t/s`. Após promover
Q5 rows4 também para as chamadas de um token, o smoke intermediário repetiu
`exit 0`, a mesma sequência (`I have a problem with the`), `prefill: 5,07
t/s` e `generation: 7,57 t/s` (antes do Q6 F32 rows4). Log:
`/tmp/qwen-final-clean-20260901.log`, SHA-256
`40a7f02a778121178f3c7ab3217862df051e01d9286c3d2be89759e4a1a171a8`.

O perfil GPU steady-state atribuiu 54,0% a GDN (`138,8 ms/token`), 23,3% ao
MoE (`59,8 ms`), 16,1% à QSA (`41,4 ms`), 4,6% ao HC, 1,7% aos logits Q4_K
(`4,5 ms`) e 0,3% ao restante. Foram contados 2.218 dispatches e 2.062
barreiras após o primeiro token; o executor residente selecionou os shaders
`dp4_rows4`/selected-rows4 para Q4, IQ2, IQ3 e IQ4, sem `DEVICE_LOST`, GPUVM
fault ou fallback. A arena tocou os dois chunks e Btrfs/GTT não impediu a
carga.

O resultado foi cerca de 2,3× melhor que o perfil anterior instrumentado
(2,10 t/s). Depois, o router top-10 serial foi substituído pela redução
paralela Wave32 descrita abaixo; o smoke padrão recompilado chegou a `9,50
tok/s` de generation, mantendo a mesma saída. Os próximos alvos documentados
no plano são GDN tiled, ROWLIST expert-major do MoE e logits tiled/fusão;
WMMA/cooperative matrix fica para prefill com `N>=16/32`, onde há reuso de
peso suficiente para amortizar o tráfego.

### A/B de prefill e promoção do Q5 rows4 (01/09/2026)

O mesmo prompt de 446 tokens foi executado em `ctx=512`, seed 42 e `n=1`.
Sem ROWLIST, o prefill foi `4,21 tok/s`; com
`DS4_QWEN_VULKAN_MOE_ROWLISTS=1`, caiu para `2,89 tok/s`. No lote estável de
quatro tokens, o MoE passou de `97,12` para `312,07 ms`, enquanto GDN ficou
praticamente igual (`277,18`/`277,17 ms`). A conclusão é manter ROWLIST
experimental e desligado por padrão: a geometria expert-major atual não é
adequada para a Wave32 da 780M.

O mesmo A/B com `DS4_QWEN_VULKAN_Q5_ROWS4=1` mediu `8,54 tok/s`. A variante
rows4 reduziu GDN de `277,18` para `103,46 ms` e o kernel Q5 GDN de `198,43`
para `24,76 ms`; QSA caiu de `103,92` para `36,60 ms`. Como o ganho ocorre
em decode e prefill, inclusive nas projeções QSA que chegam como chamadas de
um token. O escape `DS4_QWEN_VULKAN_Q5_ROWS4=0` preserva o caminho escalar para
diagnóstico.

Logs A/B: `/tmp/qwen-norowlist-prefill-profile-20260901.log`
(`a10d5b41880b3f9023f18764ce4354de03d87aeee7f1976088bf4718fbeaede5`),
`/tmp/qwen-rowlist-prefill-profile-20260901.log`
(`7c132657f9d831ce81af0a99a709f9bc09b1e937a35e6a84b1f63f8cca6c4498`) e
`/tmp/qwen-q5rows4-prefill-profile-20260901.log`
(`fdb7c2ade77c0d21e71f3852ef6c72c578f9a8dfaa0ddb30c9cf99ab5a38308e`).

O smoke intermediário sem a variável, ainda com o limiar antigo
`n_tokens>=2`, mediu `4,23 t/s`; ele foi supersedido pelo smoke final após a
promoção também para chamadas de um token, descrito acima.

### Q6 F32 rows4: ativação compartilhada no GFX1103 (01/09/2026)

Foi adicionado `vk_matvec_q6_k_rows4.comp`: quatro clusters de oito lanes em
Wave32 carregam cada bloco F32 de 256 valores uma única vez em LDS e o
reutilizam para quatro linhas Q6. O gate `DS4_VK_QWEN_Q6_ONLY=1` passou
`12 checks, 0 failures`. No decode instrumentado, o kernel caiu de `1,88` para
`1,54 ms` e a geração de `8,23` para `8,71 tok/s`; no prefill de 446 tokens,
GDN caiu de `204,72` para `172,42 ms` no primeiro lote e de `103,49` para
`87,48 ms` no lote final, com prefill `8,54` → `9,19 tok/s`. O smoke limpo
confirmou a mesma saída (`I have a problem with the`), `7,70` → `8,03–8,06
tok/s` (`8,06` no rebuild final) e `exit 0` nos dois lados. A variante é automática quando há clustered
subgroup; `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0` restaura o fallback.

Logs: `/tmp/qwen-q6f32-baseline-profile-20260901.log`
(`c848f32ea2b5754c21dce6e2f504cf05e1eb647e67b91e6ce21d79b05975737b`),
`/tmp/qwen-q6f32-rows4-profile-20260901.log`
(`ca1179ece37fe053d7000d5764fa86638f95da990c21b148e05b8e1df7515714`),
`/tmp/qwen-q6f32-baseline-prefill-profile-20260901.log`
(`de23ae096e2f8e56b8a14bba3c8c79055649d401afbf32758177c2861d3a14a8`),
`/tmp/qwen-q6f32-rows4-prefill-profile-20260901.log`
(`58fbf22e2bb3c2e54d3b3ba467c1d8fbe907bae69983eb397eba1a7df725deec`),
`/tmp/qwen-q6f32-baseline-clean-20260901.log`
(`bd3f9e388e6939076e55a91b99907eabc7db8b1ea5243f12e71083eaabd1db02`), e
`/tmp/qwen-q6f32-rows4-clean-20260901.log`
(`b1fce70c3a3e54177d8421bf902a87f7cea70799ff29a6aa25e06adc2462c93f`).

O microbench posterior ao estresse passou com `exit 0` e ganhou fixtures
explícitos de Q6 F32 rows4 (`N=1/4`): READ `110,0 GB/s`, COPY `96,2 GB/s`,
Q6 F32 `0,115/0,262 ms`, Q4 output `4,534 ms / 78,9 GB/s`, IQ2 `0,235 ms /
20,2 GB/s` e IQ4 `0,385 ms / 23,9 GB/s`. Log final:
`/tmp/qwen-microbench-q6f32-f32fixture-20260901.log`
(`f77e9c9013835fc51471ba96b3556552d8b0d54ad9f83dc6a40c45f5534e4d7b`). A
execução anterior sem o fixture F32 está em
`/tmp/qwen-microbench-q6f32-rows4-20260901.log`
(`b47f256affff163bccfcd7133a90ff8400888681890cfbf380d62cf02e8b15ff`).

Rebuild final dos executáveis e shaders repetiu o harness sem erro: READ
`108,2 GB/s`, COPY `96,2 GB/s`, Q6 F32 rows4 `0,116/0,255 ms` (`N=1/4`),
Q6×Q8_K `0,065 ms`, Q4 output `4,534 ms`, IQ2 `0,234 ms` e IQ4 `0,384 ms`.
Log `/tmp/qwen-microbench-final-rebuild-20260901.log`
(`c558e9833ae14a5de88ca95fda9f6686d98452f6d12e1982e335994a0fafdda8`).

Com `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0`, o mesmo fixture marcou `0,136/0,381 ms`
em `N=1/4` (versus `0,115/0,262 ms`), log
`/tmp/qwen-microbench-q6f32-f32fixture-fallback-20260901.log`
(`ffcde03d133b1de33b975c486ccce266e8c8dd5efc66ecfc742b984a2e7b70ee`).

### Router top-10 paralelo em Wave32 (01/09/2026)

O shader `vk_qwen_router_select_parallel.comp` removeu o scan serial do
lane 0. As 512 pontuações são carregadas uma vez em LDS; cada uma das 16
waves calcula seu máximo/candidato com `subgroupMax`/`subgroupMin`, e apenas o
lane 0 faz a redução dos 16 vencedores e o epílogo softmax. Assim, a decisão
top-10 continua determinística (empate pelo menor id) sem readback ou matriz
temporária global. WMMA não é aplicável aqui: o decode é uma redução de
512→10, não um GEMM com reuso suficiente para amortizar a carga da matriz.

Os gates dedicados passaram `71 checks, 0 failures` (top-10) e `72 checks, 0
failures` (fixture de 512 experts, incluindo empates). No modelo real, o
router caiu de `20,41` para `0,35 ms/token` (~58×), o MoE total de `59,70` para
`39,54 ms` e a geração instrumentada de `8,74` para `9,90 tok/s`. A repetição
sem profiler confirmou `8,11` → `9,42 tok/s`; as repetições do binário final
automático ficaram em `9,30–9,50 tok/s`, sempre com `exit 0` e a sequência
`I have a problem with the`.
O caminho é automático quando o pipeline reporta Wave32;
`DS4_QWEN_VULKAN_ROUTER_PARALLEL=0` restaura o shader escalar para diagnóstico.

Logs A/B: `/tmp/qwen-router-scalar-profile-20260901.log`
(`5c2743b12a48ba3bd06cf84d3bc62b489506cfe4aad364827fbfc0b5ecbf6fb3`),
`/tmp/qwen-router-parallel-profile-20260901.log`
(`bd4db61c99d7f0cda7b7c7c15b6cf996821a1557647bad169dcc007041e44748`),
`/tmp/qwen-router-scalar-clean-20260901.log`
(`7969a9e7acf6eb004b652345c18fb56f2d6b4d77a22e8e492a27326b6c324a3f`),
`/tmp/qwen-router-parallel-clean-20260901.log`
(`6ec1494c0bf0a32ed2acf1434fb39aabfece764be567141e285118d273520df1`) e
`/tmp/qwen-final-routerparallel-clean-20260901.log`
(`3e1b9e4b12ada4113a082fdcccb52763d6fb3d9fa47ca1bbe3a13c658f7e643a`).

Confirmação do smoke no binário recompilado:
`/tmp/qwen-final-q6rows4-clean-20260901.log`
(`7fabbae99ede326a5ffef967f75348b702b31de4767b9058c742a3e96e07af79`),
`8,06 tok/s`, `exit 0`.

O experimento prefill-only `DS4_QWEN_VULKAN_GDN_Q6_Q8=1`, com Q5 rows4 já
automático, terminou com `8,65 tok/s`; o lote final teve GDN `100,50 ms` e MoE
`96,95 ms`. Apenas duas projeções usaram Q6×Q8_K (`1,11 ms` no total), então o
ganho sobre Q6 F32 foi pequeno e o seletor continua opt-in até fechar paridade
de token. Log: `/tmp/qwen-q6q8-prefill-final-20260901.log`
(`c83c52fb432c3a69b0290a1a67e56903c11bbb418e5576eadcd0c3bf8d683f8c`).

### Q6×Q8_K no `ssm_out` GDN (experimento opt-in, 01/09/2026)

O perfil mostrou que as 36 projeções `ssm_out` Q6 F32 ainda consumiam
`22,8 ms/token` (`38 × 600 us`). Foi adicionado um buffer Q8_K separado para o
vetor recorrente de 6144 elementos (não pode aliasar o buffer regular de 2560)
e a flag `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=1`. Ela quantiza cada ativação uma
vez, reduz o armazenamento da ativação de 24 KiB para ~7 KiB e usa o dot
inteiro Q6×Q8_K; não usa WMMA, pois decode continua sendo `N=1`.

No A/B instrumentado, o kernel caiu para `8,04 ms/token` (`36 × 223 us`), o
estágio GDN de `44,1` para `30,9 ms` e generation de `9,90` para `10,90
tok/s`. O smoke limpo manteve exatamente `I have a problem with the`, sem
`DEVICE_LOST`, e marcou `generation: 10,55 tok/s` (`prefill: 6,39 tok/s`). A
flag permanece desligada por padrão: a quantização nessa fronteira pode
alterar o fluxo em prompts diferentes e ainda requer uma suíte numérica/NLL
mais ampla antes da promoção.

Logs: `/tmp/qwen-gdn-q6q8-output-profile-20260901.log`
(`8c77fa2eb8634b6d0741ea9b584ec17fded596a1159624b7508f5e3fb6051033`) e
`/tmp/qwen-gdn-q6q8-output-clean-20260901.log`
(`9d41ce8160b36b05710c6b1f90ac3d0a3f27c4f08f77c7aa00cfb4c751288f72`). A
confirmação no binário recompilado repetiu a mesma sequência em `10,55 tok/s`:
`/tmp/qwen-gdn-q6q8-output-clean-rebuild-20260901.log`
(`03e8e100f968bec009194519e9413049fe6ea18e4d900cafcc26d9ad8228fd58`).

O caminho padrão, sem `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT`, também foi repetido
após o rebuild: `prefill 6,04 t/s`, `generation 9,30 t/s`, `exit 0` e a mesma
sequência curta. Log `/tmp/qwen-default-after-q6q8-output-20260901.log`
(`6dcab54f85e0a9eb3eb60edbb01de771e56c7ed4c462affaa064ebade6131166`).
Uma segunda execução após a recompilação final confirmou o caminho padrão sem
qualquer mensagem da variante experimental: `prefill 5,58 t/s`, `generation
9,58 t/s`, `exit 0`, mesma sequência. Log
`/tmp/qwen-default-final-rebuild-20260901.log`
(`b10a1e412699572029cd63fa359577613d9c2c230c995f7ca6e362cf8154c93c`).

### Validação autoregressiva ampliada do Q6×Q8_K (01/09/2026)

A promoção automática foi deliberadamente bloqueada e a variante foi
comparada em quatro prompts independentes (`temp=0`, `seed=42`, `ctx=64`,
`n=16`), sempre com `rc=0` e sem `DEVICE_LOST`, GPUVM fault ou fallback:

| prompt | stdout fallback/experimental | generation fallback→experimental |
|---|---|---:|
| `Hello` | idêntico | `9,06→10,19 t/s` |
| `The quick brown fox jumps over the lazy dog.` | **diferente** | `9,15→10,18 t/s` |
| `Explique em português...` | idêntico | `9,02→10,19 t/s` |
| `Calculate 17 times 23...` | idêntico | `9,14→10,21 t/s` |

No caso divergente, o fallback respondeu “Write the UPPERCASE letters from
that sentence.” e o experimental “Write the above sentence using proper
case.”, portanto o ganho (~11–15%) não compensa ainda o risco de alterar o
fluxo. Hashes completos dos stdout estão em `/tmp/qwen-q6q8-validate-{hello,fox,pt,math}-{base,exp}-20260901.out`:
`Hello`=`6a7d55230062327f66e3fb5df49af5fb6c9d3e1863783776b085b82c20a6825b`
(ambos); fox=`d3e2d5484b4047a530572009b9bb42ce48ad350fdace09d86f6e84b5c3a501da`
→`64cee27dcdfa37f0ce7cb46789759c6e1aace012104a36e188405911354f7a73`;
português=`7acf13eebff483a810bc280db1054123c2be1171616d61487a098ce3d16a310f`
(ambos); cálculo=`17bc79ae38c4c9bae547fd662fd2f56f8f6bdee7d665b62c71bd14a7e7026f95`
(ambos). Decisão do gate automatizado: a variante alterou a saída em 1/4
prompts, mas a validação manual posterior em uso normal foi considerada
saudável, inclusive para prompts mais longos e respostas longas. O caminho
Q6×Q8_K agora é o default; `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=0` conserva Q6
F32 para A/B.

### Status de validação manual (02/09/2026)

O usuário executou a variante Q6×Q8_K em uso normal, incluindo prompts mais
longos e respostas longas, e considerou as respostas satisfatórias. O caminho
agora é default; `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=0` força Q6 F32 rows4 para
A/B.

O microbench teve um primeiro run transitório com `VK_ERROR_DEVICE_LOST`/
`GPUVM fault` logo após a carga do modelo; como o harness saiu 0 apesar da
falha, ele não foi aceito. Corrigi o backend para verificar
`vkGetSemaphoreCounterValue` e propagar falhas de submit/timeline. O retry
pós-correção passou sem erro e confirmou READ 108,6 GB/s, Q4_K output
4,716 ms/75,8 GB/s, IQ2 0,238 ms/19,9 GB/s e IQ4 0,384 ms/24,0 GB/s (log
`/tmp/qwen-microbench-postfix-20260901.log`, SHA-256
`aed69ca0a01c1f438f7ac4d2ec7393bef3bcdebb6a6dd4d1ffe5ae3c95b35ae9`).

Depois do rebuild, `DS4_VK_QWEN_MOE_BATCH_ONLY=1 ./tests/test_vulkan_parity`
passou novamente (`15480 checks, 0 failures`). A paridade completa permanece
protegida pelo gate de memória e não foi forçada durante a carga de 73 GiB.
Repetição final: `/tmp/qwen-moe-parity-final-20260901.log`
(`b1f5b4ee1f45a8568e41d569a9857a1f613389b9f7f234f245048c5148c729ce`). O gate
isolado Q5×Q8_K também passou `12 checks, 0 failures`.

Após o rebuild que incluiu o Q6 F32 rows4, o gate MoE foi repetido sem
alterações: `15480 checks, 0 failures`; log
`/tmp/qwen-moe-parity-q6rows4-final-20260901.log`
(`b8fb42d326beadd60a35e6d547c22fa8897016d873e7efdaa1a9e22499f312da`).

Após a promoção final, o microbench Qwen foi repetido com `exit 0` e sem
`GPUVM`/`DEVICE_LOST`: READ `108,1 GB/s`, COPY `97,1 GB/s`, output Q4_K
`4,677 ms / 76,5 GB/s`, IQ2 `0,235 ms / 20,2 GB/s` e IQ4 `0,386 ms / 23,9
GB/s`. Log: `/tmp/qwen-microbench-final-20260901.log`
(`eee5ed57de36ea026e21736f9e8cbe9477b8be779b889c56e5b8d81a69ebf453`).

Validação final após a promoção do router (binário recompilado): o microbench
passou novamente (`READ 108,6 GB/s`, `COPY 96,8 GB/s`, Q6 F32 rows4
`0,112/0,256 ms` para `N=1/4`, output Q4_K `4,540 ms`) em
`/tmp/qwen-microbench-router-final-20260901.log`
(`75f49e9d8a98d0e051630cfea90b681a3afb9fa716c079928d36a336839c03d1`). Os
gates dedicados no mesmo build passaram `71/0` e `72/0` checks; logs:
`/tmp/qwen-router-parallel-final-parity-20260901.log`
(`47280ebe8dbf9c0060cfc8618977b38480d433aa869b06221042c7fefed3d972`) e
`/tmp/qwen-router-parallel-final-512-parity-20260901.log`
(`9c13334a0dae6a3723be73cc66d7cb03148ad906faec6115225375d73e43e76c`).

Smoke E2E limpo após esse rebuild (modelo real, `Hello`, `ctx=32`, `n=8`)
terminou com `exit 0`, a mesma sequência e `generation: 9,34 tok/s`;
`prefill: 5,98 tok/s`. Log:
`/tmp/qwen-final-routerparallel-clean-rebuild-20260901.log`
(`2dd6103d3a7e0c016357a157726f5ee012d399e2b322e2342cf67bcb6116bd0e`).

## Arquivos tocados / criados

| Arquivo | Tipo | O que foi feito |
|---------|------|-----------------|
| `docs/QWEN_VULKAN_PROFILER.md` | **novo** | Documento técnico completo: contexto, inventário de telemetria DeepSeek, por que o microbench DeepSeek não serve, design do profiler stage-tagged, taxonomia de estágios, roofline, uso, interpretação e backlog cirúrgico (ROWLIST, tiled HC, GDN coalescido, fusão logits). |
| `vulkan/vk_pipeline.h` | **edit** | Adiciona `ds4_vk_qwen_stage_push/pop/current` e getters `ds4_vk_stats_get_dispatches/barriers`. Sem impacto DeepSeek. |
| `vulkan/vk_pipeline.c` | **edit** | Pilha de estágios `g_qwen_stage_stack[16]`; `ds4_vk_ts_rec`/`hist` ganham campo `stage`; `ts_record` captura `stage` atual; `ts_accumulate` agrupa por `(stage,name,spec)` via `strcmp`; `ts_print` imprime **totais por estágio** (`vk ts by stage`) e depois detalhe `stage :: kernel`. Getters de `g_stats_*` movidos para após definição. |
| `vulkan/vk_setup.c` | **edit** | Consulta capabilities efetivas GFX1103 (clustered subgroup, integer-dot4 e cooperative-matrix shapes) e propaga falhas de `vkGetSemaphoreCounterValue` para não aceitar um microbench com device perdido. |
| `ds4.c` | **edit** | Novo bloco `Qwen Vulkan stage profiler` atrás de `DS4_QWEN_PROFILE`/`DS4_QWEN_VULKAN_PROFILE` (alias), só dentro de `#if DS4_VULKAN_BUILD` e só no executor Qwen (`qwen_vulkan_executor_eval_token` e `qwen_vulkan_executor_eval_batch`). Define `ds4_qwen_profile_enabled/split`, pilha host `g_qwen_ps`, tabela `g_qwen_pstats[64]`, `qwen_pstats_cmp`, `ds4_qwen_profile_stage_begin/end/token_begin/end`. Instrumenta: `embed, ple, hc_attn, attn_gdn/attn_qsa, hc_combine_attn, hc_ffn, moe, hc_combine_ffn, output_hc, logits` (token) e variantes `batch_*` (prefill). Inclui buffer Q8_K dedicado e flag opt-in para `ssm_out` Q6×Q8_K. DeepSeek `metal_graph_encode*` e `DS4_METAL_PROFILE_*` **intactos**. |
| `tests/test_qwen_vk_microbench.c` | **novo** | Microbench dedicado Qwen com geometria real: roofline READ/COPY, HC `10240↔320`, Q5/Q6 `2560→640`, output Q4_K `2560→248320`, selected IQ2/IQ4 `10×2560→640` e fixtures de paridade para os caminhos rows4. Pesos sintéticos; não substitui o smoke E2E do modelo. |
| `vulkan/shaders/vk_qwen_router_select_parallel.comp` + `spv/*` | **novo** | Seleção top-10 de 512 experts por redução Wave32 em LDS; evita o scan serial do lane 0 e mantém desempate determinístico. |
| `Makefile` | **edit** | Regra `tests/test_qwen_vk_microbench.o` / `tests/test_qwen_vk_microbench` / `.PHONY test-qwen-vk-microbench`. |
| `scripts/qwen_profile.sh` | **novo** | Wrapper de conveniência: `decode` (1 tok, ctx 32), `prefill` (4 tok, ctx 64), `bench` (sweep ctx) + `test_qwen_vk_microbench`. Exporta `DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1`. |

Nenhum arquivo de DeepSeek (`metal/*`, `ds4_metal.m`, `DS4_METAL_PROFILE_*`, `expert_profile`) foi tocado.

## O que já existia (DeepSeek) e por que não bastava

- **`DS4_VK_TS=1`** (OT-0.3): `vkCmdWriteTimestamp2(ALL_COMMANDS)` por dispatch, histograma por `pipeline+spec`, `timestampPeriod` calibrado. Já provou valor (corrigiu atribuição de `hc_pre` de 20 ms → <2 ms, validou 0 spills/96 VGPR). **Reaproveitado.**
- **`DS4_VK_COUNT_DISPATCHES=1`**: `dispatches/barriers` por `ds4_vk_stats_reset/print`. **Reaproveitado.**
- **`DS4_VK_TIME_SUBMIT`**: separa `vkQueueSubmit` vs `wait`.
- **`ds4-bench`**: `prefill_tps/gen_tps` por fronteira, CSV. Genérico, serve para Qwen, mas sem quebra por estágio.
- **`test_vk_microbench` M1–M10**: submit/barrier cost, DRAM roofline, flash-attn split 64h×12k, attn_output 8×1024, MoE 6 slots 4096→2048 IQ2_XXS/Q2_K, prefill 64q×64h×512, Q8_0 tiled, coopmat. **Geometria DeepSeek**: 64 heads×512, 4096 hidden, 256 experts top-6. Qwen usa 2560 hidden, 10240 HC, 512 experts top-10, IQ2_XS/IQ3_XXS/IQ4_NL + Q5_K/Q6_K, GDN (16×128 +48×128, estado 3 MiB/camada) + QSA (24 heads×256, rotary 64, budget 2048). Resultado: otimizar `M8` achando que resolve `IQ2_XS×Q8_K selected` é medir shader errado. **Novo harness Qwen criado.**

## Design do profiler Qwen (cirúrgico)

- **Uma CB por token/batch** (estado atual). Profiler **não** introduz `end_commands` extra por padrão (evita inflar `barriers ≈ dispatches`). Wall por estágio mede só host dispatch-issue; **GPU verdadeiro vem dos timestamps tagueados por estágio**. Modo diagnóstico `DS4_QWEN_PROFILE_SPLIT=1` opcionalmente faz `end/begin` por estágio para wall = GPU isolado (documentado como inflado).
- **Dois níveis:**
  1. *Host stage table* (`ds4.c`): `name → {count, total_ms, disp, barr, avg, %token}` via `clock_gettime` + delta `ds4_vk_stats_get_*`.
  2. *GPU stage-tagged histogram* (`vk_pipeline.c`): cada `vkCmdWriteTimestamp2` carrega `stage = top(stack)`. `ts_print` agrupa por estágio (totais) e por kernel dentro do estágio.
- **Taxonomia estável** (mesmo nome em token e batch, batch ganha prefixo `batch_`): `embed, ple, hc_attn, attn_gdn/attn_qsa, hc_combine_attn, hc_ffn, moe, hc_combine_ffn, output_hc, logits` e variantes `batch_*`. 1800–2300 dispatches/token (384 HC ×2, 720 MoE, 358 GDN, 288 QSA, 40 logits, etc.).
- **Uso:**
  ```sh
  DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
  DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
  ./ds4 --vulkan --raw -m .../Qwen...00001-of-00003.gguf -c 32 -p "Hello" -n 1 2>&1 | tee /tmp/qwen.log
  # ou ./scripts/qwen_profile.sh decode|prefill|bench
  ./tests/test_qwen_vk_microbench
  ```

## Validação em hardware real (780M)

- `test_qwen_vk_microbench` **passou** (build Vulkan, execução 780M):
  - `stream READ 108.7 GB/s, COPY 98.6 GB/s` (teórico 128 GB/s).
  - `HC 10240↔320 1 tok 0.179 ms 38.8 GB/s` vs `32 tok 0.713 ms` → batch 32 é 8× mais eficiente que 32×1 tok (5.7 ms), mas GB/s cai porque peso lido 1× (tiled) vs 32× sem tiling — diagnóstico de reuso.
  - `MoE proxy 1.1 ms/layer → 50.7 ms/token` só MoE decode sem ROWLIST (extrapolado).
- `ds4 --vulkan --raw -p "Hello" -n 4` com profiler **passou** (modelo 73.45 GiB, arena 2 chunks, 108 MiB GDN state):
  - `vk ts by stage` (1 tok prefill): `moe 46.2% 200 ms, gdn 32.1% 139 ms, qsa 9.5% 41 ms, logits 9.3% 40 ms, hc 1.4%×2`.
  - Top kernel `logits vk_matvec_q4_k_q8_k 1×40400 us = 40.4 ms` — **anomalia**: 300 MB a 90 GB/s deveria ser ~3 ms, não 40 ms → `Q4_K` 248k vocab sem tiling é 13× mais lento (primeiro alvo cirúrgico, junto com ROWLIST MoE e GDN `q5_k_q8_k` 99 ms).
  - Host `qwen profile stage` <1 ms por estágio → host não é gargalo; 2253 `dispatches/barriers` 1:1 → fusão `nobarrier` onde disjunto ainda é oportunidade.
- `make -B cpu` e `test-qwen4exp-{profile,hc,gdn,ple,moe,qsa}` **passaram** (DeepSeek intacto, CPU reference OK).

## Próximos passos cirúrgicos ordenados (com gate)

1. **Router paralelo Wave32 (entregue)**: o shader top-10 512→10 passou os gates
   71/72 checks e reduziu o router de 20,41 para 0,35 ms/token. É automático
   no GFX1103; `DS4_QWEN_VULKAN_ROUTER_PARALLEL=0` mantém o fallback.
2. **MoE ROWLIST expert-major** (`DS4_QWEN_VULKAN_MOE_ROWLISTS=1` já existe, shaders `*_rowlist`): manter experimental. No GFX1103 mediu 312,07 ms de MoE por lote contra 97,12 ms sem ROWLIST; a próxima tentativa precisa de tile expert-major/Wave32 que reutilize peso sem serializar os slots.
3. **Logits tiled** (`vk_matvec_q4_k_q8_k` sem tiled hoje): ativar `q5_k_tiled` pattern para `q4_k_q8_k` no output 2560→248k (40 ms → <5 ms esperado).
4. **Q5 rows4 decode/prefill**: promovido automaticamente após A/B real (GDN Q5 198,43→24,76 ms no prefill; 99,2→12,6 ms no decode; geração limpa 7,68 tok/s). `DS4_QWEN_VULKAN_Q5_ROWS4=0` mantém o fallback para diagnóstico.
5. **Q6 F32 rows4 decode/prefill (entregue)**: ativação compartilhada em LDS
   reduziu o kernel de `1,88` para `1,54 ms` no decode e o lote GDN inicial de
   `204,72` para `172,42 ms`; `DS4_QWEN_VULKAN_Q6_F32_ROWS4=0` mantém o
   fallback. Q6×Q8_K continua opt-in, pois somente duas projeções foram
   elegíveis no grafo medido.
6. **Q6×Q8_K `ssm_out` GDN (experimento)**: `DS4_QWEN_VULKAN_GDN_Q6_Q8_OUTPUT=1`
   reduziu 22,8→8,0 ms no kernel e elevou o smoke a 10,55 tok/s, mas permanece
   desligado por padrão até ampliar a validação numérica. O experimento
   frontend `DS4_QWEN_VULKAN_GDN_Q6_Q8=1` continua limitado às duas projeções
   elegíveis observadas.
7. **HC batch tiled** (120 ms host no audit antigo já caiu para <1 ms, mas `HC 32 tok 9.8 GB/s` ainda mostra reuso incompleto; verificar `DS4_VK_K_TILED` gate `n_tok>=32`).
8. **Barrier elision** auditada por `DS4_VK_COUNT=2253` 1:1; promover `dispatch_nobarrier` em `moe gate/up` disjuntos (provar via `DS4_QWEN_PROFILE_SPLIT`).

Cada item deve ser A/B com `DS4_QWEN_PROFILE=1 DS4_VK_TS=1` antes/depois, paridade `Hello → ","` e suíte `1944→1956 checks`.

## Atualização 2026-09-02 — output head Q4_K/argmax

Foi implementado o shader Wave32 `vk_qwen_q4_k_q8_k_argmax`: a ativação
final passa uma vez por Q8_K, 32 linhas Q4_K são processadas por tile e o
vencedor é reduzido dentro da própria wave antes de gravar somente o índice
greedy. O executor usa-o por padrão
quando `output.weight` é Q4_K. `DS4_QWEN_VULKAN_OUTPUT_ARGMAX=0` ou a leitura
explícita de logits mantém o caminho F32 anterior; logits solicitados depois
do fast path são recalculados sob demanda. A validação Vulkan dedicada ainda é
pendente e está sendo registrada no audit de 02/09.

## Atualização 2026-09-02 — retomada pós-reset e segunda leva de barreiras

O reset manual foi tratado como hard reset: o boot anterior não registrou um
evento conclusivo de `DEVICE_LOST`, GPUVM ou reset amdgpu no intervalo final.
O worktree foi preservado e o build Vulkan foi retomado. Os gates recompilados
passaram `10/0` (argmax), `15480/0` (MoE) e `44/0` (GDN).

A segunda leva de elisão foi promovida no default para GDN conv→coefficients,
HC reduce→inject e as ilhas independentes do Shared MoE. No E2E real com
`Hello`, seed `42`, temperatura `0` e `-n 8`, default e controle produziram a
mesma saída (`Ids4 have ads4 problem with the`) e terminaram com `exit 0`;
default: `2254 dispatches / 1918 barriers`, controle: `2254 / 2206`. Os
escapes individuais `DS4_QWEN_VULKAN_*_NOBARRIER=0` estão no audit de hazards.
O próximo alvo é Q4_K output tiled; o argmax fundido permanece opt-in pela
divergência autoregressiva já registrada.

## Como reproduzir

```sh
make vulkan -j$(nproc)
./tests/test_qwen_vk_microbench 2>&1 | tee /tmp/qwen-mb.log
DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
  ./ds4 --vulkan --raw -m .../Qwen...00001-of-00003.gguf -c 32 -p "Hello" -n 1 2>&1 | tee /tmp/qwen-profile.log
grep -E "qwen profile|vk ts by stage|vk ts histogram|stream" /tmp/qwen-profile.log /tmp/qwen-mb.log
```

## Auditoria pós-plano — 02/09/2026 (correção antes de testes GPU)

> **Auditoria:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-pos-plan.md` — o fechamento P0–P6 acima foi considerado otimista. Matriz corrigida em `plan_qwen.md` §141: P0 parcial (sem baseline versionada/CSV, p50/p95, clocks, ISA), P1 majoritariamente entregue, P2/P3/P5 parciais (MoE fused só em batch, IQ2 rows4 sem dotPacked, GDN 4 dispatches ainda), P4 decisão aceitável, P6 ganho não provado. Flags quarentenadas: `MOE_ROWLISTS` (97→312 ms), `OUTPUT_TILED` (N=1 no-op, N=8 regrediu 35→107/236 ms), `OUTPUT_ARGMAX` (divergiu, 4,51 vs 4,48 ms). `PREFILL_AUTOTUNE` só estima memória, não mede perf. Próximo passo: baseline controlada P0 em `docs/measurements/` antes de kernels novos. Documentação atualizada antes de testes GPU para preservar progresso em caso de falha de driver.

## Auditoria de segunda onda — 02/09/2026 (revalidação 8700G antes de novos testes GPU)

> **Auditoria:** `docs/audits/AUDIT-2026-09-02-qwen-vulkan-8700g-segunda-onda.md` — baseline limpa no prompt ENSO (`ctx=32768`, `temp 0`, `seed 42`, 23→48 tok, `DS4_DESKTOP_FRIENDLY=0`, sem enables) mediu `prefill 10,71 t/s, generation 10,16 t/s` (93,4 ms GPU = 38,00 MoE 40,7% + 30,85 GDN 33,1% + 5,79 HC FFN + 5,74 HC attn + 4,89 QSA proj + 4,48 logits + 1,78 QSA out + 1,12 QSA attn/select + 0,63 PLE/combine; 2.254 dispatches / 1.882 barreiras por token; 52.402/47.410 no prefill N=128 em 10,6 s). Ver `plan_qwen.md` §142.
>
> **Correções ao plano:** MoE fundido tenta ativar mas decode ainda roda 94 IQ2 selected (15,85 ms) + 48 IQ4 selected (13,21 ms) sem `OpSDot` no shader fundido IQ2 (`DotProductInput4x8BitPacked` ausente); `OpSDot` no `selected_rows4` salvou só 0,89 ms; GDN prefill bypassa shader em lote (4.608 dispatches recurrence + 4.608 `ssm_out` por N=128); QSA 1.536× serial; `MOE_ROWLISTS` local ≠ grouped GEMM Strix Halo (u32x4 16 bytes, sem reuso de tile) e regrediu 4,21→2,89 tok/s — coerente.
>
> **Orçamento:** pesos ativos mínimos 4,36 GB/token (router F32 0,252 + GDN 1,508 + MoE 0,897 + shared 0,192 + HC 0,668 + QSA 0,454 + output 0,358) → 39,6 ms só de leitura a 110 GB/s; logo **15–18 tok/s** é teto com shaders/grafo melhores, **20 tok/s** exige sidecar que corte 185 MB router + 0,34 GB GDN + HC Q8→Q6, **25 tok/s** (40 ms) é roofline DDR5-8000 e requer MTP/break-even positivo.
>
> **Backlog reordenado:** P0 telemetria/fallback + baseline p50/p95 (antes de kernels), P1 MoE packed-dot real + fused v2 por shape (MoE ≤25 ms → ≤22 ms), P2 GDN LDS 128×32 + norm once + source único decode/prefill + multi-output cauteloso (GDN 30,85→≤22 ms), P3 grouped MoE prefill compacto 32-bit, P4 QSA batched real, P5 HC/shared fusion, P6 sidecar quantização mista, P7 submissão/driver/graph replay, P8 MTP estendido. Ordem em `plan_qwen.md` §142.7 substitui TP-EP de §138. Documentação atualizada **antes** de qualquer novo dispatch Vulkan com a GPU.

> **Status GFX1103 após segunda onda:** `80450a1a...236d` (`c50e4d40` + worktree suja), kernel 7.1.2-3-cachyos, Vulkan 1.4.350 / 1.4.348, Mesa 26.1.3-arch3.1, Wave32, integer dot 4×8 + coopmat disponíveis, READ 108–110 GB/s / COPY 96–98 GB/s, chunk auto 128. Headroom: IQ2/IQ4 ~28–34 GB/s vs HC Q8 ~106 GB/s e output ~80 GB/s — atacar MoE/GDN primeiro.

## Fechamento da campanha — 02/09/2026

O output head Q4_K tiled foi implementado como A/B, mas rejeitado no GFX1103.
No microbench com pesos e geometria reais do Qwen, o head legado mediu
`p50/p95=4,601/4,860 ms` em N=1 e `35,842/36,140 ms` em N=8. A sweep de
N=1..128 ficou quase linear (`4,601`, `9,197`, `18,128`, `35,842`, `71,302`,
`142,143`, `283,875`, `567,304 ms`). O tile de oito tokens mediu `236,138 ms` e a
variante reduzida `107,994 ms`; ambas ficam opt-in em
`DS4_QWEN_VULKAN_OUTPUT_TILED=1`. No executor atual, `batch_logits` só recebe
a última posição, portanto não há reuso de ativação que justifique o tile.

O argmax fundido passou o gate sintético final (`10/0`), mas o teste
autoregressivo real ainda divergiu; permanece opt-in em
`DS4_QWEN_VULKAN_OUTPUT_ARGMAX=1`. O perfil final do default atual separa o
QSA em `qsa_proj/indexer/select/attention/out`, registra `2254 dispatches /
1882 barriers` no decode e mede `10,65 tok/s` com `exit 0`. As projeções QSA
independentes usam elisão segura de barreira, com
`DS4_QWEN_VULKAN_QSA_PROJ_NOBARRIER=0` como controle.

Gates finais no binário atual: build Vulkan completo, testes CPU/reference do
Qwen, argmax `10/0`, MoE `15480/0`, GDN `44/0`, microbench com p50/p95 e
perfil real sem `DEVICE_LOST`/GPUVM. P0–P6 do plano local estão encerrados;
WMMA não foi ativado porque o decode é N=1 e o prefill ainda não tem uma
operação batched com reuso comprovado. TP-EP Qwen permanece uma integração
distribuída posterior, sem segundo nó nem contrato de ownership/exchange no
worktree atual.

Logs finais:

- profile: `/tmp/qwen-final-profile-current-20260902.log` — SHA-256
  `0022594a83792841dc7b7d17031a70e856a7c0cab0ccb700093804efeaad8129`;
- microbench sweep: `/tmp/qwen-microbench-sweep-20260902-retry.log` — SHA-256
  `60628beb5e84c3bbe248348a0078f68c933d9319b6c7dbb8a5936f762234e610`;
- argmax real A/B: `/tmp/qwen-argmax-rows4-fixed-20260902.log` — SHA-256
  `fb5afea75bdfe83ae984d5c7ba5902a9a74e18f374144103d04c005175708656`.
- smoke limpo pós-rebuild: `/tmp/qwen-final-clean-current-20260902.log` —
  SHA-256 `34f7378f97ddd3ba12f103484506b49dbc1a0c13e30008f3a249ac0805239b31`;
  `prefill 6,36 t/s`, `generation 10,68 t/s`, sequência
  `I have a problem with the`.
