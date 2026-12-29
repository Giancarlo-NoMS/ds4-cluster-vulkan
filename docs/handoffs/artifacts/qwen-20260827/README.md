# Artefatos Qwen — 27/08/2026

Esta pasta é a cópia persistente dos artefatos Qwen que estavam em `/tmp`.
Foi criada em 28/08/2026 antes do desligamento da máquina. A cópia contém
4.214 arquivos e aproximadamente 555 MB, incluindo:

- smoke Vulkan HC anterior e retry com a correção Q8_0;
- logs e dumps dos smokes dense, Q5_K×Q8_K e bridge Vulkan;
- golden CPU DS4 e dumps de referência upstream;
- traces CPU por camada/intermediário e logs de build/teste;
- diagnósticos `dmesg` e `journalctl` do retry HC.

Artefatos principais:

```text
ds4-qwen-vulkan-hc-q8fix-resume-ai-terminator.log
ds4-qwen-vulkan-hc-q8fix-resume-ai-terminator.json
ds4-qwen-vulkan-hc-q8fix-dmesg-tail-20260827.log
ds4-qwen-vulkan-hc-q8fix-journal-tail-20260827.log
qwen-resume-ds4.json
ds4-qwen-vulkan-hc-check-resume-ai-terminator.log
ds4-qwen-vulkan-hc-check-resume-ai-terminator.json
```

Adicionados na retomada de 28/08/2026:

```text
ds4-qwen-vulkan-q8-320-gate-20260828.log
ds4-qwen-vulkan-q8-320-gate-20260828-radv780m.log
ds4-qwen-vulkan-hc-q8fix-resume-20260828.log
ds4-qwen-vulkan-hc-q8fix-resume-20260828.json
ds4-qwen-vulkan-model-copy-check-20260828.log
ds4-qwen-vulkan-model-copy-check-20260828.json
```

O primeiro gate registra a tentativa bloqueada pela visibilidade do sandbox;
o segundo registra a execução bem-sucedida na Radeon 780M. Os SHA-256 dos
três artefatos novos da execução GPU são, respectivamente:

```text
dec3d8050254de03ac2c4cc3cd27e36082f1c10d9bcf325bdf040b8dfe8726b8  ds4-qwen-vulkan-q8-320-gate-20260828-radv780m.log
44556bf95302b9f497d43dce90cb8b46150bac844e78fe901be5eb793ce6ea70  ds4-qwen-vulkan-hc-q8fix-resume-20260828.log
687af6220201fda2319300d8e185399d1130518d7b69a938841b7961f3cd1b04  ds4-qwen-vulkan-hc-q8fix-resume-20260828.json
2fa6a4f18a15a1eddd236e11fe5178613e36b233760ef6c786f308e715289a7e  ds4-qwen-vulkan-model-copy-check-20260828.log
687af6220201fda2319300d8e185399d1130518d7b69a938841b7961f3cd1b04  ds4-qwen-vulkan-model-copy-check-20260828.json
```

Validação RMSNorm HC e suíte Vulkan em 28/08/2026:

```text
bb4ee78d915fb41d319db1f9fa5059ffb12b20260f8a510a082a6ab6f787e3a6  ds4-qwen-vulkan-hc-normfix-20260828.log
14a6f2c920c34439ec360782faa9adf0106c03192b5d8c9eddb5bc7394f37972  ds4-qwen-vulkan-hc-normfix-20260828.json
e504ba47e81ce7546fa0b32973e6940d5b1149122093dd374595cf923ca02606  ds4-vulkan-parity-normfix-20260828.log
```

O smoke HC selecionou o token CPU 11 (`,`) e a suíte Vulkan terminou em
`1925 checks, 0 failures`, sempre usando a Radeon 780M.

Validação dos tipos K restantes do Q2 e suíte Vulkan em 28/08/2026:

```text
25bada2693799a0d5a5ccd7c2cde79b4bbec8337cb941bc25d2f8099cb434d95  ds4-vulkan-q4k-20260828.log
bff7af5a45a321578d40de79da82fabccfbf46886d2b1dc2f585a8e533ea7aa8  ds4-vulkan-q6k-20260828.log
274463ad17d58e6989beab74c2c145f2ccfa4b85f8d1c1945ed05c72ca1d442d  ds4-qwen-vulkan-k-check-final-20260828.log
bf96075ba3529ff4c0f1b17f5cdc4480ea5613c8f283413a81a9b4168eb4959f  ds4-qwen-vulkan-k-check-final-20260828.json
609de3d4a3322fede1ae7348cf1b3754bbcd0ca974aba55c276e6b9531ed9377  ds4-vulkan-parity-q4q6-20260828.log
```

Os gates sintéticos Q4_K e Q6_K passaram com 11 e 12 checks, respectivamente;
a suíte Vulkan completa passou com `1944 checks, 0 failures`. No smoke real
Q2, os checks por tensor Q4_K/Q6_K ficaram na ordem de arredondamento, sem
não-finitos; o argmax voltou ao token 11 (`,`) e o bridge continuou opt-in,
sempre usando a Radeon 780M.

Os SHA-256 dos artefatos GPU acima foram comparados com os originais ainda
presentes em `/tmp` e coincidiram. Os arquivos são intencionalmente mantidos
como artefatos não versionados no worktree; não executar limpeza automática
nessa pasta.

Validação BF16 Vulkan e smoke Q2 real em 28/08/2026:

```text
8e8df7c09508088fc3f100663a3c8c449cad7607c141b5141e4fceee6b6fb964  ds4-vulkan-bf16-20260828.log
9a1ebbf94b550a05887b3e8e4710c981d52ab8caaddad0433802ddcb5ffba346  ds4-qwen-vulkan-bf16-20260828.log
bf96075ba3529ff4c0f1b17f5cdc4480ea5613c8f283413a81a9b4168eb4959f  ds4-qwen-vulkan-bf16-20260828.json
```

O gate sintético BF16 passou com `11 checks, 0 failures`. O smoke real exercitou
os 24 tensores BF16 do Q2; o maior erro contra a referência F32 foi
`1,90735e-06`, sem não-finitos, e o argmax foi o token 11 (`,`), logit
`13,7953548`. A repetição da suíte ampla desta etapa parou antes do teste BF16
no `comp_pool_wide`, com um GPUVM fault do RADV; o gate BF16 isolado e o smoke
real passaram depois do reset da 780M.

Isolamento e correção subsequente do fault, sempre na Radeon 780M:

```text
prefixo anterior ao grupo QKV       952 checks, 0 failures
KV/FP8 + comp_pool_wide             977 checks, 0 failures
QKV RMSNorm + comp_pool_wide        984 checks, 0 failures
QKV RoPE/store + comp_pool_wide     993 checks, 0 failures
indexer + comp_pool_wide           1019 checks, 0 failures
suíte Vulkan completa             1956 checks, 0 failures
```

A causa foi o `test_verify_n1_kv_chain_identity()` liberar um `model_map` que
continuava registrado para tradução de endereços Vulkan. O mapa agora fica vivo
até o fim do harness, eliminando a colisão de endereço com o arena antigo. Os
faults vistos no `dmesg` são históricos das tentativas anteriores; a execução
final não teve `DEVICE_LOST`, page fault ou reset novo.

GDN Vulkan decode — 28/08/2026

O primeiro shader Vulkan da recorrência GDN foi adicionado em
`vulkan/shaders/vk_gdn_recurrence_decode.comp`, com bridge público e gate
isolado `DS4_VK_QWEN_GDN_ONLY=1`. O gate usa o perfil real Qwen de 16 Q/K heads,
48 value heads e estado `[48][128][128]` F32; dois tokens são despachados em
sequência no mesmo estado persistente.

```text
CPU test-qwen4exp-gdn             passou
AMD Radeon 780M / RADV PHOENIX   16 checks, 0 failures
saída e estado                   comparados ao oracle CPU
GPU fallback neste gate           não
```

O próximo marco é prefill/chunking Vulkan; a integração das projeções QKV/z e
dos coeficientes alpha/beta no executor Qwen permanece separada deste gate.

O prefill/chunking foi então validado com `DS4_VK_QWEN_GDN_PREFILL_ONLY=1`:
`AMD Radeon 780M Graphics (RADV PHOENIX)`, `21 checks, 0 failures`. Um dispatch
de quatro tokens e dois dispatches de dois tokens produziram a mesma saída e o
mesmo estado persistente, dentro do gate numérico contra o oracle CPU. A ponte
de projeções/convolução e a ligação ao executor Qwen ainda não estão incluídas.

Integração GDN no executor Qwen — 28/08/2026

`DS4_QWEN_VULKAN_GDN=1` habilita o estado GDN persistente na Vulkan e a
recorrência por camada no executor real. O estado de 36 camadas ocupa 108 MiB;
QKV/z, convolução causal e alpha/beta ainda são preparados no CPU, e o estado
da camada é lido de volta para manter checkpoint/reset/rewind coerentes.

```text
ds4-qwen-vulkan-gdn-bridge-20260828.log       exit=0, Hello -> `,`
ds4-qwen-vulkan-gdn-bridge-2tok-20260828.log  exit=0, dois decodes consecutivos
GPU                                           AMD Radeon 780M / RADV PHOENIX
```

SHA-256:

```text
05cbb4f58763ccd3d9cc7f76ca73a9489f36ad2523f371cd71ad0ad5868a1dd8  ds4-qwen-vulkan-gdn-bridge-20260828.log
7a0c4487a9eb733f3f9450b5062299cfda391deb16f6b8e408b7f4d009470b54  ds4-qwen-vulkan-gdn-bridge-2tok-20260828.log
```

O marco valida a fronteira híbrida; projeções/convolução no device, MoE, QSA,
PLE e remoção dos readbacks por camada continuam pendentes.

Frontend GDN device-resident — 28/08/2026

O smoke real com `DS4_QWEN_VULKAN_GDN=1` confirmou na AMD Radeon 780M / RADV
PHOENIX a mensagem `GDN front-end active`: QKV, z, alpha/beta e a convolução
causal foram despachados na GPU. O gate sintético da convolução passou com
`15 checks, 0 failures`; o smoke `Hello` terminou com `exit=0` e token 11
(`,`). O readback compacto para a transformação de coeficientes ainda CPU é
intencional nesta etapa.

```text
becfc34fa1498bd69a8ce5f17bf246baad4f094c04aa441bfa46a7db3d256b3a  ds4-qwen-vulkan-gdn-front-20260828.log
```

Coeficientes GDN device-resident — 28/08/2026

O shader `vk_gdn_coefficients.comp` passou a ler `A_log`/`dt_bias` do mapa
GGUF e gerar `decay`/`beta` diretamente nos buffers Vulkan. O gate dedicado
passou com `15 checks, 0 failures`; a suíte Vulkan completa terminou com
`1956 checks, 0 failures`; e o smoke real na Radeon 780M terminou com
`exit=0`, `Hello -> ,`, confirmando `compact coefficients remain device-resident`.

```text
eee037183ed549e477f601e50ecada0cbce538cf455af115cc0c75f61bf7d3e4  ds4-qwen-vulkan-gdn-coeff-20260828.log
228b945efd3d0ae563deb05c49dc35cdf8006396bc33ce845422c624611af721  ds4-vulkan-gdn-coeff-20260828.log
```

Buffers GDN residentes — 28/08/2026

O caminho normal deixou Q/K/V, z, histórico causal e coeficientes residentes
na Vulkan entre frontend e recorrência. O smoke real de dois tokens na Radeon
780M terminou com `exit=0`, `Hello -> ,` e confirmou
`Q/K/V/z/history/coefficients remain device-resident`; a suíte Vulkan completa
permaneceu em `1956 checks, 0 failures`. Snapshot/restore sincronizam os
buffers explicitamente, e o fallback CPU materializa dados apenas em erro.

```text
f1210969621d9760708a576a6227807c6d1bfda2946eb8a5656e66d1e5e49b8b  ds4-qwen-vulkan-gdn-resident-20260828.log
```

Saída GDN device-resident — 28/08/2026

`ssm_out` passou a ser despachado diretamente no device sobre a saída da
recorrência, no mesmo comando Vulkan. O smoke real de dois tokens na Radeon
780M terminou com `exit=0`, `Hello -> ,` e confirmou
`ssm_out on GPU (final block vector readback only)`. A suíte Vulkan completa
permaneceu em `1956 checks, 0 failures`; não houve novo GPUVM fault ou
`DEVICE_LOST`.

```text
4a6fe3f6744b0a5e94f77cddc295dc2a99b70dce1ba8bfa4edd3c4b76577b8da  ds4-qwen-vulkan-gdn-output-20260828.log
```

Fronteira HC Vulkan — 28/08/2026

O caminho HC experimental normal deixou de ler `low_raw` e a saída
intermediária `up`; esses readbacks permanecem apenas nos modos de diagnóstico.
O smoke real na Radeon 780M passou com `exit=0`, `Hello -> ,`, sem fallback ou
erro Vulkan. `norm`/`low_act` continuam sendo lidos temporariamente para a
reconstrução CPU da ativação Q8_0.

```text
bd3574ef03cc88a9a3f949042146c4ee94df35d6793f1deba3786ce897704730  ds4-qwen-vulkan-hc-boundary-20260828.log
```

HC Q8_0 device-resident — 28/08/2026

O shader `vk_qwen_q8_reconstruct.comp` passou a reconstruir as ativações Q8_0
no device, removendo os readbacks norm/low_act do caminho normal HC. O smoke
HC normal na Radeon 780M terminou com `exit=0`, e a validação contra a
referência CPU ficou em `low_silu=9,53674316e-06`, `up=3,81469727e-06` e
`mixed=9,53674316e-07`. A suíte Vulkan completa passou com `1956 checks, 0
failures`.

```text
8a7562bde06d4df78495770c89ad17ad031bbfbd64fcd427b38136efed4b6830  ds4-qwen-vulkan-hc-q8-device-20260828.log
313c04cacfb18cae08e5a5854b46d9e14923ea7a03ea7fa2dad1f02592068678  ds4-qwen-vulkan-hc-q8-ref-20260828.log
2aefa23eada26e98781a05c80b6c0da171aa182b595f08b45e3d56a8a7494af5  ds4-vulkan-parity-q8-reconstruct-20260828.log
```

HC combine preparatório — 28/08/2026

O shader `vk_qwen_hc_combine.comp` e a API correspondente calculam no device
`residual + block * sigmoid(inject / n_hc) * 2`. O gate isolado passou na AMD
Radeon 780M/RADV PHOENIX com `13 checks, 0 failures`. A integração no executor
ainda não foi promovida: o dispatch precisa ocorrer após o `block_out` final
de atenção/GDN, com buffers persistentes para `inject`, `mixed` e `combined`.

```text
82da072cf63bb66484aad6cf2dbf73c3a62fe25ebc0ed8dd8a654c15bd9159ae  ds4-vulkan-hc-combine-20260828.log
26a2a8280011343cab65c098691be65b61e266da9b32fcf760b22e4c8dd39bbe  ds4-qwen-vulkan-hc-combine-resume-20260828.log
```

Combine HC pós-GDN integrado — 28/08/2026

O scratch Qwen passou a manter `hc_residual`, `hc_mixed`, `hc_inject` e
`hc_combined` persistentes. Com `DS4_QWEN_VULKAN_MATVEC=1`, `HC=1` e `GDN=1`,
o smoke real confirmou o mixer HC e o frontend GDN na AMD Radeon 780M; o
`vk_qwen_hc_combine` executou depois da projeção `ssm_out`, com `exit=0` e
argmax token 11 (`,`). O vetor `combined` ainda tem um readback para o
residual CPU; atenção plena e FFN/MoE continuam híbridos.

```text
39fe6644752352992058d04e3e509d67ae1d5cf4f2a29fe7e2d50b40108e61e8  ds4-qwen-vulkan-hc-gdn-combine-device-20260828.log
1e01bda4b1820ed9efb0c710f660cbc444bc5bf93b6cecaedcddc4648658be60  ds4-qwen-vulkan-hc-gdn-combine-device-20260828.json

Router MoE Qwen F32 device-resident — 28/08/2026

O router F32 passou a usar a entrada HC residente no device e retorna somente
os 512 logits para a seleção CPU top-10. O smoke real terminou com `exit=0` na
Radeon 780M e a suíte Vulkan permaneceu em `1956 checks, 0 failures`.

```text
db0375eb10961a2c7f06cb604074a142e1b32c28237b2d0b72b142af6a59b319  ds4-qwen-vulkan-moe-router-20260828.log
badfe94e556e1f03c74d37eb368fedcd5780cbfe0a75e529a33600696e1e3e54  ds4-qwen-vulkan-moe-router-20260828.json
0059ad90251de06dbec30fd768eea743b8408e86e45cdbf14f6485e6a7ee9cf0  ds4-vulkan-parity-moe-router-20260828.log
```

Ativação Qwen Q8_K e IQ2_XS gate/up — 28/08/2026

O novo gate encadeia a quantização `F32 → Q8_K` e o matvec `IQ2_XS × Q8_K`
no device, preservando os blocos de 292 bytes e os `bsums`. A Radeon 780M
passou com `32 checks, 0 failures`; o desempate determinístico do `absmax` foi
corrigido e a execução final não mostrou aviso de endereço nulo.

```text
1e67e172496c5623328e91cea22427f38ae62366686fd20457f697c8c9ac5296  ds4-qwen-vulkan-iq2-q8k-20260828.log

Down IQ4_NL × Q8_0 — 28/08/2026

Quantização Q8_0 e down IQ4_NL foram validados na Radeon 780M com
`134 checks, 0 failures`.

```text
f39be564e91016887062539ef17df04fd9aa11ed82e0a0e1ae8cd79ddba4df0f  ds4-qwen-vulkan-iq4-q8-20260828.log
```

Partial output de expert Qwen — 28/08/2026

A cadeia gate/up IQ2_XS, SwiGLU, quantização Q8_0 e down IQ4_NL foi encadeada
no device com shapes reais `2560 → 640 → 2560` e passou com `18 checks, 0
failures`; a suíte completa passou com `1956 checks, 0 failures`.

```text
fa8c22664b2455e130e3d7f9e7753fff71cabae922d08a2f028453ea7bc2d105  ds4-qwen-vulkan-expert-partial-20260828.log
1ab225d3c3e1a0a740e2dbaf5eb970d671ca17eccc0fe67244c479f980fccfa0  ds4-vulkan-parity-expert-partial-20260828.log
```

Redução ponderada de dois experts Qwen — 28/08/2026

Dois experts com shapes `2560 → 640 → 2560` foram encadeados no device e
reduzidos por `hc_weighted_sum` sobre views contíguas, com os pesos de rota
aplicados após o down. O gate passou exclusivamente na Radeon 780M com `30
checks, 0 failures`; a regressão completa permaneceu em `1956 checks, 0
failures`.

```text
6cfa166c54bb341576b8f63e27722d81305495c23b67e37878aabe35995923b4  ds4-qwen-vulkan-expert-two-reduce-20260828.log
6e54bb6330bf4532724550fcf112648942cad8254e25f1c3cb1f5a4e30ea09ee  ds4-vulkan-parity-two-reduce-20260828.log
```
```
```
