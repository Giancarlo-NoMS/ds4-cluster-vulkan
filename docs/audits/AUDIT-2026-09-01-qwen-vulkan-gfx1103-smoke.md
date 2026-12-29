# Auditoria — Qwen Vulkan GFX1103 após a primeira leva `dp4/rows4`

**Data:** 01/09/2026  
**Escopo:** validar no modelo real a implementação da seção 140 de
[`plan_qwen.md`](../../plan_qwen.md), com foco em bandwidth/reuso para a Radeon
780M integrada ao Ryzen 7 8700G.

## Ambiente e entrada

- GPU: `AMD Radeon 780M Graphics (RADV PHOENIX)`, GFX1103, 12 CU.
- Subgroups: device 64, pipeline 32 (Wave32 efetivo nos shaders rows4).
- Cooperative matrix: disponível (14 shapes `16x16x16`).
- Integer dot: `shaderIntegerDotProduct`/integer-dot4 disponível.
- Memória: 96 GiB DDR5-8000 UMA; o microbench mediu ~108,7 GB/s READ e
  ~98,6 GB/s COPY.
- Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL`, três shards em
  `/home/terminator/ai_models/Qwen3.8-Flash-Next/`, 73,45 GiB no total.
- Arena: os dois chunks foram tocados com sucesso; não houve bloqueio de
  Btrfs/GTT, GPUVM fault ou `DEVICE_LOST`.

## Comando

```sh
MODEL=/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
env DS4_QWEN_VULKAN_EXECUTOR=1 DS4_QWEN_VULKAN_QSA=1 DS4_QWEN_VULKAN_QSA_SELECT=1 \
    DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1 \
    DS4_VK_TIME_SUBMIT=1 DS4_VK_NO_PIPELINE_WARMUP=1 \
    timeout 1800s ./ds4 --vulkan --raw -m "$MODEL" -c 32 \
      --temp 0 --seed 42 -p Hello -n 4 \
      2>&1 | tee /tmp/qwen-real-dp4-20260901.log
```

O log possui SHA-256
`6a76d562dceebc7ff01f5b434363009fd782fc769da55d6518ca28d6a8f0d873`.

## Resultado funcional

O processo terminou com `exit 0`, `stop reason=limit` e quatro tokens gerados.
O executor residente foi usado durante toda a avaliação. Os marcadores
observados foram `Qwen Q4_K x Q8_K packed integer-dot rows4 path active`,
`IQ2_XS selected rows4`, `IQ3_XXS selected rows4` e `IQ4_NL selected rows4`.
Não houve fallback, não-finito, corrupção de comando ou erro de dispositivo.

Throughput reportado pelo binário, com instrumentação ligada:

```text
prefill: 3.16 t/s, generation: 4.77 t/s
```

Esses números incluem timestamps e contagem de dispatches; o próximo A/B deve
repetir o mesmo prompt sem `DS4_QWEN_PROFILE`, `DS4_VK_TS` e
`DS4_VK_COUNT_DISPATCHES` para medir throughput limpo.

Após promover Q5 rows4 também para as chamadas de um token, o smoke limpo
final (`Hello`, `ctx=32`, `n=8`, sem profiler) terminou com `exit 0`, a mesma
sequência textual (`I have a problem with the`), `prefill: 5,07 t/s` e
`generation: 7,57 t/s`. Log: `/tmp/qwen-final-clean-20260901.log`
(`40a7f02a778121178f3c7ab3217862df051e01d9286c3d2be89759e4a1a171a8`).

## Atribuição GPU steady-state

| Estágio | GPU/token | Fração | Dispatches |
|---|---:|---:|---:|
| `attn_gdn` | 138,8 ms | 54,0% | 323 |
| `moe` | 59,8 ms | 23,3% | 768 |
| `attn_qsa` | 41,4 ms | 16,1% | 288 |
| `hc_ffn` + `hc_attn` | 12,0 ms | 4,6% | 768 |
| `logits` | 4,5 ms | 1,7% | 4 |
| PLE/output/combine/embed | 0,7 ms | 0,3% | 19 |

O histograma confirma os principais consumidores:

- `vk_matvec_q5_k_q8_k_spv`: 99,2 ms em GDN (70 chamadas) e 38,7 ms em
  QSA (24 chamadas);
- `vk_matvec_q6_k_spv`: 30,8 ms em GDN;
- `vk_qwen_router_select_spv`: 20,5 ms;
- selected IQ2: 16,8 ms; selected IQ4: 13,6 ms;
- `vk_gdn_recurrence_decode_spv`: 7,2 ms;
- output `vk_matvec_q4_k_q8_k_dp4_rows4_spv`: 4,45 ms.

Foram contados 2.218 dispatches por avaliação. Após o primeiro token, as
barreiras caíram para 2.062 por elisão auditada entre consumidores que leem a
ativação imutável e escrevem slices disjuntos. O custo de `vkQueueSubmit` foi
aproximadamente 0,03 ms; portanto o gargalo atual é GPU/memória, não o host.

## Comparação e decisão

O perfil anterior (30/08) registrava 2,10 t/s, 325,69 ms de timestamps e 2.230
barreiras. A primeira leva atual entrega ~2,3× mais geração sob instrumentação e
reduziu o output Q4_K em aproximadamente 9× no microbench (40,7 → 4,6 ms).

O alvo de ~10× ainda requer remover releituras de peso, não apenas trocar a
operação escalar por dot. O A/B posterior promoveu Q5 rows4 em decode e
prefill e rebaixou ROWLIST a experimental; a ordem aprovada para a próxima
campanha é:

1. GDN Q6 tiled/`Q6_K×Q8_K` experimental com ativação quantizada uma vez;
2. ROWLIST expert-major para o MoE selected (IQ2/IQ3/IQ4), somente após
   resolver a geometria que causou 312 ms/lote;
3. logits tiled e `argmax` fused quando `temp=0`;
4. fusão `gate+up+SwiGLU`, down/reduction e mais `nobarrier` somente em regiões
   disjuntas;
5. WMMA/cooperative matrix apenas no prefill `N>=16/32`, mantendo tiles em
   LDS/registers e validando que os bytes por token realmente diminuem.

Não foi habilitado WMMA no decode `N=1`: nessa geometria o trabalho é dominado
por leitura de pesos e um tile cooperativo sem reuso aumenta o tráfego.

Após o ajuste de propagação de erro, a paridade isolada do MoE foi repetida
com `DS4_VK_QWEN_MOE_BATCH_ONLY=1`: `15480 checks, 0 failures`, incluindo
IQ2/IQ3/IQ4 selected rows4. A paridade completa continua protegida pelo gate
de memória do harness (`RC=2` quando o GTT está drenando) e não foi forçada.

## Gate de confiabilidade do microbench

Uma execução do microbench imediatamente após os dois processos do modelo
imprimiu um `GPUVM fault` RADV (`VK_ERROR_DEVICE_LOST`, endereço
`0x800115704000`, `GCVM_L2_PROTECTION_FAULT_STATUS=0x501030`) durante uma
submissão; o harness antigo não propagou esse erro e ainda saiu com código 0.
Isso não ocorreu no smoke do modelo. Para não mascarar o evento, o resultado é
registrado como falha transitória do primeiro run, não como gate verde.

Depois, o backend passou a verificar o retorno de
`vkGetSemaphoreCounterValue`, evitando o falso verde do harness; o build
Vulkan foi repetido com sucesso. Após a recuperação do contexto, o microbench
foi executado novamente e terminou sem qualquer aviso de GPUVM/device-lost,
com `qwen vk microbench done` e exit 0. Log pós-correção:
`/tmp/qwen-microbench-postfix-20260901.log` (SHA-256
`aed69ca0a01c1f438f7ac4d2ec7393bef3bcdebb6a6dd4d1ffe5ae3c95b35ae9`). Ele
reproduziu `READ 108,6 GB/s`, output Q4_K `4,716 ms / 75,8 GB/s`, IQ2
`0,238 ms / 19,9 GB/s` e IQ4 `0,384 ms / 24,0 GB/s`.

O microbench final, depois da promoção Q5, terminou novamente com `exit 0`:
READ `108,1 GB/s`, COPY `97,1 GB/s`, Q4 output `4,677 ms / 76,5 GB/s`, IQ2
`0,235 ms / 20,2 GB/s` e IQ4 `0,386 ms / 23,9 GB/s`. Log:
`/tmp/qwen-microbench-final-20260901.log`
(`eee5ed57de36ea026e21736f9e8cbe9477b8be779b889c56e5b8d81a69ebf453`).

## A/B de prefill: ROWLIST versus Q5 rows4

Para medir reuso com a geometria que realmente aparece no modelo, o prompt de
`tests/long_context_story_prompt.txt` (446 tokens) foi repetido com `ctx=512`,
seed 42, `n=1` e o mesmo conjunto de timestamps. O lote estável usa quatro
tokens:

| execução | prefill | MoE GPU/lote | GDN GPU/lote | espera GPU |
|---|---:|---:|---:|---:|
| padrão, sem ROWLIST | 4,21 tok/s | 97,12 ms | 277,18 ms | 503,6 ms |
| `DS4_QWEN_VULKAN_MOE_ROWLISTS=1` | 2,89 tok/s | 312,07 ms | 277,17 ms | 718,7 ms |
| Q5 rows4 (decode + prefill) | 8,54 tok/s (prefill) | 96,93 ms | 103,46 ms | 263,1 ms |

O ROWLIST não deve ser ativado globalmente nesta GPU: embora reduza a
quantidade abstrata de leituras, os kernels atuais (`iq2` ~134,5 ms e down
`iq4` ~138,6 ms por lote) ficam limitados pela geometria/ocupação da 780M. A
variante Q5 rows4 reutiliza a ativação Q8_K em LDS para quatro linhas e reduz o
matvec Q5 de `198,43` para `24,76 ms` no GDN; o QSA Q5 cai de `77,35` para
`19,93 ms`. O backend agora ativa essa variante automaticamente em decode e
prefill, sem alterar a fórmula do resultado. O fixture isolado
`DS4_VK_QWEN_Q5_Q8_ONLY=1` passou com `12 checks, 0 failures`.

Logs e hashes:

- `/tmp/qwen-norowlist-prefill-profile-20260901.log` —
  `a10d5b41880b3f9023f18764ce4354de03d87aeee7f1976088bf4718fbeaede5`;
- `/tmp/qwen-rowlist-prefill-profile-20260901.log` —
  `7c132657f9d831ce81af0a99a709f9bc09b1e937a35e6a84b1f63f8cca6c4498`;
- `/tmp/qwen-q5rows4-prefill-profile-20260901.log` —
  `fdb7c2ade77c0d21e71f3852ef6c72c578f9a8dfaa0ddb30c9cf99ab5a38308e`.
- `/tmp/qwen-q5rows4-decode-profile-20260901.log` —
  `e6c9cd606c2220c6406c0d5e1e131e531787cf2f7be1ba950c43ae62b98b3975`;
- `/tmp/qwen-q5rows4-decode-clean-20260901.log` —
  `c2d93f59d45771693d8adccff41c588a354aa02a7e8a2f1dc62ce9d90b3e3964`.

O experimento adicional `DS4_QWEN_VULKAN_GDN_Q6_Q8=1` foi repetido com Q5
rows4 automático para isolar o próximo gargalo. Ele atingiu `8,65 tok/s` no
prefill e `batch_attn_gdn=100,50 ms`, contra `103,46 ms` sem Q6×Q8_K. Só duas
projeções Q6 foram elegíveis (`1,11 ms` de kernel), portanto o ganho não
justifica promoção automática; o caminho continua desativado por padrão até
uma paridade de token em contexto longo. Log:
`/tmp/qwen-q6q8-prefill-final-20260901.log`
(`c83c52fb432c3a69b0290a1a67e56903c11bbb418e5576eadcd0c3bf8d683f8c`).

Antes de qualquer campanha longa, o harness deve passar a retornar não-zero
quando `vkQueueSubmit` ou a espera de timeline falharem; isso evita que um
reset do driver seja confundido com uma medição válida.
