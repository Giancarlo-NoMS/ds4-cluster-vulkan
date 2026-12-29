# Revalidação DS4: Qwen3.8-Flash-Next versus llama.cpp

Data: 2026-09-02  
Host: Ryzen 7 8700G, Radeon 780M (RADV Phoenix), DDR5-8000  
DS4: commit `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`, worktree com mudanças locais  
Binário: `sha256 d286a41f42c0f5ed7a4cc1e146a8ee1892dd84747ed66a7fb8c186101be3163f`  
Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`, 73,45 GiB, três shards

Esta é uma nova rodada após as otimizações P2.2/P2.3 e alterações de roteamento
registradas no `plan_qwen.md`. O relatório comparativo anterior permanece em
[`AUDIT-2026-09-02-qwen-llama-cpp-vulkan-vs-ds4.md`](AUDIT-2026-09-02-qwen-llama-cpp-vulkan-vs-ds4.md).

## Resultado direto

Protocolo limpo, sem flags experimentais: `env -i`, `DS4_DESKTOP_FRIENDLY=0`,
`-c 32768 --think --temp 0 --seed 42 -n 48`, prompt ENSO idêntico ao relatório
anterior. Foram cinco execuções consecutivas, todas com `rc=0`.

| execução | prefill | geração |
|---:|---:|---:|
| 1 | 13,86 t/s | 10,22 t/s |
| 2 | 13,90 t/s | 10,20 t/s |
| 3 | 13,92 t/s | 10,37 t/s |
| 4 | 13,91 t/s | 10,21 t/s |
| 5 | 13,91 t/s | 10,25 t/s |
| **p50** | **13,91 t/s** | **10,22 t/s** |
| **p95 observado** | **13,92 t/s** | **10,37 t/s** |

Comparação:

| referência | prefill | geração |
|---|---:|---:|
| DS4 auditoria anterior | 10,71 | 10,16 |
| DS4 revalidado agora | **13,91** | **10,22** |
| llama.cpp Vulkan | 33,6 | 16,3 |

Desde a auditoria anterior, o DS4 ganhou aproximadamente **29,9% no prefill**
e **0,6% na geração**. Em relação ao `llama.cpp`, o DS4 atual está em 41,4%
do prefill e 62,7% da geração. Portanto, as otimizações recentes resolveram
principalmente o caminho de entrada; o gargalo de decode continua estrutural.

## Perfil Vulkan atual

Com `DS4_QWEN_PROFILE=1 DS4_VK_TS=1 DS4_VK_COUNT_DISPATCHES=1` e a mesma entrada,
os três tokens de decode steady-state ficaram assim:

| estágio | GPU por token | participação | dispatches |
|---|---:|---:|---:|
| `moe` | 38,34 ms | 41,8% | 768 |
| `attn_gdn` | 27,50 ms | 30,0% | 358--359 |
| `hc_ffn` | 5,85 ms | 6,4% | 384 |
| `hc_attn` | 5,83 ms | 6,4% | 384 |
| `qsa_proj` | 4,92 ms | 5,4% | 132 |
| `logits` | 4,47 ms | 4,9% | 4 |
| `qsa_out` | 1,78 ms | 1,9% | 36 |
| `qsa_attention` | 1,71 ms | 1,9% | 24 |
| `ple` | 0,49 ms | 0,5% | 10 |
| demais estágios | 0,74 ms | 0,8% | 147 |

O total GPU é aproximadamente 91,6--92,0 ms/token; o fim-a-fim observado
varia porque inclui recording, submit e sampling. O perfil anterior tinha GDN
em 30,85 ms. A nova recorrência 2R+1W reduziu o GDN em cerca de **10,9%**,
mas o MoE permanece praticamente inalterado (`38,00 -> 38,34 ms`).

O contador por token continua em **2254 dispatches e 1882 barreiras**. O
histograma mostra os custos que ainda importam:

| kernel | tempo por token |
|---|---:|
| IQ2 selected rows4, 94 chamadas | 15,87 ms |
| IQ4 selected rows4, 48 chamadas | 13,45 ms |
| GDN Q5_K x Q8_K, 70 chamadas | 12,64 ms |
| GDN Q6_K x Q8_K, 36 chamadas | 8,04 ms |
| shared gate/up Q5_K | 4,47 ms |
| logits Q4_K | 4,45 ms |
| GDN recurrence | 3,74 ms |

No prefill batched de 75 tokens, foram registrados 23566 dispatches/20482
barreiras. O tempo GPU ficou em 2662,56 ms para `batch_moe` (50,6%) e
1826,22 ms para `batch_attn_gdn` (34,7%); `qsa_proj` ficou em 364,31 ms
(6,9%). O caminho `gdn_prefill_batch` foi selecionado em 36/36 camadas,
sem fallback.

## Microbench e sweep atuais

`tests/test_qwen_vk_microbench` terminou com `rc=0` e sem `DEVICE_LOST`:

| teste | resultado |
|---|---:|
| stream READ 1 GiB | 101,9 GB/s |
| stream COPY 1+1 GiB | 91,0 GB/s |
| Q6_K x Q8_K 2560->640 | 0,063 ms |
| IQ2 selected 10x | 0,226 ms |
| IQ4 selected 10x | 0,383 ms |
| output Q4_K 2560->248320 | p50 4,697 ms; p95 5,228 ms |

Sweep `ds4-bench`, `prefill_chunk=128`, `gen_tokens=32`, prompt-file
`speed-bench/promessi_sposi.txt`:

| fronteira | prefill | geração steady |
|---:|---:|---:|
| 128 | 14,04 t/s | 10,42 t/s |
| 256 | 13,60 t/s | 10,12 t/s |
| 384 | 13,01 t/s | 9,80 t/s |
| 512 | 12,50 t/s | 9,51 t/s |
| 640 | 12,01 t/s | 9,24 t/s |
| 768 | 11,58 t/s | 8,99 t/s |
| 896 | 11,19 t/s | 8,75 t/s |
| 1024 | 10,83 t/s | 8,52 t/s |

O sweep confirma que o prefill batched melhorou, mas o custo cresce com a
profundidade. A queda do decode de 10,42 para 8,52 t/s em 1024 tokens é
compatível com tráfego de KV e não com falta de ocupação do host.

## Leitura e próximos alvos

1. **GDN P2.2 funcionou:** o estágio caiu para 27,5 ms e a mesma saída
   autoregressiva foi preservada. O próximo ganho é reduzir o custo das
   projeções Q5/Q6 e eliminar leituras repetidas de estado, não trocar a
   redução por outra flag.
2. **GDN P2.3 funcionou no prefill:** 36/36 paths batched foram selecionados;
   o maior estágio de prefill passou a ser `batch_moe` (50,6%). O alvo seguinte
   é grouped MoE prefill com expert-major packing.
3. **Decode ainda é MoE-bound:** IQ2+IQ4 somam 29,3 ms, shared gate/up mais
   4,5 ms e router/reduções completam o estágio de 38,3 ms. O fused N=1
   continua fora do default porque a medição anterior foi mais lenta e houve
   divergência autoregressiva.
4. **O output head é um piso de 4,45 ms:** tiled/argmax não pode ser promovido
   sem paridade de stream; a tentativa anterior divergente deve permanecer
   quarentenada.
5. **Meta 20--25 t/s:** com 92 ms/token atuais, são necessários menos de
   50--40 ms/token. Isso não vem de `batch/ubatch`; exige MoE decode agrupado,
   redução de bytes ativos (sidecar/packing) e, para 25 t/s, mais de um token
   aceito por passagem (MTP/especulação com rollback completo de GDN/QSA).

## Arquivos de captura

* `/tmp/ds4-qwen-current-enso-rerun-{1,2,3,4,5}.log`
* `/tmp/ds4-qwen-current-profile-rerun-20260902.log`
* `/tmp/ds4-qwen-current-microbench-rerun-20260902.log`
* `/tmp/ds4-qwen-current-sweep-rerun-20260902.csv`
* `/tmp/ds4-qwen-current-sweep-rerun-20260902.log`

Os comandos podem ser reproduzidos com `scripts/qwen_profile.sh`,
`tests/test_qwen_vk_microbench` e `ds4-bench`; nenhum enable experimental foi
usado na medição publicada acima.
