# AUDIT-2026-08-24 — DSpark Vulkan pós-fix longo-contexto: crash resolvido, artefatos residuais

> **Data:** 2026-08-24 · **Branch:** `main` @ `48e8b7c` + working tree (retire+spans+TP-bypass, `ds4` SHA `c5708d2cb49dc969542c6126e1e9f63d52d763152742eef12aeb22352a7e3f4f`)
> **Hardware:** líder `8600G/760M 96GB` + worker `8700G/780M 48GB`, `rocep1s0f0` RoCEv2 `10.10.10.1/2`, `TP 65/35` RDMA `RC`
> **Modelos (fork antirez):** `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8` base `80.76GiB` + suporte `5.58GiB` preview `81t` (`IQ2_XXS gate/up + Q2_K down`, `Q8_0` resto) e `0731` idem `81t` (`5.6GiB` em `/home/terminator/ai_models/...-0731.gguf`) — ambos mesmo layout, `Q4_K` shaders mantidos mas não exercitados neste GGUF
> **Prompt de sonda:** `faca um jogo pong html js`, `-c 32768 -n 256 --temp 0`, `TP` 2 nós
> **Estado do fix longo-contexto:** `AUDIT-2026-08-23 §6` (`embed_tokens_hc` aliasing `rows` view → `alloc`) corrigido e validado (`nat600/1862` coerente, `probeA 1300` coerente sem DSpark)

## 0. Resumo executivo — DRAFTS NÃO ESTÃO CORRETOS (confirmação 24/08 23:59)

> **AVISO EXPLÍCITO DO USUÁRIO:** os drafts do DSpark **não estão corretos**. Exemplo real `TP --dspark` (`pong`, `retire4`):
> ```
> O usuário pede para criar um jogo Pong em HTML e JavaScript. Preciso fornecer um código completo e funcional que possa ser executado em um navegador.加哥. Deve incluir HTML, CSS e JavaScript em um único arquivo.emset. Vou criar um jogo Pong Jogo clássico com duas raquetes, uma bola, placar e controle usando teclas.
> Vou estruturar o código:
> - HTML: canvas para renderizar o jogo.
> - CSS: estilo básico para centralizar o canvas.
>  Didžiulis.
> - JavaScript: lógica do jogo, movimentação dasжди, colisão, pontuação.
> 加哥.
> Controles: jogador 1 (esquerda) com W e S, jogador 2 (direita) com setas para cima e baixo.
> Vou incluir também um botão
> ```
> `single --cuda` sem DSpark para o mesmo prompt é **limpo** (`Vou criar um jogo Pong completo em HTML com JavaScript. Preciso incluir: - Dois paddles...`). Logo o `support` propõe, o `verifier` aceita `71%`, mas o conteúdo é lixo — `confidence`/`verifier` frouxo, não `YouYou`.

O fix `AUDIT-2026-08-23` (`ds4_vulkan.c:embed_tokens_hc` `rows` de `view(out_hc)` para `alloc`) resolveu a degeneração `YouYou` em `>440` tok, mas introduziu um `GPUVM fault` **só com `--dspark`** (`0x80104b640000` → `0x801046d02000`, `PERMISSION_FAULTS=5`, `propose 62-63s` hang). Nesta sessão o `crash` foi **eliminado** (últimos `2` runs `retire3/retire4` sem `device lost`), porém surgiram **artefatos linguísticos** acima (de `5` tipos antes do bypass `TP` para `2` depois, ainda não resolvido).

Esta auditoria documenta os `5` bugs `F-01..F-04` do `AUDIT-2026-08-20` reintroduzidos pelo `main` limpo, os `4` fixes aplicados nesta árvore, o estado `retire4` (`66 propostos, 47 aceitos, 71%, 200 ciclos, `7.47 t/s` vs `7.85/9.47` sem DSpark) e o **residual**: `MoE` do `support` ainda parcialmente `TP-sharded` (bypass parcial já aplicado, falta validar `4` sítios). `0713` mantido (shaders `Q4_K` preservados, `preview` é `IQ2` e é o caminho quente).

## 1. Sintoma pós-fix longo-contexto

| Config | Crash? | Texto |
|---|---|---|
| `--cuda` sem `--dspark`, `c 8192` `pong` | não | `Vou criar um jogo Pong completo em HTML com JavaScript. Preciso incluir: - Dois paddles...` limpo, `9.47/7.85 t/s` |
| `--dspark` `TP` antes do `retire` (`leader-dspark-fixed-retire.log` `18:18`, `retire2 23:36`) | sim `GPUVM 0x80104b640000 / 0x801046d02000`, `propose 63s` | `O usuário pede... Pre⏎` e hang, `verify 0` |
| `--dspark` `TP` após `retire+spans+TP-bypass` (`retire3 23:46`, `retire4 23:59`) | **não** | `O usuário pede... 加哥. O jogo deve incluir...` + `Aqui está um jogo Pong...` com `加哥/игры` (antes `5` tipos, agora `2`), `10.12/7.47-7.50 t/s`, `66→47` |

`single --dspark` não cabe: `base 80.76 + support 5.58 + KV 0.5 ≈ 87GiB` > `MemAvailable 2-84` após `base` → `REFUSING model arena (5 GiB): MemAvailable 2 GiB` (gate correto). Por isso todo teste `--dspark` **tem que ser `TP` 2 nós**.

## 2. Causas raiz do crash DSpark

Reintroduzidos porque `main 48e8b7c` é anterior ao `AUDIT-2026-08-20`:

* **F-01 `fd` global:** `vk_mem.c` tem `g_model_fd` único. `ds4.c:58276` criava arena do `support` via `set_model_map_range` **antes** de instalar `mtp_model.fd` (`58319`). `st_size 80 >= 5.58` passava e `pread(g_model_fd=base)` copiava `5.58GiB` do base para o support → pesos lixo, `proposal0=0`.
* **F-02 `4GiB` split:** `support` `mtp.2.ffn_down_exps.weight 704MiB` `[2048,4096,256]` `Q2_K` cruza `4.294967292` (`0xfffffffc`). `set_model_map_range` com `chunk=4GiB` sem `spans` corta o tensor, shader recebe só `1º` `BDA` e escreve fora.
* **F-03 `tensor_copy/write` ordering:** `ds4_vulkan.c:tensor_write/copy` fazia `submit(false)` + `memcpy` imediato sem `wait` → `capture` de `hidden` (`layers 40-42`) racy, `DSpark` lia `hidden` stale.
* **F-04 `packed_owned` UAF:** `metal_graph_eval_dspark_stage0_batch` alocava `packed` temporário e dava `free` mesmo com `commands_open==1` (prefill grande) → `UAF`.
* **Alias `embed` UAF (novo):** fix `23-08` trocou `rows=view(out_hc)` por `rows=alloc` mas dava `free` imediato dentro do mesmo `CB` (`begin` `embed` `repeat` `free` `end`) → `UAF` só com `DSpark` (`block=5`, `rows 80KB`, `5` tokens) onde `begin/end` engloba o `embed`. Sem `DSpark` o `embed` é `CPU` para `n<512`.

## 3. Fixes aplicados nesta árvore (working tree, não commitado)

| Arquivo | Fix | Detalhe |
|---|---|---|
| `ds4_vulkan.c:embed_tokens_hc` | `retire` | `if(cb_active||capture_cb) retire else free` (`DS4_VK_RETIRED_MAX 64`, drenado em `end_commands` wait). |
| `ds4_vulkan.c:pack_slot_rows` | novo | `vk_pack_slot_rows.comp` (`width*n_rows*n_slots` gather `slots[(s*slot_cap+r)*w+e]`), `71` pipelines warm, `paridade pack 4096x5x3` `0` erro. |
| `ds4_vulkan.c:attention_noncausal` | novo | `vk_attn_prefill_common` com `pos0=n_raw-1, first_kpos=0, window=0, ring=1, n_q=n_tokens, n_kv=n_raw` (causal com `qpos` grande = não-causal), `head_dim 512`, `finite` ok. Stubs removidos em `ds4_vk_stubs.c`. |
| `ds4_vulkan.c:tensor_write/copy` | `F-03` | `submit(true)` wait antes do `memcpy/memmove` (host-visible coerente precisa barreira+wait). |
| `ds4.c:582...` `support arena` | `F-01+F-02` | instala `mtp_model.fd` antes da arena e usa `set_model_map_spans` por-tensor (`81` tensores, `abs_offset/bytes`) para não cortar; registra `g_support_map` via `ds4_gpu_register_support_map` (stub removido) e `routed_moe` bypassa `TP` quando `model_map==g_support_map`. |
| `ds4.c:stage0_batch` | `F-04` | `if(packed_owned && commands_open) retire else free` + nova API `ds4_gpu_tensor_retire`. |
| `ds4_vulkan.c:routed_moe` | `TP DSpark` | `is_support_moe = g_support_map && model_map==g_support_map` → skip `tp_first/tp_owned` (log `DSpark MoE bypass TP` once). |

Shaders `Q4_K` (`vk_moe_pair_swiglu_q4k/spv`, `vk_moe_sum6_q4k`) preservados para `0731`; `0731` tem mesmo `IQ2/Q2` que `preview` então não exercita `Q4_K` neste run, mas fica compatível.

## 4. Evidência `retire4` (último sem crash)

`leader-dspark-fixed-retire4.log` `23:59` + `worker-fixed-retire2.log` `23:33` (mesmo binário `c5708d2c`):

```
prefill 10.12 t/s gen 7.47-7.50 t/s (single sem DSpark 9.47/7.85)
DSpark stats cycles=200 proposed=66 accepted=47 71.21% avg 0.235
  full 18 partial 2 direct 18 replay 2 miss_first 5 no_draft 175
  scheduler_skips 138 tail 8 errors 0
  propose 3099ms (stage0 0.002 setup 58 cache 52 chain 2132 conf 50 logits 699 markov 105)
  verify 8543ms layer 8437 head 0 snapshot 205 replay 384 spec_total 9155 target 21981 saved 4935 net -7319
  draft_len 1:7 2:4 3:8 4:3 5:3  accepted 0:180 1:6 2:4 3:8 4:1 5:1
```

Antes do fix: `propose 63714ms` hang + `GPUVM`. Depois: `propose 3099ms` normal, `verify` domina, `net -7.3s` ainda deficitário (`spec 9.1s > saved 4.9s`). Texto com DSpark: `O usuário pede... 加哥. O jogo deve incluir...` `...com teclado para dois jogadores (W/S...). Também игры com placar...` (2 artefatos vs 5 antes). Sem DSpark: limpo.

`pack` paridade `5` casos `0` erro, `noncausal` `finite` ok (head 512). `1844/1844` harness ok.

## 5. Por que ainda há artefatos

Bypass `TP` foi aplicado só no `1º` `if(tp_is_two)` de `routed_moe` (linha `4422`). Existem outros sítios `TP` no mesmo arquivo (`4533/4638/4781` são só `tp_base` assigns do mesmo impl, mas há outros `MoE` entry points: `routed_moe_batch_owned`, `shared_gate_up_swiglu`, `attention_output` etc que também consultam `TP` e podem ainda filtrar o `support`). Além disso, `verify` usa `base` com `TP` correto, mas `support` `hc`/`norm` não deveriam ser `TP`. Falta auditar todos os `ds4_vk_tp_*` para `support`.

Segunda hipótese: `confidence`/`Markov` (`Q8_0` `markov_w1/w2 256x129280`) ainda no `CPU` fallback (`ds4_gpu_dspark_markov_argmax_tensor not implemented`) — correto mas lento (`105ms`), e threshold `0.7` pode estar aceitando drafts de baixa confiança que deveriam ser rejeitados, inflando `66→47`.

Terceira: `F-01`/`F-02` corrigem `support` mas `base` shard `65/35` + `c 32768` já é apertado no worker `48GB` (`33.71GiB` mapeado, `34.74` planejado, `MemAvailable 44` → `WARNING tight memory`). Não causa `OOM` mas pode degradar `RDMA` (`RDMA row gate seq 2409 failed` visto em `retire4` com `RDMA disabled` fallback).

## 6. Fork e `0713`

Este projeto é fork do `antirez/ds4`: `DS4_Flash` com `support` `preview` vs `0731` (`/home/terminator/ai_models/...-0731.gguf` e `gguf/DeepSeek-V4-Flash-DSpark-support.gguf`). Ambos têm `81` tensores `IQ2_XXS/Q2_K` (dump `gguf_dump.py` confirma `mtp.*.ffn_gate/up Q2_K/IQ2_XXS`, `attn_q_b Q8_0`), então o caminho quente é `IQ2` e `Q4_K` é reserva. O fix mantém ambos: `spans` e `fd` são por `map`, não por `type`.

## 7. Próximos passos (para amanhã)

1. **Completar bypass `TP` DSpark:** auditar todos `ds4_vk_tp_*` em `ds4_vulkan.c` ( `grep -rn tp_world` ) e condicionar `model_map==g_support_map` em `shared_gate_up_swiglu`, `matmul_q8_0_kslice`, `attention_output` etc. Adicionar `log` por `stage` (`DSpark MoE bypass` já está, estender).
2. **Testar `support` isolado:** harness `CPU vs GPU` para `DSpark stage chain` com `support` só (`5.58GiB` cabe sem `base`), comparar `hidden` por `stage` (`mid/out` `1e-3`).
3. **Sweep `confidence`:** rodar mesmo `pong` com `DS4_DSPARK_CONFIDENCE=0.9/0.85` e `--dspark-strict` para ver se `加哥/игры` somem (se sim, era `accept` frouxo, não `MoE`).
4. **Repetir `TP` sem `DSpark`:** confirmar `c 32768` sem `--dspark` ainda `1844` e texto limpo (gate do longo-contexto).
5. **Commitar** `F-01..F-04` + `retire` + `pack/noncausal` + `TP bypass` como `AUDIT-2026-08-24` e `HANDOFF-2026-08-24`, copiar `leader-dspark-fixed-retire4.log` para `docs/logs/`.

## 8. Artefatos para reprodução

* Binário: `ds4` `c5708d2c`, `pipeline cache 875808`, `71` warmup
* Comando líder: `DS4_TP_RDMA_RC=1 DS4_DSPARK_STATS=1 ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 -m ds4flash.gguf --mtp gguf/DeepSeek-V4-Flash-DSpark-support.gguf --dspark --temp 0 -c 32768 -p "faca um jogo pong html js" -n 256`
* Worker: `DS4_TP_RDMA_RC=1 ./ds4 --cuda --role worker --tensor-parallel --coordinator <IP> 50052 --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 -m ds4flash.gguf -c 32768`
* Logs retidos: `leader-dspark-fixed-retire4.log` (`10.12/7.47`, `66→47`) e `single_test.log` (`9.47/7.85` limpo) neste doc
* Texto com artefato: `O usuário pede... 加哥. O jogo deve incluir duas raquetes... Também игры com placar...`

---
*Handoff associado: `HANDOFF-2026-08-24-dspark-artifacts.md` (comandos para amanhecer sem re-crashar).*
