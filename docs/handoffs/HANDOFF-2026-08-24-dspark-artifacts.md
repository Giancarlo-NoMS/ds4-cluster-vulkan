# HANDOFF-2026-08-24 — DSpark pós-crash, artefatos residuais

**Data:** 2026-08-24 00:10
**Quem:** sessão `pi` `retire` (crash `GPUVM` → `retire` sem crash mas com `加哥/игры`)
**Estado:** `crash` resolvido, `DSpark` funcional `TP 65/35` `RC`, `7.47 t/s` com `71%` accept mas `2` artefatos linguísticos vs `5` antes; `0713` preservado
**Binário:** `ds4` `c5708d2cb49dc969542c6126e1e9f63d52d763152742eef12aeb22352a7e3f4f` (working tree, `1844/1844`)
**Modelos (fork antirez):** base `80.76GiB` + `support` `5.58GiB` `preview` (`gguf/DeepSeek-V4-Flash-DSpark-support.gguf`) e `0731` (`/home/...-0731.gguf`) ambos `IQ2_XXS/Q2_K`

## O que foi feito hoje (não crashar)

* `AUDIT-2026-08-23` (`YouYou` `>440` tok) fix `embed_tokens_hc` `rows` `view→alloc` introduziu `UAF` só com `DSpark` (`alloc→dispatch→free` no mesmo `CB`).
* `AUDIT-2026-08-20` `F-01..F-04` reapareceram porque `main 48e8b7c` é pré-`F`:
  * `F-01` `fd` global → `support` copiado do `base` (fix: instala `mtp fd` antes da arena)
  * `F-02` split `4GiB` cortando `ffn_down 704MiB` (fix: `spans` por-tensor para `support`)
  * `F-03` `tensor_copy/write` `submit(false)` racy (fix: `submit(true)` wait)
  * `F-04` `packed_owned` `free` com `commands_open` (fix: `retire`)
  * `embed UAF` → `retire` (`g_support_map` bypass)
  * `pack_slot_rows` + `attention_noncausal` `VK` implementados (`71` warmup, `pack` `0` erro, `noncausal` `finite` ok), stubs removidos
  * `MoE` `TP` bypass parcial (`routed_moe` `model_map==g_support_map` skip `166/90`, log `DSpark MoE bypass TP`)

## Último run bom (sem crash) — para retomar

`leader-dspark-fixed-retire4.log` `23:59` (líder) + `worker-fixed-retire2.log` (worker) — **copiados em `docs/logs/LOGS-DSPARK-2026-08-24/` como `log5`**

```
prefill 10.12 t/s gen 7.47-7.50 (single sem DSpark 9.47/7.85 limpo)
proposed 66 accepted 47 71.21% avg 0.235 full 18 partial 2 replay 2 no_draft 175
propose 3099ms chain 2132 verify 8543 layer 8437 net -7319 saved 4935 spec 9155 target 21981
draft 1:7 2:4 3:8 4:3 5:3
texto: "O usuário pede... 加哥. O jogo deve incluir..." "Também игры..."
```

Antes: `propose 63714ms` hang + `GPUVM 0x801046d02000`. Agora `propose` normal.

## Como reproduzir sem re-crashar ( Amanhã )

**Regra `free -g >=86-88` antes de TODO run pesado (TTM drena lento).** `single --dspark` não cabe (`80.76+5.58+KV ≈87` → `REFUSING arena 5 GiB: MemAvailable 2 GiB`).

```sh
# 1. Paridade sem modelo (safe anytime)
./tests/test_vulkan_parity # 1844/0
/tmp/test_pack_noncausal  # pack 5 casos PASS, noncausal finite PASS

# 2. Single sem DSpark (limpo)
./ds4 --cuda -m ds4flash.gguf -c 8192 -p "faca um jogo pong html js" -n 64 --temp 0

# 3. TP com DSpark (com artefatos residuais, mas sem crash)
# líder
DS4_TP_RDMA_RC=1 DS4_DSPARK_STATS=1 ./ds4 --cuda --role coordinator --tensor-parallel --listen 0.0.0.0 50052 --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 -m ds4flash.gguf --mtp gguf/DeepSeek-V4-Flash-DSpark-support.gguf --dspark --temp 0 -c 32768 -p "faca um jogo pong html js" -n 256 > /tmp/pong.out 2> leader-new5.log
# worker
DS4_TP_RDMA_RC=1 ./ds4 --cuda --role worker --tensor-parallel --coordinator <IP_LIDER> 50052 --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 --tp-expert-percent 65 -m ds4flash.gguf -c 32768 2> worker-new5.log
# Ver: leader-new5.log deve ter "DSpark MoE bypass TP" e 7-8 t/s, /tmp/pong.out com 2 artefatos
```

Para testar `0713`: troque `--mtp` para `/home/terminator/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-DSpark-support-0731.gguf` (mesmo `IQ2` que `preview`, shadowing idem, `Q4_K` shaders preservados).

## Pendências (não mexer hoje à noite)

1. **Bypass `TP` completo DSpark:** `grep -rn tp_world ds4_vulkan.c` — só `routed_moe` foi bypassado, falta `shared_gate_up_swiglu`, `matmul_q8_0_kslice`, `attention_output` etc se forem usados pelo `support`. Adicionar `is_support` check em cada.
2. **Sweep `confidence`:** `DS4_DSPARK_CONFIDENCE=0.85/0.9` ou `--dspark-strict` para ver se `加哥` some (accept frouxo).
3. **Harness `support` isolado:** `CPU vs GPU` stage chain com `support` só (`5.58GiB`) para achar divergência por `stage` (`mid/out` `1e-3`).
4. **Commitar** `AUDIT-2026-08-24` + este handoff + `log5` e `git add` dos `7` arquivos modificados (`ds4.c`, `ds4_gpu.h`, `ds4_vulkan.c`, `vk_pipeline.c`, `ds4_vk_stubs.c`, `tests/test_vulkan_parity`).

## Arquivos desta sessão

* `docs/audits/AUDIT-2026-08-24-dspark-vulkan-retire-artifacts.md` (este audit)
* `docs/logs/LOGS-DSPARK-2026-08-24/` → `leader-dspark-fixed-retire4.log` (`log5`), `worker-fixed-retire2.log`, `single_test.log`
* `docs/handoffs/HANDOFF-2026-08-24-dspark-artifacts.md` (você está aqui)

Boa noite — amanhã é só `TP` fino e `confidence`, sem `UAF` nem `GPUVM`.
