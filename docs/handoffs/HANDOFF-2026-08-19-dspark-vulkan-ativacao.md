# Handoff — 2026-08-19 (sessão) — Ativar DSpark no backend Vulkan (tp-ep)

> Em português (o usuário escreve em português). Leia também:
> `docs/studies/STUDY-2026-08-13-dspark-cpu-offload.md` (a "Variante A/B" do DSpark)
> e `docs/audits/AUDIT-2026-08-19-dspark-vulkan-q4k-moe-ativacao.md` (auditoria completa
> da sessão). Este doc é o **handoff de resumo para retomar rápido** caso dê problema.
>
> **Guarda este ponto**: a conversa virou um debug de "por que o DSpark dá ganho zero no
> Vulkan tp-ep", já com **3 stubs implementados e validados**. Antes de rodar o teste,
> o usuário pediu para salvar o contexto.

---

## Resumo de 30 segundos (o que está acontecendo)

- **Objetivo**: fazer o `--dspark` (speculative decoding) realmente **acelerar** no backend
  Vulkan (port do Metal) sob **tensor-parallel / expert-parallel (tp-ep)** de 2 nós.
  Antes, no Vulkan, o DSpark "mostrava ativo" mas dava **ganho zero**.
- **Causa raiz encontrada (3 stubs no caminho do draft)**, já implementados e validados:
  1. **MoE Q4_K** — `ds4_vk_routed_moe_impl` recusava o backbone Q4_K (só aceitava IQ2/Q2).
  2. **`ds4_gpu_attention_noncausal_raw_batch_heads_tensor`** — era stub (atenção não-causal do backbone).
  3. **`ds4_gpu_pack_slot_rows_f32_tensor`** — era stub (pack do target-hidden p/ o `main_proj`).
- **Estado atual**: o stage chain do DSpark **roda** (confirmado por `DS4_DSPARK_PROBE=1`),
  mas o draft ainda sai **degenerado** (`proposal0=0`/token 0, confidence gated) → **0 accepts**
  → ainda **sem ganho especulativo**. Os ~8–9.6 t/s vistos são a **taxa base do par tp-ep**,
  **não** ganho de DSpark.
- **`temp=0` é obrigatório para testar DSpark** — o caminho especulativo só existe em
  `temperature <= 0` (`ds4_cli.c:578`). `temp=0.7` **não testa DSpark** (é só sampling).

---

## Máquina / ambiente

- **Esta box (onde eu trabalho)**: AMD Ryzen 8700G/760M (RADV PHOENIX, Vulkan 1.4), **91 GiB
  RAM**. Serve para build + `tests/test_vulkan_parity`. **Não** roda DSpark single-node
  (modelo base 80.76 GiB + support ~6 GiB + KV > 91 GiB → aborta em "failed to map support
  model views" = **limitação de memória, NÃO bug**).
- **Setup do usuário (teste real)**: par tp-ep de 2 nós, 25 GbE RoCEv2, RDMA
  (`rocep1s0f0`, GID 4). Líder é esta máquina (ou o par); o DSpark roda no **líder**.
- Modelos:
  - base: `ds4flash.gguf` → `/home/terminator/ai_models/Deepseek-v4-U2-GGUF/.../chat-v2-imatrix.gguf`
  - support DSpark: `/home/terminator/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-DSpark-support-0731.gguf`
    e `gguf/DeepSeek-V4-Flash-DSpark-support.gguf` (~6 GB).

---

## Arquivos alterados nesta sessão (para retomar/commit)

| Arquivo | Mudança |
|---|---|
| `vulkan/shaders/vk_moe_pair_swiglu_q4k.comp` | **novo** — MoE Q4_K gate/up + SwiGLU |
| `vulkan/shaders/vk_moe_sum6_q4k.comp` | **novo** — MoE Q4_K down sum |
| `vulkan/shaders/vk_pack_slot_rows.comp` | **novo** — pack target-hidden |
| `vulkan/shaders/spv/*.spv` + `.spv.h` | gerados (dentro do build) |
| `ds4_vulkan.c` | `ds4_vk_routed_moe_q4k_impl` + hook; atenção não-causal; `pack_slot_rows` |
| `vulkan/ds4_vk_stubs.c` | removidos stubs da atenção não-causal e do pack_slot_rows |
| `tests/test_vulkan_parity.c` | oracles + `test_moe_q4k` + `test_attn_noncausal` + `test_pack_slot_rows` |
| `docs/audits/AUDIT-2026-08-19-...md` | auditoria completa da sessão (leia!) |

Para reconstruir (só fonte; SPIR-V é recompilado no target):
```sh
make vulkan   # ou: vulkan/shaders/gen_spv.sh && make -B ds4 (flags vulkan)
make tests/test_vulkan_parity CORE_OBJS=... (flags vulkan)   # para o harness
```
Os binários `ds4`/`ds4-server` **não** são versionados (gitignored) — são reconstruídos.

---

## O que está VALIDADO (este é o progresso sólido)

```
ds4: Vulkan parity: 1862 checks, 0 failures
```
Testes novos que passam, todos contra **oracles CPU**:
- **MoE Q4_K** (`test_moe_q4k`): mid/out < 2e-3. Importante: **NÃO tem o ×0.25 do IQ2**;
  `mid = silu(gate)*up*route_weight`, clamp de `DS4_SWIGLU_CLAMP_EXP`. `x` = f32
  `batch_ffn_norm`.
- **atenção não-causal** (`test_attn_noncausal`): < 5e-4. Trick: reutiliza `vk_attn_prefill`
  com `pos0 = n_raw-1` para desabilitar a máscara causal. Requer `head_dim == 512` (OK p/ Flash).
- **`pack_slot_rows`** (`test_pack_slot_rows`): **bit-exact**.

---

## O gargalo atual (o que falta resolver)

Com `DS4_DSPARK_PROBE=1` no líder tp-ep, o log mostrou:
```
stage0=ok stage_chain=ok stage_chain_done=3/3 base_logits=ok markov=ok   <- BOM (roda)
proposal_len=1 proposal0=0        <- draft sempre token 0 (DEGENERADO)
confidence0=1.045 / -0.236 (threshold 0.7)   <- confidence corta quase tudo
→ 0 accepted/partial/full; 199 "miss first draft=0"; 2533 no-draft
```
Conclusão: o backbone roda, mas produz hidden degenerado → `main_proj` argmax → token 0 →
rejeitado. Ainda **sem ganho**.

**Suspeitos (em ordem):**
1. **Correção numérica do hidden do backbone** na integração real (meus kernels Q4_K /
   atenção não-causal podem estar certos no teste sintético mas errados com os tensores
   reais — ex. escala, offsets, layout).
2. **Cabeça Markov/confiança** (o `main_proj` → `main_proj` leitura/envio dos hidden).
3. O `pack_slot_rows` foi implementado para o caminho stage0 *batch*/probe — o caminho
   **fused** (decode real sem probe) **não** passa por ele; se o token-0 persistir no fused,
   o foco vai para (1)/(2).

**Teste decisivo que consigo rodar sozinho aqui (sem a base de 80 GB):**
rodar o **stage chain do DSpark** só com o support GGUF (~6 GB, cabe nesta box) contra o
**CPU reference**, comparando o hidden do backbone. Isso isola se o bug é meu kernel ou a
cabeça Markov/confiança. (Ainda não feito — é o próximo passo se o teste do usuário falhar.)

---

## Como rodar o teste (usuário, par tp-ep) — a pedido do usuário

```sh
# LÍDER
DS4_TP_RDMA_RC=1 DS4_DSPARK_SPEC_LOG=1 DS4_DSPARK_PROBE=1 ./ds4 --cuda \
  --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --mtp gguf/DeepSeek-V4-Flash-DSpark-support.gguf --dspark --temp 0 \
  --tp-expert-percent 65 -m ds4flash.gguf -c 4096 -p "..." -n 32 2> dspark.log

# WORKER (o usuário vai subir)
./ds4 --cuda --role worker --tensor-parallel --coordinator <LEADER_IP> 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  -m ds4flash.gguf -c 4096   # (mesmo gguf; o worker NÃO precisa do --mtp)
```
O que olhar no `dspark.log`:
- `proposal0` / `proposal_len` nas linhas `DSpark proposer pending` → se continuar `0`/`1`,
  o hidden/Markov ainda quebra.
- `DSpark spec direct-full/partial` + contadores `accepted` → bons (draft aceito).
- `routed MoE v1...got 12/12` ou `not implemented` → meu build não entrou (reconstruir).

---

## Observações / traps para retomar

- **`DS4_TP_RDMA_RC=1`** + `--transport rdma` → canal RC (evita a queda UC→TCP que derrubou
  runs anteriores). O par usou `--rdma-gid-index 4`.
- **`--cuda`** neste build = roteia para o **Vulkan** (não tem Metal aqui). É o jeito certo.
- O `ds4_gpu_dspark_markov_argmax_tensor` continua stub, mas tem **fallback CPU que funciona**
  (a cabeça Markov cai no CPU) — não é o bloqueio.
- `ds4_gpu_register_support_map` continua stub — só afeta **multi-GPU/multi-tier**, **não**
  o tp-ep ou single-GPU. Não é o bloqueio.
- Reconstruir SEMPRE antes de testar (os binários não são versionados).
- Logs do usuário: `dspark.log` (primeiro run), `dspark.log` sobrescrito (probe). Guardados
  como referência nesta máquina (não-versionados).

---

## PÓS-TESTE DO USUÁRIO (23:36) — GPU hard recovery / GPUVM write fault

- **Sintoma**: o driver de vídeo resetou (hard recovery). dmesg: page fault -> TCP (0x8),
  **RW=1 (ESCRITA)**, endereço `0x801047e40000`, processo `ds4`. A box se recuperou
  (ring reset ok, "no recovery needed", `vulkaninfo` OK, memória drenou p/ 88 GiB).
- **Comando que crashou**: líder tp-ep + `DS4_DSPARK_PROBE=1 DS4_DSPARK_SPEC_LOG=1`
  `--mtp ... --dspark --temp 0 --tp-expert-percent 65 -c 32768 -n 32`.
- **O que fiz após o crash**:
  - Adicionei `test_moe_q4k_real` (dims reais 4096/2048/4096, N_TOTAL=8, buffers corretos).
  - **Resultado**: `tests/test_vulkan_parity = 1868/0` — o MoE Q4_K passa nas dims reais
    (mid < 2e-3). Meus 3 kernels QQ (MoE Q4_K, atenção não-causal, pack_slot_rows) são
    **corretos E com bounds-check** em C (retornam 0 em buffer pequeno; não escrevem OOB).
- **Conclusão provisória**: o write-OOB NÃO vem dos meus kernels isolados. Está no caminho
  **engine do DSpark** (arena support 6 GB + base_logits/cache/ring) ou no **prefill TP-EP
  da base** (mensagens pré-crash eram stubs do prefill da base).
- **Próximo passo (decisivo, pedi ao usuário)**: rodar o **mesmo comando SEM
  `--dspark --mtp`** (tp-ep base only) e ver se crasha:
  - crasha igual → bug de base/TP-EP (não dspark);
  - limpo → trigger é o caminho dspark → eu monto o teste stage-chain-vs-CPU (só support GGUF
    ~6 GB, sem a base) p/ reproduzir o endereço.
- **Não rodar `--dspark` de novo** até decidir base-only (risco de derrubar o driver).

---

## ATUALIZAÇÃO (pós base-only) — gatilho = caminho DSpark

- **Usuário confirmou**: tp-ep **sem** `--dspark --mtp` roda **perfeitamente**. → o crash é
  **causado pelo caminho DSpark**, não pelo prefill TP-EP da base.
- Mos 3 kernels (MoE Q4_K, atenção não-causal, pack_slot_rows) continuam limpos nas dims
  reais (1868/0 no harness). Logo o write-OOB é do **engine-side dspark**
  (stage chain / cache / base_logits / ring) ou um `dst` que aponta p/ a model arena R/O.
- **Leitura do fault**: `PERMISSION_FAULTS:5, MAPPING_ERROR:0, RW:1` = endereço MAPEADO mas
  **R/O** (arena do modelo). Ou seja: **escrita num buffer read-only** — algum passo do
  dspark usa um ponteiro de saída que cai na arena R/O. Off-by-a-ponteiro num `dst`.
- **Próximo passo viável daqui**: montar um **harness de repro do stage chain do DSpark**
  (tensores reais do support GGUF ~6 GB + hidden sintético) rodando as funções do engine
  de stage chain contra o CPU reference, p/ reproduzir e localizar o endereço OOB — sem a
  base de 80 GB. Pode disparar outra GPU recovery aqui (esperado, p/ isolar). Ainda não feito.
- Alternativa mais rápida: usuário roda no par com `-c` menor / `DS4_VK_DUMP_SPANS=1`
  p/ ver o layout e estreitar qual buffer/etapa escreve na arena R/O.

---

## ÚLTIMA ATUALIZAÇÃO (00:1x) — crash GPU = RAÇA intermitente; toggle de bissecção adicionado

### Novas descobertas (forense do crash)
- **Usuário confirmou**: tp-ep **sem** `--dspark --mtp` roda **perfeitamente**. Crash é
  **causado pelo caminho DSpark** (não pelo prefill TP-EP da base).
- O crash é **NÃO-determinístico / raça**:
  - `-c 2048` e vários `-c 8192` completam limpos; outros `-c 8192`/`32768` crasham.
  - Endereço do fault varia entre runs (`0x801047e40000` e `0x80104b640000`) e acontece
    **cedo** (após copiar o shard 55 GiB + conectar worker, antes/na 1ª dispatch) às vezes,
    e durante geração às vezes. → **ponteiro de buffer que ocasionalmente fica inválido**.
- Fault = `TCP (0x8)`, **RW=1 (escrita)**, `PERMISSION_FAULTS:5 MAPPING_ERROR:0` →
  escrita em página **mapeada mas R/O** (buffer read-only? ou VA de driver). NÃO cai nas
  faixas da model arena (`0xffff800...`); é VA de driver pequena (`0x8010...`).
- **Coredump** (`coredump.txt`, 239 KB) confirma o endereço e o IP dump, mas **não nomeia o
  shader/kernel** (sem validation layer instalada, sem root p/ ler o devcoredump cru,
  e o decode CP é impraticável). Reproduzi 2–3x com `-n 64`/`-c 8192`.
- **Conclusão provisória**: o escreve-OOB é do **caminho engine do DSpark** (interação com a
  arena de suporte/scratch/TP) OU dos meus kernels em integração real — ainda **não
  isolado**. Mos 3 kernels passam no harness nas dims reais (1868/0) e são bounds-check.

### O que adicionei de novo (última mexida)
- **`DS4_VK_DISABLE_DSPARK_KERNELS=1`** no `ds4_vulkan.c`: faz os 3 kernels novos
  (MoE Q4_K, atenção não-causal, pack_slot_rows) **retornarem 0** (stage chain degrada p/
  "no draft", sem escrever nada). Helper `ds4_vk_dspark_kernels_disabled()`.
- Binário `ds4` reconstruído (00:13). **Harness AINDA 1868/0** (padrão = kernels ativos).

### PLANO DE RETOMADA (bissecção do crash) — ponto exato onde paramos
1. Usuário: reinicia o **worker** com `-c 8192`.
2. Rodar o líder com a chave p/ testar se o crash é dos meus kernels:
   ```sh
   DS4_VK_DISABLE_DSPARK_KERNELS=1 DS4_TP_RDMA_RC=1 ./ds4 --cuda --role coordinator \
     --tensor-parallel --listen 0.0.0.0 50052 --transport rdma \
     --rdma-device rocep1s0f0 --rdma-gid-index 4 \
     --mtp <gguf/DeepSeek-V4-Flash-DSpark-support.gguf> --dspark --temp 0 \
     --tp-expert-percent 65 -m ds4flash.gguf -c 8192 -p "pong" -n 32
   ```
   - **para de crashar** → meus kernels são o gatilho → desligar 1 a 1 p/ achar qual;
   - **continua crashando** → não é dos meus kernels → revisitar engine/`register_support_map`/memória.
3. LEMBRAR: **o DSpark também NÃO DÁ GANHO ainda** (draft degenerado token 0, 0 accepts —
   visto nos runs estáveis). O crash e o token-0 provavelmente compartilham causa (ponteiro
   de escrita errado no caminho dspark). Resolver o token-0 é o objetivo real p/ ganho.

### Arquivos/logs a retomar
- `coredump.txt` (fault 0x80104b640000 + IP dump), `dspark-crash.log`, `dspark.log`,
  `dspark-out.log` (run -c 2048 limpo), `dspark-vmf.log`.
- Código: mesmos arquivos de antes + `DS4_VK_DISABLE_DSPARK_KERNELS` em `ds4_vulkan.c`.
- Binários NÃO versionados → `make vulkan` antes de testar.
