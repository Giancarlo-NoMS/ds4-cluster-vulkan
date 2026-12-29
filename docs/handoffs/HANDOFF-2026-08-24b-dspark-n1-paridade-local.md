# HANDOFF-2026-08-24b — DSpark: artefatos RESOLVIDOS, n=1 confinado, paridade local

**Data:** 2026-08-24 (sessões 2–7, dia seguinte ao HANDOFF-2026-08-24-dspark-artifacts)
**Estado:** ✅ artefatos eliminados em produção · ✅ RDMA estabilizado com fix de causa raiz · 🔬 bug do
batch `n_tokens==1` confinado a "estado/cadeia de KV" e **reproduzido localmente** sem cluster ·
⏸️ worker com suspeita de problema na placa de rede (usuário vai desligar/ligar; depurar só se persistir)
**Binário:** árvore atual, build limpo, paridade **1854/1854**
**Ler antes de agir:** `docs/audits/AUDIT-2026-08-24-dspark-artefatos-causa-raiz.md` (evidência completa E1–E9)

## 1. Resumo do que foi resolvido nesta sessão

| Problema | Estado | Fix |
|---|---|---|
| Artefatos (`加哥/Didžiulis/жди`) no texto com DSpark | **RESOLVIDO** | commit direto desativado por padrão; todo bloco aceito faz rollback + replay pelos kernels exatos de decode |
| RDMA batch-gate matando o par (E2/E3/retire5) | **RESOLVIDO** (E5: run completa limpa) | âncora da exchange bulk capturada ANTES de `post_first_recvs` (`ds4_tp.c`) |
| Blocos n=1 do verify batched divergem 100% do decode sequencial | **CONFINADO** (suprimido em produção) + reproduzido em paridade local | supressão de propostas `len==1` em `ds4_session_prepare_dspark_draft_impl` |

## 2. Causa raiz dos artefatos (fechada com A/B TCP)

Com `--temp 0`, bloco full-match verificado pelo caminho **batched**: para `draft_n==1`,
os logits que o verify batched produz divergem catastrophicamente do decode sequencial
(E6: **14/14 DIFF, maxdiff 33–52**) e o commit direto os instalava como `s->logits` →
próximo token saía dessa distribuição → artefato. Blocos n≥2 batem (20/20 MATCH).
Detalhe fino: mesmo os MATCH têm maxdiff 0.2–1.7 — o batched diverge sempre; n≥2 só
sobrevive ao argmax.

## 3. Estado da árvore (tudo não-commitado)

**ds4.c**
- Default = replay-safe; `DS4_DSPARK_DIRECT_COMMIT=1` = opt-in legado (banner nos dois modos)
- Supressão de propostas n=1 (`s->dspark_draft_len==1 → invalida`; comentário aponta remoção futura)
- Diagnóstico `DS4_DSPARK_VERIFY_AB=1` (leituras puras, seguro): compara logits batched vs
  replay sequencial por bloco (`A/B pos=…`) + mid-block (`A/B MID`) + linha de KV crua por
  camada (`A/B KV … layers_diff=k/43 first=L worst=…`)
- Telemetria: `MemAvailable` no bind TP dos dois ranks; gates lentos (>2 s) e falhas com elapsed
- Guard de aborto em `encode_layer_batch` quando transporte falha (pré-existente, intacto)

**ds4_tp.c**
- Fix da âncora (§11 audit): `recv_anchor_base` capturado antes de `post_first_recvs` e
  thread até `tp_rdma_big_gate_exchange` (batch + big). Corrige a corrida drain×chunks-
  precoces que dava timeout com dado correto já no staging
- Traces `DS4_TP_GATE_TRACE=1` no caminho drain/exchange (útil, barato, pode ficar ligado)

**tests/test_vulkan_parity.c**
- Novo caso permanente `test_verify_n1_vs_decode`: mesmos tensores sintéticos, 4 kernels de
  atenção de produção com 1 token. Gate de regressão: mixed-batch n=1 vs decode ≤ 5e-4
  (hoje: 7.5e-08). Ruído informativo: multi-row vs single-row ≈ 8e-3 no nível de heads

**Removido após instabilizar:** toda a maquinaria AB=2 (dumps por fase no caminho quente —
causou E8 prefill morto, E8b segfault de view UAF, E8c hang). NÃO re-introduzir dumps
inline dentro de encode sob TP: o `synchronize()` do dump submete o command buffer aberto
e o gate kick perde o lote ("no open batch with work").

## 4. Evidência-chave retida (logs na raiz e docs/logs)

| Run | Resultado decisivo |
|---|---|
| E1 (TP RDMA s/ DSpark) | texto limpo, 10.13/10.06 t/s — baseline TP são |
| E2-TCP / E3-TCP | commit direto = sujo; replay = limpo ⇒ causa raiz confirmada |
| E5 (RDMA pós-fix âncora) | 209 ciclos completos, 0 falhas, gen 6.84 t/s |
| E6 (AB nível 1) | n=1: 14/14 DIFF (maxdiff 33–52); n≥2: 20/20 MATCH |
| E7 (KV probe) | `layers_diff=43/43 first=0 worst≈8.9` em todos os n=1 |

## 5. Ponto exato de retomada

### 5.1 Worker (placa de rede)
Suspeita: RoCE `rocep1s0f0` do worker travado (E8c: líder ficava em "waiting for worker";
depois worker reiniciava ao conectar — não reproduz causa ainda; MemAvailable do worker
estava em 10.3 GiB na última run boa, OOM durante touch da arena é candidato alternativo).
Ao religar: `ip a` (confirma 10.10.10.x), `ping 10.10.10.1` do worker, `dmesg | tail -20`
no worker procurando mlx5/amdgpu/OOM. Regra: `free -g ≥ 86` no líder e folga no worker
antes de cada run pesada; binário novo via rsync+rebuild nos DOIS nós (usuário já faz).

### 5.2 Bug do batch n=1 — caminho escolhido: paridade local, ZERO cluster
Próximo passo concreto: estender `test_verify_n1_vs_decode` (mesmo molde sintético) com a
comparação das DUAS cadeias de escrita de KV sobre entrada idêntica:
- verify-batch: `matmul(attn_kv)` → `dsv4_qkv_rms_norm_rows` (norm separada) →
  `rope_tail` → `dsv4_fp8_kv_quantize` → `store_raw_kv_batch`
- decode sequencial: `matmul(attn_kv)` → `dsv4_qkv_rms_norm_rows_kv_rope` (norm+rope
  FUNDIDOS; default ON, `DS4_CUDA_QKV_KV_ROPE_FUSE`) → `quantize` → `store`
Diff esperado ≠ 0 (explica E7 first=0 worst≈8.9). Confirmado: decidir a cadeia de
referência (provavelmente a do decode, validada por produção limpa), alinhar a outra,
re-habilitar propostas n=1 e rodar A/B nível 1 para fechar.
Nota: kernels de atenção JÁ foram excluídos (batem em n=1: 7.5e-08). Não gastar tempo lá.

### 5.3 Depois do alinhamento n=1
1. Remover o guard de supressão n=1 (comentário no código marca o lugar)
2. Soak com `DS4_DSPARK_DIRECT_COMMIT=1`: texto limpo ⇒ avaliar voltar commit direto a
   default (recupera ~0.5–0.6 t/s vs replay; baseline sem DSpark é 10.06 t/s — break-even
   segue na trilha STUDY-2026-08-20)
3. Commitar tudo (duas sessões acumuladas; lista §3 + docs)

## 6. Comandos de referência (fish usa `env VAR=x cmd`!)

Paridade local (seguro, segundos):
```sh
./tests/test_vulkan_parity        # 1854 checks, 0 failures
./tests/test_tp_rdma_bulk         # RDMA multi-round 3/3
DS4_TP_TEST_FULL=1 ./tests/test_vk_tp
```

Run DSpark RDMA (padrão atual, com diagnóstico):
```sh
env DS4_TP_RDMA_RC=1 DS4_DSPARK_STATS=1 DS4_DSPARK_VERIFY_AB=1 ./ds4 --cuda \
  --role coordinator --tensor-parallel --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 65 -m ds4flash.gguf \
  --mtp gguf/DeepSeek-V4-Flash-DSpark-support.gguf --dspark --temp 0 \
  -c 32768 -p "faca um jogo pong html js" -n 256 > /tmp/eN.out 2> leader-eN.log
```
Worker: comando padrão sem --mtp. TCP operacional como fallback: trocar
`--transport rdma --rdma-device… --rdma-gid-index…` por `--transport tcp` nos dois lados.

## 7. Lições desta sessão (não repetir)

1. Dumps inline dentro de encode sob TP quebram a coreografia de command buffers — usar
   leitura diferida pós-`end_commands`, ou melhor: paridade sintética local.
2. Todo experimento novo no cluster passa primeiro pelo harness local se for possível
   expressá-lo sinteticamente (a reprodução do n=1 levou minutos aqui vs horas lá).
3. stderr do worker SEMPRE redirecionado a arquivo NA máquina do worker (§7.21 do plan.md).
4. `--dspark-strict` não é "verify estrito": desliga a especulação inteira (controle útil).

---

## Adendo (2026-08-25) — correções do AUDIT-2026-08-24b

Ler `docs/audits/AUDIT-2026-08-24b-dspark-pos-fix-contexto.md`. Resumo:

1. **§5.2 (cadeia de KV fused vs split) REFUTADO no Vulkan**: o wrapper
   `ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor` decomponde-se nos MESMOS kernels do
   caminho batch, e os stores fp8 produzem linhas raw idênticas — ambos fixados como gate
   bit-exato no novo caso `test_verify_n1_kv_chain_identity` do harness (1876 checks).
   NÃO implementar o plano §5.2 original; o suspeito real da divergência E7 é a construção
   do hidden/norm de entrada (cadeias HC batch × decode) dentro de ds4.c.
2. **§5.3.1 (re-habilitar n=1) reclassificado**: por F-14 blocos len-1 não têm economia
   possível; remover o guard no futuro é higiene, não ganho. A supressão agora acontece
   antes do probe de confiança (A6).
3. Telemetria: `saved_ms` só é creditado em commits diretos; no default replay-safe
   `saved=0` e os stats imprimem `commit=replay-safe` (A2).
