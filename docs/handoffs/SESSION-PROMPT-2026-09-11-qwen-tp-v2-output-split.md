# PROMPT DA PRÓXIMA SESSÃO — Qwen TP-EP v2: output head com split de vocabulário

> **Como usar:** abra uma sessão nova em `/home/terminator/ds4` e cole este
> arquivo (ou diga: "leia e execute
> docs/handoffs/SESSION-PROMPT-2026-09-11-qwen-tp-v2-output-split.md").
> O trabalho é a **implementação da v2 (divisão do denso)**, começando pelo
> output head com split de vocabulário. O plano técnico completo está no
> audit §15; este arquivo é o guia operacional.

---

## 1. Objetivo da sessão

Implementar, atrás de `DS4_QWEN_TP_VOCAB_SPLIT=1` (opt-in; default 0), o
**output head com split de vocabulário** no TP-EP Qwen:

- rank 0 calcula os logits das linhas `[0, 124160)` e rank 1 `[124160, 248320)`
  do `output.weight` Q4_K `[2560, 248320]`;
- cada rank faz o argmax local; o worker envia a metade de logits ao
  coordenador pelo protocolo `vocab_split` que já existe para o DeepSeek;
- o coordenador faz o argmax global (ou usa o vetor completo para sampling);
- ganho esperado: output head ~3,4 → ~1,7 ms/token e ~0,64 GiB menos de
  arena por rank; custo ~0,5 MB/token na control socket.

O default (sem a env) deve permanecer **byte-idêntico** ao caminho atual.

## 2. Estado atual (não reabrir)

- Auditoria completa: `docs/audits/AUDIT-2026-09-11-qwen-tp-ep-pos-single-node.md`
  (leia §12–§15 antes de tocar em código).
- Handoff da campanha: `docs/handoffs/HANDOFF-2026-09-11-qwen-tp-ep-audit-cli-qsa.md`.
- Plano normativo: `plan_qwen.md` §143.19.
- Artefatos e logs: `docs/handoffs/artifacts/qwen-tp-ep-audit-20260911/`.

Binários:

| hash | estado |
|---|---|
| `f07b81987eb96203` | **atual** (device select + fast gate prefill + async merge; 5/5 story2k) |
| `c946c556c2091c4b` | merge síncrono (rollback do async) |
| `73088db28586fa8c…` | build single-node de 11/09 (histórico) |

Números de referência (story 2012 tokens, ctx4096, N=32, p50/p50, RDMA):

| config | prefill | generation |
|---|---:|---:|
| single-node (bench/CLI) | ~25 | **14,85** |
| TP-EP async (5 reps) | 20,4–20,9 | 14,00–14,47 (mediana 14,24) |
| TP-EP ENSO N=128 | 15,26 | **14,99** (single-node 12,30) |

O trace M=1 mostra host overhead de **~0,01 ms/camada**; o resíduo GPU-side
é a espera da partial do peer. P0.1/P0.2/P0.3 e o async estão promovidos.

## 3. Acesso e topologia

- **Coordenador (esta máquina):** `10.10.10.1`, 96 GiB, Radeon 780M.
  Modelo: `/home/terminator/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.
- **Worker:** `ssh root@10.10.10.2`, **48 GiB** (limite!), mesmo modelo em
  `/home/giancarlo/ai_models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf`.
  Binário em `/home/giancarlo/ds4/ds4`; backup antigo `ds4.sep06.bak`.
- **Porta 50052 sempre** (control-plane). RDMA: `rocep1s0f0`, GID index 4,
  `--transport rdma` para os A/B; `--transport tcp` é o fallback.
- Sync do binário: `rsync -a --partial ./ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4`
  e conferir SHA-256 nos dois lados antes de qualquer teste.

## 4. Regras de segurança (obrigatórias)

1. **Snapshot antes de todo bloco Vulkan:**
   `scripts/vk-session-snapshot.sh <arquivo> "<label>"`; pareie com `dmesg`
   antes/depois e compare as assinaturas de fault.
2. **Um processo de modelo por vez.** Use `run_tp_rep3.sh` (já espera piso de
   memória: 60 GiB no líder, 38 GiB no worker). Nunca relance em cima do
   dreno do processo anterior (foi o hang #3).
3. **Nunca suba o cap de prefill do TP:** manter 16 rows. `DS4_QWEN_VULKAN_PREFILL_CHUNK`
   >16 já disparou `VK_ERROR_DEVICE_LOST` (cap 128).
4. **QSA batched fica desligado no TP** (B10, não-determinístico); não
   habilitar.
5. **Prefill longo do TP:** escalar 21 → 70 → 1024 → 2012 tokens, com
   `dmesg -w` do worker transmitido ao líder e monitor de
   GTT/VRAM/temp a cada 2 s. A máquina teve 4 hangs em 11/09, depois
   resolvidos por ajustes do usuário; não repetir o 2012 em loop sem
   instrumentação.
6. O log do worker vai para `/tmp` (tmpfs): copie com `scp` antes de
   qualquer reboot. O worker precisa de power-cycle quando trava.
7. Ao usar `pkill`, evite padrões que casem com a própria linha de comando
   da ferramenta (ex.: `pkill -f "MemAvailable"` se mata).
8. Antes de declarar promoção: repetir o smoke **DeepSeek p65/p35** RDMA
   (deve dar `rc=0`, ~21–22 t/s de geração, sem fallback).

## 5. Pontos de código (audit §15)

- **Identidade:** `ds4_tp.c:3850` — hoje `vocab_split = qwen ? 0u : 1u`.
  Passar a 1 quando `DS4_QWEN_TP_VOCAB_SPLIT=1`; o hello já valida o campo
  (`ds4_tp.c:2155`).
- **Troca de metade:** `ds4_tp_send_logits_half` / `ds4_tp_recv_logits_half`
  (`ds4_tp.c:3653`); call sites do DeepSeek em `ds4.c:79829`, `80224`,
  `81287`, `81607`, `81688` (recv no líder / send no worker) — reutilizar.
- **Model map do output:** estender `qwen4exp_model_map_sharded_spans`
  (`ds4.c:8247`) para fatiar `w->output` por rank (faixa contígua de
  `vhalf = n_vocab/2` linhas); o caminho single-node continua com o tensor
  inteiro (`qwen4exp_model_map_spans`).
- **Executor M=1:** `qwen_vulkan_executor_eval_token` (~`ds4.c:64858`) —
  substituir o matvec cheio por um view do output com
  `abs_offset += rank*vhalf*row_bytes`, `dim[1] = vhalf`; argmax local em
  `vhalf` (`ds4_gpu_argmax_tensor`); publicar/consumir a metade.
- **Executor batch:** `qwen_vulkan_executor_eval_batch` (~`ds4.c:65475`) —
  aplica o mesmo ao último token (só a última linha é materializada).
- **Logits/sampling:** `qwen_vulkan_executor_read_logits` e
  `ds4_session_sample` — com o split, o líder recebe a metade do worker e
  reconstrói o vetor; testar `DS4_QWEN_VULKAN_EXECUTOR_READ_LOGITS=1`.

## 6. Ordem de implementação

1. Model map: fatiar o output (sem mudar runtime; compilar e rodar o
   `--inspect`/paridade para garantir que os spans continuam corretos).
2. Identidade + env opt-in.
3. Executor M=1 (view + argmax local + troca) e depois o batch.
4. `read_logits`/sampling.
5. Gates:
   - ilha: matvec da meia-matriz bit-idêntico às linhas correspondentes do
     caminho cheio (usar `tests/test_vulkan_parity.c`, criar gate dedicado
     como foi feito para o `DS4_VK_QWEN_ROUTER_OWNED_ONLY=1`);
   - par: ENSO e story2k com `DS4_QWEN_TP_VOCAB_SPLIT=1` — stream greedy
     **byte-idêntico** ao caminho `=0`; RDMA e TCP;
   - 5 repetições de story2k estáveis;
   - DeepSeek p65/p35 sem regressão.
6. Rollback: `DS4_QWEN_TP_VOCAB_SPLIT=0` restaura o caminho atual sem
   recompilar.

## 7. Comandos de referência

```sh
# build e sync
make vulkan -j8
rsync -a --partial ./ds4 root@10.10.10.2:/home/giancarlo/ds4/ds4
sha256sum ./ds4; ssh root@10.10.10.2 sha256sum /home/giancarlo/ds4/ds4

# ilhas
DS4_VK_QWEN_ROUTER_BATCH_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_MOE_BATCH_ONLY=1 ./tests/test_vulkan_parity
DS4_VK_QWEN_ROUTER_OWNED_ONLY=1 ./tests/test_vulkan_parity

# TP (harness endurecido; PFILE para prompt longo; TPENV para flags)
ART=docs/handoffs/artifacts/qwen-tp-ep-audit-20260911
PCT=50 CTX=4096 N=32 PFILE=/tmp/story2k.txt \
  "$ART/run_tp_rep3.sh" tp-v2-story2k "$ART/ld.log" "$ART/wk.log" --transport rdma

# single-node honesto (comparação)
./ds4 --vulkan --raw -m <Q2-00001.gguf> -p 'Explique brevemente o sistema ENSO, El Niño, La Niña e neutralidade.' \
  -c 4096 -n 128 --temp 0 --seed 42
```

Prompts prontos: `/tmp/enso.txt`, `/tmp/story64.txt`, `/tmp/story1k.txt`,
`/tmp/story2k.txt` (recriar com `head -c` do
`tests/long_context_story_prompt.txt` se não existirem: 290, 4240 e 9000
bytes).

## 8. Entregável da sessão

- Código da v2 (opt-in) com rollback por env, sem alterar o default.
- Evidência dos gates da §6.
- Documentação: novo handoff `HANDOFF-2026-09-12-qwen-tp-v2-output-split.md`
  (ou data da sessão), atualização do audit §15 e do `plan_qwen.md` §143.19.
- Se o split do output head fechar, seguir para o próximo item da v2
  (shared expert) **na mesma linha**: uma única redução combinada por
  camada e orçamento de ~0,05–0,2 ms/camada.
